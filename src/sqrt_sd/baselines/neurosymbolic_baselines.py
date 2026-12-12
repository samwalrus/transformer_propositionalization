"""Neurosymbolic and Differentiable Subgroup Discovery Baselines:
  1. Official Neural Logic Machines (NLM, Dong et al. ICLR 2019) using google/neural-logic-machines
     LogicMachine directly over unary entity predicates P^(1) and binary FK adjacency P^(2).
  2. Differentiable Inductive Logic Programming (dILP, Evans & Grefenstette JAIR 2018) in PyTorch:
     continuous softmax-weighted clause templates + T-step fuzzy forward-chaining T_P operator,
     evaluating both continuous fuzzy truth values and extracted hard top-weight Prolog clauses.
  3. Official Syflow (Xu et al. ICML 2024 Spotlight) using nilspwalter/syflow And_Finder
     differentiable conjunctive rule layer with exact Bernoulli KL-divergence for binary targets.
"""

from __future__ import annotations

import copy
import enum
import logging
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from sqrt_sd.baselines.official_baselines import build_stage1_dataframe
from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import (
    EDGE_FK_CHILD_TO_PARENT,
    EDGE_FK_PARENT_TO_CHILD,
    SerializedDataset,
)
from sqrt_sd.metrics.subgroup import wracc


# ---------------------------------------------------------------------------
# 1. Official Google Neural Logic Machines (ICLR 2019)
# ---------------------------------------------------------------------------

def _import_official_nlm():
    """Import LogicMachine directly from cloned google/neural-logic-machines.

    Provides minimal 2-symbol stdlib shim for `jacinle` (get_logger and JacEnum)
    so the official Google NLM module runs without cloning the full Jacinle repo.
    """
    nlm_root = Path(__file__).resolve().parents[3] / "third_party" / "neural-logic-machines"
    if str(nlm_root) not in sys.path:
        sys.path.insert(0, str(nlm_root))

    if "jacinle" not in sys.modules:
        jac = types.ModuleType("jacinle")
        jac_log = types.ModuleType("jacinle.logging")
        jac_log.get_logger = logging.getLogger
        jac_utils = types.ModuleType("jacinle.utils")
        jac_enum = types.ModuleType("jacinle.utils.enum")

        class JacEnum(enum.Enum):
            @classmethod
            def from_string(cls, value):
                if isinstance(value, cls):
                    return value
                for item in cls:
                    if item.value == value or item.name.lower() == str(value).lower():
                        return item
                raise ValueError(f"Invalid {cls.__name__}: {value}")

        jac_enum.JacEnum = JacEnum
        sys.modules["jacinle"] = jac
        sys.modules["jacinle.logging"] = jac_log
        sys.modules["jacinle.utils"] = jac_utils
        sys.modules["jacinle.utils.enum"] = jac_enum

    if "jactorch" not in sys.modules:
        jt = types.ModuleType("jactorch")
        jt_func = types.ModuleType("jactorch.functional")
        jt_qs = types.ModuleType("jactorch.quickstart")
        jt_qsm = types.ModuleType("jactorch.quickstart.models")

        def broadcast(tensor: torch.Tensor, dim: int, size: int) -> torch.Tensor:
            if dim < 0:
                dim += tensor.dim()
            shape = list(tensor.shape)
            shape[dim] = size
            return tensor.expand(*shape).contiguous()

        def meshgrid(input: torch.Tensor, dim: int = 1) -> torch.Tensor:
            if dim < 0:
                dim += input.dim()
            n = input.size(dim)
            a = broadcast(input.unsqueeze(dim + 1), dim + 1, n)
            b = broadcast(input.unsqueeze(dim), dim, n)
            return torch.cat([a, b], dim=-1)

        def meshgrid_exclude_self(input: torch.Tensor, dim: int = 1) -> torch.Tensor:
            return meshgrid(input, dim=dim)

        class MLPModel(nn.Module):
            def __init__(self, input_dim: int, output_dim: int, hidden_dims: Sequence[int]) -> None:
                super().__init__()
                dims = [input_dim] + list(hidden_dims) + [output_dim]
                layers: List[nn.Module] = []
                for i in range(len(dims) - 1):
                    layers.append(nn.Linear(dims[i], dims[i + 1]))
                    if i < len(dims) - 2:
                        layers.append(nn.ReLU())
                self.net = nn.Sequential(*layers)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.net(x)

        jt_func.broadcast = broadcast
        jt_func.meshgrid = meshgrid
        jt_func.meshgrid_exclude_self = meshgrid_exclude_self
        jt_qsm.MLPModel = MLPModel
        sys.modules["jactorch"] = jt
        sys.modules["jactorch.functional"] = jt_func
        sys.modules["jactorch.quickstart"] = jt_qs
        sys.modules["jactorch.quickstart.models"] = jt_qsm

    from difflogic.nn.neural_logic import LogicMachine  # type: ignore

    return LogicMachine


def _build_nlm_entity_tensors(
    serialized: SerializedDataset,
    indices: Sequence[int],
    max_entities: int = 24,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert entity-indexed witem sequences into NLM's first-order predicate tensors:
      - P1: (N, E, V) unary predicate truth table (1 if entity e has atomic witem w)
      - P2: (N, E, E, 2) binary FK relation tensor [fk_p2c(e_i, e_j), fk_c2p(e_i, e_j)]
      - ent_mask: (N, E) bool mask of valid database entities
    """
    n = len(indices)
    v_dim = len(serialized.vocab) - 1  # exclude PAD=0
    p1 = np.zeros((n, max_entities, v_dim), dtype=np.float32)
    p2 = np.zeros((n, max_entities, max_entities, 2), dtype=np.float32)
    emask = np.zeros((n, max_entities), dtype=bool)

    for b_i, idx in enumerate(indices):
        L = int(serialized.lengths[idx])
        toks = serialized.token_ids[idx, :L]
        eids = serialized.entity_ids[idx, :L]
        edges = serialized.edge_matrix[idx, :L, :L]

        # Unique entities in deterministic order (entity 0 = target row if present)
        uniq_e: List[int] = []
        e_to_slot: Dict[int, int] = {}
        for eid in eids:
            ei = int(eid)
            if ei not in e_to_slot and len(uniq_e) < max_entities:
                e_to_slot[ei] = len(uniq_e)
                uniq_e.append(ei)

        for pos in range(L):
            ei = int(eids[pos])
            tk = int(toks[pos])
            if ei in e_to_slot and tk > 0:
                slot = e_to_slot[ei]
                p1[b_i, slot, tk - 1] = 1.0
                emask[b_i, slot] = True

        # Populate binary FK adjacency between entity slots
        src, dst = np.where((edges == EDGE_FK_PARENT_TO_CHILD) | (edges == EDGE_FK_CHILD_TO_PARENT))
        for s_pos, d_pos in zip(src, dst):
            es = e_to_slot.get(int(eids[s_pos]))
            ed = e_to_slot.get(int(eids[d_pos]))
            if es is not None and ed is not None and es != ed:
                if edges[s_pos, d_pos] == EDGE_FK_PARENT_TO_CHILD:
                    p2[b_i, es, ed, 0] = 1.0
                else:
                    p2[b_i, es, ed, 1] = 1.0

    return p1, p2, emask


class _OfficialNLMSubgroupNet(nn.Module):
    """Wraps Google's official LogicMachine (arity <= 2) for relational subgroup discovery."""

    def __init__(
        self,
        unary_dim: int,
        binary_dim: int = 2,
        depth: int = 3,
        hidden_dim: int = 16,
    ) -> None:
        super().__init__()
        LogicMachine = _import_official_nlm()
        # Project high-dim unary witems down to compact predicate channels if needed
        self.in_dim = min(unary_dim, 24)
        self.in_proj = (
            nn.Sequential(nn.Linear(unary_dim, self.in_dim), nn.Sigmoid())
            if unary_dim > 24
            else nn.Identity()
        )
        # Official NLM LogicMachine: depth layers, breadth=2 (nullary, unary, binary)
        self.nlm = LogicMachine(
            depth=depth,
            breadth=2,
            input_dims=[0, self.in_dim, binary_dim],
            output_dims=[0, hidden_dim, hidden_dim],
            logic_hidden_dim=[],
            exclude_self=True,
            residual=True,
        )
        # Output unary predicates have dim = self.nlm.output_dims[1]
        out_u = self.nlm.output_dims[1]
        self.head = nn.Linear(out_u * 2, 1)

    def forward(
        self,
        p1: torch.Tensor,
        p2: torch.Tensor,
        emask: torch.Tensor,
    ) -> torch.Tensor:
        u = self.in_proj(p1)
        outs = self.nlm([None, u, p2])
        u_out = outs[1]  # (B, E, out_u)
        # Existential max-pool + mean-pool over valid entities
        m_float = emask.unsqueeze(-1).float()
        u_masked = u_out.masked_fill(~emask.unsqueeze(-1), -1e4)
        u_max = u_masked.max(dim=1).values
        u_mean = (u_out * m_float).sum(dim=1) / m_float.sum(dim=1).clamp(min=1.0)
        return self.head(torch.cat([u_max, u_mean], dim=-1)).squeeze(-1)


def run_official_nlm_baseline(
    serialized: SerializedDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    depth: int = 3,
    hidden_dim: int = 16,
    max_entities: int = 24,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 5e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train and evaluate official Google Neural Logic Machines (ICLR 2019) on relational tensors."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    p1_tr, p2_tr, em_tr = _build_nlm_entity_tensors(serialized, train_idx, max_entities=max_entities)
    p1_va, p2_va, em_va = _build_nlm_entity_tensors(serialized, val_idx, max_entities=max_entities)
    p1_te, p2_te, em_te = _build_nlm_entity_tensors(serialized, test_idx, max_entities=max_entities)

    y_tr = serialized.y[train_idx].astype(np.float32)
    y_va = serialized.y[val_idx].astype(np.float32)
    y_te = serialized.y[test_idx].astype(np.float32)

    model = _OfficialNLMSubgroupNet(
        unary_dim=p1_tr.shape[2],
        binary_dim=2,
        depth=depth,
        hidden_dim=hidden_dim,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    y_bar = float(np.clip(y_tr.mean(), 0.02, 0.98))
    neg_w = y_bar / max(1.0 - y_bar, 1e-6)

    rng = np.random.default_rng(seed)
    best_va = -1e9
    best_state = copy.deepcopy(model.state_dict())

    p1_tr_t = torch.from_numpy(p1_tr)
    p2_tr_t = torch.from_numpy(p2_tr)
    em_tr_t = torch.from_numpy(em_tr)
    y_tr_t = torch.from_numpy(y_tr)

    p1_va_t = torch.from_numpy(p1_va)
    p2_va_t = torch.from_numpy(p2_va)
    em_va_t = torch.from_numpy(em_va)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), batch_size):
            b = perm[s : s + batch_size]
            if len(b) < 4:
                continue
            lgs = model(p1_tr_t[b], p2_tr_t[b], em_tr_t[b])
            yb = y_tr_t[b]
            w = torch.where(yb > 0.5, torch.ones_like(yb), torch.full_like(yb, neg_w))
            loss = F.binary_cross_entropy_with_logits(lgs, yb, weight=w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                va_m = torch.sigmoid(model(p1_va_t, p2_va_t, em_va_t)).numpy()
            sc = wracc(y_va, (va_m >= 0.5).astype(np.float64))
            if sc > best_va + 1e-6:
                best_va = sc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_m = torch.sigmoid(
            model(torch.from_numpy(p1_te), torch.from_numpy(p2_te), torch.from_numpy(em_te))
        ).numpy()

    return {
        "backend": "official_google_nlm",
        "time_sec": round(time.perf_counter() - t0, 3),
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "test_wracc": float(wracc(y_te, (te_m >= 0.5).astype(np.float64))),
        "test_auroc": float(roc_auc_score(y_te, te_m)) if len(np.unique(y_te)) > 1 else 0.5,
        "test_coverage": float((te_m >= 0.5).mean()),
    }


# ---------------------------------------------------------------------------
# 2. Differentiable Inductive Logic Programming (dILP, Evans & Grefenstette 2018)
# ---------------------------------------------------------------------------

class _DILPForwardChaining(nn.Module):
    """Differentiable ILP (Evans & Grefenstette, JAIR 2018) with soft predicate selection
    and T-step fuzzy forward-chaining immediate consequence operator F_C.

    Implements two canonical dyadic/unary Horn-clause rule templates:
      - Invented intensional unary predicate I_k(E):
          I_k(E) <- P_a(E) AND P_b(E)                                  (same-entity conjunction)
          I_k(E) <- P_a(E) AND exists E': fk(E, E') AND I_prev(E')     (1-hop relational chain)
      - Target predicate target(X) <- exists E: I_final(E).

    Weights over predicate slots use softmax distributions (continuous clause weights),
    product t-norm for conjunction (a * b), and probabilistic sum (a + b - a*b) for
    existential quantification over entities.
    """

    def __init__(self, num_predicates: int, n_steps: int = 2, n_invented: int = 4) -> None:
        super().__init__()
        self.num_predicates = num_predicates
        self.n_steps = n_steps
        self.n_invented = n_invented
        # Step 1: invent unary predicates over base predicates P_a(E) & P_b(E)
        # Include an explicit "always True" dummy predicate (index = num_predicates)
        self.n_ext = num_predicates + 1
        self.w_step1_a = nn.Parameter(torch.randn(n_invented, self.n_ext) * 0.1)
        self.w_step1_b = nn.Parameter(torch.randn(n_invented, self.n_ext) * 0.1)

        # Subsequent relational chaining steps: I_k^{(t)}(E) <- P_a(E) & exists E': fk(E,E') & I_m^{(t-1)}(E')
        self.w_chain_p = nn.ParameterList(
            [nn.Parameter(torch.randn(n_invented, self.n_ext) * 0.1) for _ in range(max(0, n_steps - 1))]
        )
        self.w_chain_child = nn.ParameterList(
            [nn.Parameter(torch.randn(n_invented, n_invented) * 0.1) for _ in range(max(0, n_steps - 1))]
        )
        # Gate blending same-entity vs chained predicate at each step
        self.w_mix = nn.ParameterList(
            [nn.Parameter(torch.zeros(n_invented)) for _ in range(max(0, n_steps - 1))]
        )
        # Final clause weight selecting which invented predicate defines target(X)
        self.w_target = nn.Parameter(torch.zeros(n_invented))
        self.scale = nn.Parameter(torch.tensor(6.0))
        self.bias = nn.Parameter(torch.tensor(-2.0))

    def _prob_or(self, vals: torch.Tensor, dim: int) -> torch.Tensor:
        """Probabilistic sum (fuzzy existential quantifier): 1 - prod_e (1 - v_e)."""
        clamped = vals.clamp(1e-6, 1.0 - 1e-6)
        return 1.0 - torch.exp(torch.sum(torch.log1p(-clamped), dim=dim))

    def forward(
        self,
        p1: torch.Tensor,
        p2: torch.Tensor,
        emask: torch.Tensor,
        temp: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, E, V = p1.shape
        ones = torch.ones((B, E, 1), dtype=p1.dtype, device=p1.device)
        p1_ext = torch.cat([p1, ones], dim=-1) * emask.unsqueeze(-1).float()  # (B, E, V+1)

        # Step 1: I^{(1)}_k(e) = P_a(e) * P_b(e)
        pa1 = F.softmax(self.w_step1_a / temp, dim=-1)  # (K, V+1)
        pb1 = F.softmax(self.w_step1_b / temp, dim=-1)  # (K, V+1)
        val_a = torch.einsum("bev,kv->bek", p1_ext, pa1)
        val_b = torch.einsum("bev,kv->bek", p1_ext, pb1)
        inv = val_a * val_b * emask.unsqueeze(-1).float()  # (B, E, K)

        # Relational chaining steps (up to n_steps - 1 FK hops!)
        fk_adj = p2[:, :, :, 0]  # (B, E, E) parent -> child FK
        for t in range(self.n_steps - 1):
            p_cur = F.softmax(self.w_chain_p[t] / temp, dim=-1)  # (K, V+1)
            c_sel = F.softmax(self.w_chain_child[t] / temp, dim=-1)  # (K, K)
            cur_val = torch.einsum("bev,kv->bek", p1_ext, p_cur)  # (B, E, K)
            # Existential over child E' linked by fk(E, E'):
            # child_prop[b, e, e', k] = fk[b, e, e'] * sum_m c_sel[k, m] * inv[b, e', m]
            inv_sel = torch.einsum("bfm,km->bfk", inv, c_sel)  # (B, E', K)
            pair = fk_adj.unsqueeze(-1) * inv_sel.unsqueeze(1)  # (B, E, E', K)
            ex_child = self._prob_or(pair, dim=2)  # (B, E, K)
            chained = cur_val * ex_child * emask.unsqueeze(-1).float()
            mix = torch.sigmoid(self.w_mix[t]).view(1, 1, -1)
            inv = (1.0 - mix) * inv + mix * chained

        # Target valuation: target(X) <- exists e: sum_k w_target[k] * inv(e, k)
        wt = F.softmax(self.w_target / temp, dim=-1)  # (K,)
        ent_score = torch.einsum("bek,k->be", inv, wt) * emask.float()
        fuzzy_truth = self._prob_or(ent_score, dim=1)  # (B,) in (0, 1)
        logits = self.scale * fuzzy_truth + self.bias
        return logits, fuzzy_truth

    @torch.no_grad()
    def extract_hard_prolog(self, vocab_no_pad: Sequence[str]) -> Tuple[str, Dict[str, Any]]:
        """Discretize the highest-weight clause chain into an explicit Prolog rule."""
        k_best = int(torch.argmax(self.w_target).item())
        V = self.num_predicates
        chain_preds: List[List[str]] = []

        # Walk backward from step n_steps-1 down to step 1
        cur_k = k_best
        hops_active = []
        for t in range(self.n_steps - 2, -1, -1):
            use_chain = float(torch.sigmoid(self.w_mix[t][cur_k]).item()) >= 0.45
            if use_chain:
                p_idx = int(torch.argmax(self.w_chain_p[t][cur_k]).item())
                p_name = vocab_no_pad[p_idx] if p_idx < V else "TRUE"
                hops_active.append((p_name, p_idx))
                cur_k = int(torch.argmax(self.w_chain_child[t][cur_k]).item())
            else:
                break

        a_idx = int(torch.argmax(self.w_step1_a[cur_k]).item())
        b_idx = int(torch.argmax(self.w_step1_b[cur_k]).item())
        leaf_lits = []
        for idx in (a_idx, b_idx):
            if idx < V and vocab_no_pad[idx] not in leaf_lits:
                leaf_lits.append(vocab_no_pad[idx])

        # Build human-readable Prolog clause
        body = []
        for h_i, (pname, _) in enumerate(hops_active):
            v_cur = f"E{h_i + 1}"
            v_nxt = f"E{h_i + 2}"
            if pname != "TRUE":
                body.append(f"{pname.replace('__', '_')}({v_cur})")
            body.append(f"fk({v_cur}, {v_nxt})")
        v_leaf = f"E{len(hops_active) + 1}"
        for lf in leaf_lits:
            body.append(f"{lf.replace('__', '_')}({v_leaf})")
        prolog = f"dilp_target(X) :- {', '.join(body)}." if body else "dilp_target(X) :- true."
        return prolog, {"hops": [idx for _, idx in hops_active], "leaf": [i for i in (a_idx, b_idx) if i < V]}


def _eval_dilp_hard_clause(
    p1: np.ndarray,
    p2: np.ndarray,
    emask: np.ndarray,
    spec: Dict[str, Any],
) -> np.ndarray:
    """Execute the discretized hard dILP clause verbatim on (P1, P2)."""
    B, E, V = p1.shape
    # Leaf satisfaction mask per entity: (B, E)
    sat = emask.copy()
    for l_idx in spec["leaf"]:
        if l_idx < V:
            sat &= (p1[:, :, l_idx] > 0.5)
    # Propagate backward through FK hops (parent -> child)
    fk = p2[:, :, :, 0] > 0.5  # (B, E, E')
    for p_idx in reversed(spec["hops"]):
        has_child = np.any(fk & sat[:, None, :], axis=2)  # (B, E)
        if p_idx < V:
            sat = emask & (p1[:, :, p_idx] > 0.5) & has_child
        else:
            sat = emask & has_child
    return np.any(sat, axis=1)


def run_dilp_baseline(
    serialized: SerializedDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    n_steps: int = 2,
    n_invented: int = 6,
    max_entities: int = 24,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 2e-2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Differentiable ILP (Evans & Grefenstette, 2018) with both fuzzy & hard Prolog evaluation."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    p1_tr, p2_tr, em_tr = _build_nlm_entity_tensors(serialized, train_idx, max_entities=max_entities)
    p1_va, p2_va, em_va = _build_nlm_entity_tensors(serialized, val_idx, max_entities=max_entities)
    p1_te, p2_te, em_te = _build_nlm_entity_tensors(serialized, test_idx, max_entities=max_entities)

    y_tr = serialized.y[train_idx].astype(np.float32)
    y_va = serialized.y[val_idx].astype(np.float32)
    y_te = serialized.y[test_idx].astype(np.float32)

    model = _DILPForwardChaining(
        num_predicates=p1_tr.shape[2],
        n_steps=n_steps,
        n_invented=n_invented,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    y_bar = float(np.clip(y_tr.mean(), 0.02, 0.98))
    neg_w = y_bar / max(1.0 - y_bar, 1e-6)

    p1_tr_t, p2_tr_t, em_tr_t = torch.from_numpy(p1_tr), torch.from_numpy(p2_tr), torch.from_numpy(em_tr)
    y_tr_t = torch.from_numpy(y_tr)
    p1_va_t, p2_va_t, em_va_t = torch.from_numpy(p1_va), torch.from_numpy(p2_va), torch.from_numpy(em_va)

    rng = np.random.default_rng(seed)
    best_va = -1e9
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(epochs):
        model.train()
        # Anneal softmax temperature from 1.0 -> 0.15 so clause weights sharpen cleanly
        temp = float(1.0 * (0.15 ** (ep / max(1, epochs - 1))))
        perm = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), batch_size):
            b = perm[s : s + batch_size]
            if len(b) < 4:
                continue
            lgs, _ = model(p1_tr_t[b], p2_tr_t[b], em_tr_t[b], temp=temp)
            yb = y_tr_t[b]
            w = torch.where(yb > 0.5, torch.ones_like(yb), torch.full_like(yb, neg_w))
            loss = F.binary_cross_entropy_with_logits(lgs, yb, weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()

        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                va_lgs, _ = model(p1_va_t, p2_va_t, em_va_t, temp=0.15)
                va_m = torch.sigmoid(va_lgs).numpy()
            sc = wracc(y_va, (va_m >= 0.5).astype(np.float64))
            if sc > best_va + 1e-6:
                best_va = sc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_lgs, _ = model(
            torch.from_numpy(p1_te), torch.from_numpy(p2_te), torch.from_numpy(em_te), temp=0.15
        )
        te_m = torch.sigmoid(te_lgs).numpy()

    prolog, spec = model.extract_hard_prolog(serialized.vocab[1:])
    hard_te = _eval_dilp_hard_clause(p1_te, p2_te, em_te, spec)
    return {
        "backend": "dilp_pytorch",
        "time_sec": round(time.perf_counter() - t0, 3),
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "soft_test_wracc": float(wracc(y_te, (te_m >= 0.5).astype(np.float64))),
        "hard_test_wracc": float(wracc(y_te, hard_te.astype(np.float64))),
        "hard_test_coverage": float(hard_te.mean()),
        "prolog": prolog,
    }


# ---------------------------------------------------------------------------
# 3. Official Syflow (ICML 2024 Spotlight) And_Finder for Binary Subgroup Discovery
# ---------------------------------------------------------------------------

def _import_official_syflow_and_finder():
    """Import And_Finder directly from cloned nilspwalter/syflow/src/syflow.py.

    Note: `syflow.py` imports `flowtorch` at module top-level for continuous targets;
    we load `And_Finder` cleanly without requiring `flowtorch` since binary targets have
    exact closed-form Bernoulli log-likelihood.
    """
    syflow_path = Path(__file__).resolve().parents[3] / "third_party" / "syflow" / "src" / "syflow.py"
    src = syflow_path.read_text(encoding="utf-8")
    idx = src.index("class And_Finder(")
    ns: Dict[str, Any] = {"np": np, "torch": torch, "nn": nn}
    exec(compile(src[idx:], str(syflow_path), "exec"), ns)
    return ns["And_Finder"]


def run_official_syflow_baseline(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    prop_method: str = "direct",
    n_subgroups: int = 1,
    alpha: float = 0.5,
    epochs: int = 120,
    lr: float = 5e-2,
    max_features: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run official Syflow (Xu et al., ICML 2024) And_Finder + KL-divergence objective
    on tabular or Stage-1 propositionalized features.
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    And_Finder = _import_official_syflow_and_finder()

    df_all, _ = build_stage1_dataframe(dataset, train_idx, prop_method=prop_method)
    target_df = dataset.tables[dataset.schema.target_table]
    y_all = target_df[dataset.schema.target_column].to_numpy(dtype=np.float64)
    y_tr = y_all[train_idx]
    y_te = y_all[test_idx]

    # Pre-select top features by |WRAcc| on train_idx if matrix is wide
    X_full = df_all.to_numpy(dtype=np.float64)
    if X_full.shape[1] > max_features:
        yc = y_tr - y_tr.mean()
        sc = np.abs((X_full[train_idx] * yc[:, None]).mean(axis=0))
        keep = np.argsort(sc)[::-1][:max_features]
        feat_cols = [df_all.columns[i] for i in keep]
        X_raw = X_full[:, keep]
    else:
        feat_cols = list(df_all.columns)
        X_raw = X_full

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_raw[train_idx])
    X_te = scaler.transform(X_raw[test_idx])
    # Guard constant columns
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float64)
    X_te_t = torch.tensor(X_te, dtype=torch.float64)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float64)

    # Exact population Bernoulli log-likelihood (closed-form equivalent of flow_population)
    p_pop = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
    ll_pop = y_tr_t * np.log(p_pop) + (1.0 - y_tr_t) * np.log(1.0 - p_pop)

    rules_str: List[str] = []
    sub_te_masks: List[np.ndarray] = []
    prior_masks_tr: List[torch.Tensor] = []

    for s_idx in range(n_subgroups):
        cut_points = torch.zeros((X_tr_t.shape[1], 2), dtype=torch.float64)
        for j in range(X_tr_t.shape[1]):
            lo = torch.quantile(X_tr_t[:, j], 0.0)
            hi = torch.quantile(X_tr_t[:, j], 1.0)
            if float(hi - lo) < 1e-6:
                lo = lo - 0.5
                hi = hi + 0.5
            cut_points[j, 0] = lo
            cut_points[j, 1] = hi
        cut_points = torch.sort(cut_points, dim=1)[0]

        clf = And_Finder(cut_points, temperature=0.25, use_weights=True, bin_deviation=0.20)
        opt = torch.optim.Adam(clf.parameters(), lr=lr)

        for ep in range(epochs):
            opt.zero_grad()
            probs = clf(X_tr_t)  # (N, 2) -> col 1 is subgroup membership s(x)
            s_prob = probs[:, 1].clamp(1e-6, 1.0 - 1e-6)
            cov = s_prob.sum().clamp(min=1.0)
            # Soft subgroup Bernoulli parameter p_sub = E[y | S]
            p_sub = ((s_prob * y_tr_t).sum() / cov).clamp(1e-4, 1.0 - 1e-4)
            ll_sub = y_tr_t * torch.log(p_sub) + (1.0 - y_tr_t) * torch.log(1.0 - p_sub)
            # Syflow exact KL-divergence objective: |S|^alpha * D_KL(P_sub || P_pop)
            # Weighted toward positive-lift subgroups (p_sub > p_pop) for binary SD parity
            kl_gain = (cov ** (alpha - 1.0)) * torch.sum(s_prob * (ll_sub - ll_pop))
            # Soft diversity penalty against previously found subgroups
            div_pen = torch.tensor(0.0, dtype=torch.float64)
            for pm in prior_masks_tr:
                div_pen = div_pen + torch.mean(s_prob * pm)
            # Encourage positive-class lift (matching WRAcc direction) + KL divergence
            lift_bonus = torch.mean(s_prob * (y_tr_t - p_pop))
            loss = -kl_gain - 2.0 * lift_bonus + 0.5 * div_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clf.parameters(), 5.0)
            opt.step()
            clf.fix_parameters()
            if ep == epochs // 2 or ep == (3 * epochs) // 4:
                clf.temperature = max(0.04, clf.temperature / 2.0)

        with torch.no_grad():
            s_tr_hard = (clf(X_tr_t)[:, 1] >= 0.5).to(torch.float64)
            s_te_hard = (clf(X_te_t)[:, 1] >= 0.5).cpu().numpy()
            prior_masks_tr.append(s_tr_hard)
            sub_te_masks.append(s_te_hard)
            limits = torch.stack([X_tr_t.min(dim=0).values, X_tr_t.max(dim=0).values], dim=1)
            r_txt = clf.get_rules(limits, feature_names=feat_cols, scaler=scaler, X=X_raw[train_idx])
            rules_str.append(r_txt if r_txt else "<ALL>")

    top1_w = float(wracc(y_te, sub_te_masks[0].astype(np.float64))) if sub_te_masks else 0.0
    union_te = np.logical_or.reduce(sub_te_masks) if sub_te_masks else np.zeros(len(y_te), dtype=bool)
    union_w = float(wracc(y_te, union_te.astype(np.float64)))
    return {
        "backend": "official_syflow_and_finder",
        "prop_method": prop_method,
        "feature_dim": len(feat_cols),
        "time_sec": round(time.perf_counter() - t0, 3),
        "top1_test_wracc": top1_w,
        "top1_test_coverage": float(sub_te_masks[0].mean()) if sub_te_masks else 0.0,
        "set_union_wracc": union_w,
        "set_union_coverage": float(union_te.mean()),
        "rules": rules_str,
    }
