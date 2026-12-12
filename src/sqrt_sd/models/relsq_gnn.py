"""RelSQ-GNN: Sparse O(|E|) Sum-Aggregating Relational GNN with Subgroup Queries,
Differentiable Language Bias, Executable Prolog Rule Extraction, and Boosting-Style
Iterative Covering for Multi-Rule Subgroup Discovery.

Directly addresses the two core architectural limitations exposed in dense RelSQ:
  1. Replaces O(M^2) dense self-attention with sparse O(|E|) PyTorch Geometric RGCNConv
     (sum-aggregating relational message passing + residual gated FFN) so both memory and
     runtime scale linearly in rows-per-entity M and sum aggregation escapes 3-way parity saddles.
  2. Adds iterative boosting/covering (ordered rule-list extraction with training-split MDL
     stopping) so RelSQ-GNN discovers compact multi-rule Prolog lists on disjunctive benchmarks
     (e.g., Tic-Tac-Toe, Mushroom, Planted K*=2) without sacrificing single-rule interpretability.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, global_max_pool, global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax

from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import SerializedDataset
from sklearn.metrics import roc_auc_score as auroc
from sqrt_sd.metrics.subgroup import wracc
from sqrt_sd.models.aggregate_rule_extraction import (
    ExtractedHardRule,
    extract_and_evaluate_hard_rule,
)
from sqrt_sd.models.losses import nuisance_conditioned_loss
from sqrt_sd.models.mdl import evaluate_mdl_addition
from sqrt_sd.models.rule_extraction import (
    RelationalClause,
    evaluate_relational_clause,
    extract_subgroup_rules,
)


@dataclass
class RelSQGNNConfig:
    vocab_size: int
    num_tables: int
    d_model: int = 64
    n_layers: int = 2
    num_relations: int = 4  # SELF=1, SAME_ENTITY=2, FK_P2C=3, FK_C2P=4 -> 0..3
    num_subgroups: int = 1
    dropout: float = 0.1
    pooling_agg: str = "hybrid"  # "existential" or "hybrid"
    aggr: str = "add"  # "add" (sum) or "mean" (PyG RGCNConv default)
    readout: str = "max_attn"  # "max_attn" | "max" | "attn" | "mean"
    use_row_hub: bool = False  # True -> O(MC) virtual row-hub star graph instead of O(MC^2) cliques
    num_bases: Optional[int] = None


@dataclass
class SparseGraphBatch:
    token_ids: torch.Tensor      # (N_nodes,)
    table_ids: torch.Tensor      # (N_nodes,)
    token_costs: torch.Tensor    # (N_nodes,)
    edge_index: torch.Tensor     # (2, N_edges)
    edge_type: torch.Tensor      # (N_edges,) in {0, 1, 2, 3}
    batch: torch.Tensor          # (N_nodes,) entity index 0..B-1
    pos_in_seq: torch.Tensor     # (N_nodes,) original position 0..max_len-1 (-1 for virtual hub nodes)
    is_real_token: torch.Tensor  # (N_nodes,) bool mask (False for virtual hub nodes)
    num_graphs: int
    max_seq_len: int


def build_sparse_entity_graphs(
    serialized: SerializedDataset,
    indices: Sequence[int],
    use_row_hub: bool = False,
) -> List[Dict[str, np.ndarray]]:
    """Pre-extract sparse edge lists per entity (done once per dataset).

    When `use_row_hub=False`, uses pairwise SAME_ENTITY cliques (O(M C^2) edges).
    When `use_row_hub=True`, inserts one lightweight virtual row-hub node per database tuple:
      - Each token connects ONLY to its tuple's hub node (2C edges instead of C(C-1))
      - Each foreign-key link connects parent_hub <-> child_hub (2 edges instead of C1*C2)
    reducing edge count from O(M C^2) to O(M C) while preserving exact co-reference binding!
    """
    hub_tok_id = len(serialized.vocab)  # Dedicated embedding slot for virtual row-hub nodes
    graphs: List[Dict[str, np.ndarray]] = []
    for idx in indices:
        L = int(serialized.lengths[idx])
        if L <= 0:
            L = 1
        tok = serialized.token_ids[idx, :L].astype(np.int64, copy=True)
        tbl = np.clip(serialized.table_ids[idx, :L], 0, None).astype(np.int64, copy=True)
        cst = serialized.token_costs[idx, :L].astype(np.float32, copy=True)
        rel = serialized.edge_matrix[idx, :L, :L]

        if not use_row_hub:
            src, dst = np.where((rel >= 1) & (rel <= 4))
            if len(src) == 0:
                src = np.arange(L, dtype=np.int64)
                dst = np.arange(L, dtype=np.int64)
                et = np.zeros(L, dtype=np.int64)
            else:
                et = (rel[src, dst] - 1).astype(np.int64)
            graphs.append(
                {
                    "token_ids": tok,
                    "table_ids": tbl,
                    "token_costs": cst,
                    "src": src.astype(np.int64),
                    "dst": dst.astype(np.int64),
                    "edge_type": et,
                    "pos_in_seq": np.arange(L, dtype=np.int64),
                    "is_real": np.ones(L, dtype=bool),
                    "length": L,
                    "num_nodes": L,
                }
            )
            continue

        # Row-hub star construction: O(MC) edges!
        eids = serialized.entity_ids[idx, :L]
        uniq_eids: Dict[int, int] = {}
        hub_tbls: List[int] = []
        rep_pos: Dict[int, int] = {}
        for p in range(L):
            eid = int(eids[p])
            if eid not in uniq_eids:
                uniq_eids[eid] = L + len(uniq_eids)
                hub_tbls.append(int(tbl[p]))
                rep_pos[eid] = p

        n_hubs = len(uniq_eids)
        n_nodes = L + n_hubs
        all_tok = np.concatenate([tok, np.full(n_hubs, hub_tok_id, dtype=np.int64)])
        all_tbl = np.concatenate([tbl, np.asarray(hub_tbls, dtype=np.int64)])
        all_cst = np.concatenate([cst, np.zeros(n_hubs, dtype=np.float32)])
        pos_arr = np.concatenate([np.arange(L, dtype=np.int64), np.full(n_hubs, -1, dtype=np.int64)])
        real_arr = np.concatenate([np.ones(L, dtype=bool), np.zeros(n_hubs, dtype=bool)])

        s_list: List[int] = []
        d_list: List[int] = []
        t_list: List[int] = []
        # Self-loops on all nodes (edge_type=0)
        for u in range(n_nodes):
            s_list.append(u)
            d_list.append(u)
            t_list.append(0)
        # Bidirectional token <-> tuple hub edges (edge_type=1, SAME_ENTITY)
        for p in range(L):
            h_node = uniq_eids[int(eids[p])]
            s_list.extend((p, h_node))
            d_list.extend((h_node, p))
            t_list.extend((1, 1))
        # Hub-to-hub FK edges (edge_type=2 for P2C, 3 for C2P)
        eid_items = list(uniq_eids.items())
        for i_e in range(len(eid_items)):
            eid_a, hub_a = eid_items[i_e]
            pa = rep_pos[eid_a]
            for j_e in range(i_e + 1, len(eid_items)):
                eid_b, hub_b = eid_items[j_e]
                pb = rep_pos[eid_b]
                r_ab = int(rel[pa, pb])
                if r_ab in (3, 4):
                    s_list.append(hub_a)
                    d_list.append(hub_b)
                    t_list.append(r_ab - 1)
                    r_ba = int(rel[pb, pa])
                    s_list.append(hub_b)
                    d_list.append(hub_a)
                    t_list.append((r_ba - 1) if r_ba in (3, 4) else (5 - r_ab))

        graphs.append(
            {
                "token_ids": all_tok,
                "table_ids": all_tbl,
                "token_costs": all_cst,
                "src": np.asarray(s_list, dtype=np.int64),
                "dst": np.asarray(d_list, dtype=np.int64),
                "edge_type": np.asarray(t_list, dtype=np.int64),
                "pos_in_seq": pos_arr,
                "is_real": real_arr,
                "length": L,
                "num_nodes": n_nodes,
            }
        )
    return graphs


def collate_sparse_graphs(
    graphs: Sequence[Dict[str, np.ndarray]],
    device: torch.device = torch.device("cpu"),
) -> SparseGraphBatch:
    """Pack a mini-batch of sparse entity graphs into a single PyG disjoint union (O(|E|))."""
    toks, tbls, csts, batches, poss, reals = [], [], [], [], [], []
    srcs, dsts, ets = [], [], []
    offset = 0
    max_len = 1
    for b_i, g in enumerate(graphs):
        L = int(g["length"])
        N_n = int(g.get("num_nodes", L))
        max_len = max(max_len, L)
        toks.append(g["token_ids"])
        tbls.append(g["table_ids"])
        csts.append(g["token_costs"])
        batches.append(np.full(N_n, b_i, dtype=np.int64))
        poss.append(g.get("pos_in_seq", np.arange(N_n, dtype=np.int64)))
        reals.append(g.get("is_real", np.ones(N_n, dtype=bool)))
        srcs.append(g["src"] + offset)
        dsts.append(g["dst"] + offset)
        ets.append(g["edge_type"])
        offset += N_n

    edge_index = np.stack([np.concatenate(srcs), np.concatenate(dsts)], axis=0)
    return SparseGraphBatch(
        token_ids=torch.as_tensor(np.concatenate(toks), dtype=torch.long, device=device),
        table_ids=torch.as_tensor(np.concatenate(tbls), dtype=torch.long, device=device),
        token_costs=torch.as_tensor(np.concatenate(csts), dtype=torch.float32, device=device),
        edge_index=torch.as_tensor(edge_index, dtype=torch.long, device=device),
        edge_type=torch.as_tensor(np.concatenate(ets), dtype=torch.long, device=device),
        batch=torch.as_tensor(np.concatenate(batches), dtype=torch.long, device=device),
        pos_in_seq=torch.as_tensor(np.concatenate(poss), dtype=torch.long, device=device),
        is_real_token=torch.as_tensor(np.concatenate(reals), dtype=torch.bool, device=device),
        num_graphs=len(graphs),
        max_seq_len=max_len,
    )


class GatedRGCNBlock(nn.Module):
    """Sparse O(|E|) RGCNConv block with explicit aggregation ('add' or 'mean') and residual skip."""

    def __init__(
        self,
        d_model: int,
        num_relations: int = 4,
        dropout: float = 0.1,
        aggr: str = "add",
        num_bases: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.conv = RGCNConv(
            in_channels=d_model,
            out_channels=d_model,
            num_relations=num_relations,
            num_bases=num_bases,
            aggr=aggr,
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        return h + self.drop(F.relu(self.conv(h, edge_index, edge_type)))


class RelSQGNNModel(nn.Module):
    """Sparse O(|E|) RelSQ-GNN model with configurable RGCNConv aggregation ('add' vs 'mean'),
    configurable readout ('max_attn', 'max', 'attn', 'mean'), and optional virtual row-hub nodes."""

    def __init__(self, cfg: RelSQGNNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        # +1 extra token slot for optional virtual row-hub nodes
        self.token_emb = nn.Embedding(cfg.vocab_size + 1, cfg.d_model, padding_idx=0)
        self.table_emb = nn.Embedding(max(1, cfg.num_tables), cfg.d_model)

        self.blocks = nn.ModuleList(
            [
                GatedRGCNBlock(
                    d_model=cfg.d_model,
                    num_relations=cfg.num_relations,
                    dropout=cfg.dropout,
                    aggr=cfg.aggr,
                    num_bases=cfg.num_bases,
                )
                for _ in range(cfg.n_layers)
            ]
        )

        # Subgroup query cross-attention (pure O(|V|) segment softmax!)
        self.queries = nn.Parameter(torch.randn(cfg.num_subgroups, cfg.d_model) * 0.05)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model)

        if cfg.readout == "max_attn":
            base_dim = 3 * cfg.d_model
        else:
            base_dim = cfg.d_model

        if cfg.pooling_agg == "hybrid":
            self.agg_gate = nn.Linear(cfg.d_model, cfg.num_subgroups)
            head_in = base_dim + 1
        else:
            self.agg_gate = None
            head_in = base_dim

        self.slot_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(head_in, cfg.d_model),
                    nn.ReLU(),
                    nn.Linear(cfg.d_model, 1),
                )
                for _ in range(cfg.num_subgroups)
            ]
        )

    def forward_from_h0(
        self,
        h0: torch.Tensor,
        batch_data: SparseGraphBatch,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        B = batch_data.num_graphs
        K = self.cfg.num_subgroups
        h = h0
        for blk in self.blocks:
            h = blk(h, batch_data.edge_index, batch_data.edge_type)

        # Pool over ALL nodes (including virtual row-hubs where multi-hop joins converge!)
        # while keeping query attention & token-cost regularization strictly on real tokens.
        z_max = global_max_pool(h, batch_data.batch, size=B)
        z_mean = global_mean_pool(h, batch_data.batch, size=B)
        real_mask = batch_data.is_real_token
        h_real = h[real_mask]
        b_real = batch_data.batch[real_mask]
        c_real = batch_data.token_costs[real_mask]
        keys = self.k_proj(h_real)
        vals = self.v_proj(h_real)
        scale = float(self.cfg.d_model) ** -0.5

        logits_list = []
        alphas = []
        cost_losses = []
        gates_all = torch.sigmoid(self.agg_gate(h_real)) if self.agg_gate is not None else None

        for k in range(K):
            scores_k = (keys @ self.queries[k]) * scale
            alpha_k = pyg_softmax(scores_k, b_real, num_nodes=B)
            z_ex = torch.zeros((B, self.cfg.d_model), dtype=h.dtype, device=h.device)
            z_ex.index_add_(0, b_real, alpha_k.unsqueeze(-1) * vals)

            cost_k = torch.zeros(B, dtype=h.dtype, device=h.device)
            cost_k.index_add_(0, b_real, alpha_k * c_real)
            cost_losses.append(cost_k.mean())

            if self.cfg.readout == "max":
                base_feat = z_max
            elif self.cfg.readout == "attn":
                base_feat = z_ex
            elif self.cfg.readout == "mean":
                base_feat = z_mean
            else:
                base_feat = torch.cat([z_max, z_mean, z_ex], dim=-1)

            if gates_all is not None:
                g_k = gates_all[:, k]
                cnt_k = torch.zeros(B, dtype=h.dtype, device=h.device)
                cnt_k.index_add_(0, b_real, g_k)
                log_cnt = torch.log1p(cnt_k).unsqueeze(-1)
                feat_k = torch.cat([base_feat, log_cnt], dim=-1)
            else:
                feat_k = base_feat

            logits_list.append(self.slot_heads[k](feat_k).squeeze(-1))
            alphas.append(alpha_k)

        logits = torch.stack(logits_list, dim=-1)
        memberships = torch.sigmoid(logits)
        return logits, memberships, torch.stack(cost_losses).mean(), alphas

    def forward(
        self,
        batch_data: SparseGraphBatch,
        return_node_scores: bool = False,
    ) -> Dict[str, torch.Tensor]:
        tbl_safe = batch_data.table_ids.clamp(0, max(0, self.cfg.num_tables - 1))
        h0 = self.token_emb(batch_data.token_ids) + self.table_emb(tbl_safe)
        logits, memberships, cost_loss, alphas = self.forward_from_h0(h0, batch_data)
        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "memberships": memberships,
            "cost_loss": cost_loss,
        }
        if return_node_scores:
            B = batch_data.num_graphs
            K = self.cfg.num_subgroups
            real_mask = batch_data.is_real_token
            b_real = batch_data.batch[real_mask]
            pos_real = batch_data.pos_in_seq[real_mask]
            dense_imp = torch.zeros(
                (B, K, batch_data.max_seq_len), dtype=h0.dtype, device=h0.device
            )
            for k in range(K):
                dense_imp[b_real, k, pos_real] = alphas[k]
            out["rollout_attn"] = dense_imp
        return out


def predict_relsq_gnn(
    model: RelSQGNNModel,
    graphs: Sequence[Dict[str, np.ndarray]],
    max_seq_len: int,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
    return_rollout: bool = False,
) -> Dict[str, np.ndarray]:
    """Run inference; when return_rollout=True, compute exact input-gradient witness attribution
    |d logit_k / d h0_i| blended with query attention alpha_k so witness-tree extraction traces
    active multi-hop RGCNConv + max-pool paths accurately."""
    model.eval()
    n = len(graphs)
    K = model.cfg.num_subgroups
    mems = np.zeros((n, K), dtype=np.float32)
    lgs = np.zeros((n, K), dtype=np.float32)
    rollout = np.zeros((n, K, max_seq_len), dtype=np.float32) if return_rollout else None

    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        bg = collate_sparse_graphs(graphs[s:e], device=device)
        if not return_rollout:
            with torch.no_grad():
                out = model(bg, return_node_scores=False)
                mems[s:e] = out["memberships"].cpu().numpy()
                lgs[s:e] = out["logits"].cpu().numpy()
        else:
            tbl_safe = bg.table_ids.clamp(0, max(0, model.cfg.num_tables - 1))
            h0 = (model.token_emb(bg.token_ids) + model.table_emb(tbl_safe)).detach().requires_grad_(True)
            logits, memberships, _, alphas = model.forward_from_h0(h0, bg)
            mems[s:e] = memberships.detach().cpu().numpy()
            lgs[s:e] = logits.detach().cpu().numpy()
            B = bg.num_graphs
            real_mask = bg.is_real_token
            b_real = bg.batch[real_mask]
            pos_real = bg.pos_in_seq[real_mask]
            dense_imp = torch.zeros((B, K, bg.max_seq_len), dtype=h0.dtype, device=h0.device)
            for k in range(K):
                grad_h0 = torch.autograd.grad(
                    logits[:, k].sum(), h0, retain_graph=(k < K - 1), create_graph=False
                )[0]
                sal = torch.norm((grad_h0 * h0.detach())[real_mask], dim=-1)
                sal_sum = torch.zeros(B, dtype=h0.dtype, device=h0.device)
                sal_sum.index_add_(0, b_real, sal)
                sal_norm = sal / (sal_sum[b_real] + 1e-8)
                imp = 0.8 * sal_norm + 0.2 * alphas[k].detach()
                dense_imp[b_real, k, pos_real] = imp
            if rollout is not None:
                r = dense_imp.cpu().numpy()
                rollout[s:e, :, : r.shape[2]] = r

    res: Dict[str, np.ndarray] = {"memberships": mems, "logits": lgs}
    if return_rollout and rollout is not None:
        res["rollout_attn"] = rollout
    return res


def train_relsq_gnn_single_slot(
    dataset: RelationalDataset,
    serialized: SerializedDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    d_model: int = 64,
    n_layers: int = 2,
    pooling_agg: str = "hybrid",
    aggr: str = "add",
    readout: str = "max_attn",
    use_row_hub: bool = False,
    attribution_mode: str = "occlusion",  # "occlusion" | "gradnorm" | "untrained_occlusion" | "univariate"
    use_val_pruning: bool = True,
    abstain_on_nonpositive_val: bool = True,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 1e-3,
    dropout: float = 0.05,
    cost_weight: float = 0.0,
    nuisance_orth_weight: float = 0.0,
    deconfounded: bool = False,
    sample_weights: Optional[np.ndarray] = None,
    head_name: str = "subgroup_1",
    seed: int = 42,
    device_str: str = "cpu",
    precomputed_graphs: Optional[List[Dict[str, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Train a single RelSQ-GNN slot and extract its executable hard Prolog rule."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str)

    if precomputed_graphs is None:
        all_graphs = build_sparse_entity_graphs(
            serialized, range(len(serialized.y)), use_row_hub=use_row_hub
        )
    else:
        all_graphs = precomputed_graphs

    tr_graphs = [all_graphs[int(i)] for i in train_idx]
    va_graphs = [all_graphs[int(i)] for i in val_idx]
    te_graphs = [all_graphs[int(i)] for i in test_idx]
    max_seq = int(serialized.token_ids.shape[1])

    y_tr = serialized.y[train_idx].astype(np.float32)
    y_va = serialized.y[val_idx].astype(np.float32)
    y_te = serialized.y[test_idx].astype(np.float32)

    # Pure univariate extractor-only baseline (zero neural training — directly isolates network value!)
    if attribution_mode == "univariate":
        toks_tr = serialized.token_ids[train_idx]
        mask_tr = serialized.attention_mask[train_idx]
        y_bar_u = float(y_tr.mean())
        vsize = len(serialized.vocab)
        tok_wracc = np.zeros(vsize, dtype=np.float32)
        for tid in range(1, vsize):
            pres = np.any(toks_tr == tid, axis=1).astype(np.float32)
            tok_wracc[tid] = max(0.0, float(np.mean(pres * (y_tr - y_bar_u))))
        roll_u = np.zeros((len(train_idx), 1, max_seq), dtype=np.float32)
        for i_r in range(len(train_idx)):
            L_i = int(serialized.lengths[train_idx[i_r]])
            if L_i <= 0:
                continue
            sc = tok_wracc[toks_tr[i_r, :L_i]]
            s_sum = float(sc.sum())
            if s_sum > 1e-8:
                roll_u[i_r, 0, :L_i] = sc / s_sum
            else:
                roll_u[i_r, 0, :L_i] = 1.0 / L_i
        tr_out_u = {"memberships": y_tr[:, None].astype(np.float32), "rollout_attn": roll_u}
        te_out_u = {
            "memberships": np.full((len(test_idx), 1), y_bar_u, dtype=np.float32),
            "rollout_attn": np.zeros((len(test_idx), 1, max_seq), dtype=np.float32),
        }
        ex_rules = extract_subgroup_rules(
            vocab=serialized.vocab,
            token_ids=toks_tr,
            attention_mask=mask_tr,
            memberships=tr_out_u["memberships"],
            rollout_attn=roll_u,
            edge_matrix=serialized.edge_matrix[train_idx],
            entity_ids=serialized.entity_ids[train_idx],
            y_train=y_tr,
            max_conjuncts=5,
        )
        base_rule = ex_rules[0] if ex_rules else None
        hard = extract_and_evaluate_hard_rule(
            dataset=dataset,
            serialized=serialized,
            train_idx=train_idx,
            test_idx=test_idx,
            tr_out=tr_out_u,
            te_out=te_out_u,
            base_rule=base_rule,
            slot=0,
            head_name=head_name,
            allow_aggregates=(pooling_agg == "hybrid"),
            top_k_witems=12,
            val_idx=val_idx if use_val_pruning else None,
            abstain_on_nonpositive_val=abstain_on_nonpositive_val,
        )
        tr_hard_mask = _evaluate_hard_rule_on_indices(dataset, serialized, hard, base_rule, train_idx)
        return {
            "time_sec": round(time.perf_counter() - t0, 3),
            "num_params": 0,
            "soft_test_wracc": 0.0,
            "soft_test_auroc": 0.5,
            "hard_test_wracc": float(hard.test_wracc),
            "hard_test_coverage": float(hard.test_coverage),
            "soft_hard_fidelity": 0.0,
            "rule_type": hard.rule_type,
            "rule_len": int(hard.rule_len),
            "prolog": hard.prolog,
            "witems": list(hard.witems),
            "test_mask": hard.test_mask,
            "train_mask": tr_hard_mask,
            "base_clause": base_rule.clause if base_rule is not None else None,
            "hard_rule": hard,
        }

    # Optional nuisance residualization for cross-cutting scientific characterization
    y_resid_tr = None
    z_tr = None
    if deconfounded and serialized.nuisance is not None:
        from sklearn.linear_model import Ridge

        z_tr = serialized.nuisance[train_idx].astype(np.float32)
        m0 = Ridge(alpha=1.0).fit(z_tr, y_tr)
        y_resid_tr = (y_tr - m0.predict(z_tr)).astype(np.float32)

    cfg = RelSQGNNConfig(
        vocab_size=len(serialized.vocab),
        num_tables=max(1, len(serialized.table_vocab)),
        d_model=d_model,
        n_layers=n_layers,
        num_subgroups=1,
        dropout=dropout,
        pooling_agg=pooling_agg,
        aggr=aggr,
        readout=readout,
        use_row_hub=use_row_hub,
    )
    model = RelSQGNNModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    sw_tr = (
        np.ones(len(train_idx), dtype=np.float32)
        if sample_weights is None
        else sample_weights[train_idx].astype(np.float32)
    )
    w_sum = float(sw_tr.sum()) + 1e-8
    y_bar = float(np.clip((sw_tr * y_tr).sum() / w_sum, 0.02, 0.98))

    rng = np.random.default_rng(seed)
    best_val_score = -1e9
    best_state = copy.deepcopy(model.state_dict())

    n_train_epochs = 0 if attribution_mode == "untrained_occlusion" else epochs
    for ep in range(n_train_epochs):
        model.train()
        perm = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), batch_size):
            b_pos = perm[s : s + batch_size]
            if len(b_pos) < 4:
                continue
            bg = collate_sparse_graphs([tr_graphs[i] for i in b_pos], device=device)
            yb = torch.as_tensor(y_tr[b_pos], dtype=torch.float32, device=device)
            wb = torch.as_tensor(sw_tr[b_pos], dtype=torch.float32, device=device)

            out = model(bg, return_node_scores=False)
            lgs = out["logits"][:, 0]
            mem = out["memberships"][:, 0]

            if deconfounded and y_resid_tr is not None and z_tr is not None:
                rb = torch.as_tensor(y_resid_tr[b_pos], dtype=torch.float32, device=device)
                zb = torch.as_tensor(z_tr[b_pos], dtype=torch.float32, device=device)
                loss_main, _, _ = nuisance_conditioned_loss(
                    mem[:, None], rb, zb, orth_weight=nuisance_orth_weight, logits=lgs[:, None]
                )
            else:
                per_ex_w = wb * torch.where(yb > 0.5, torch.full_like(yb, 1.0 - y_bar), torch.full_like(yb, y_bar))
                loss_main = (F.binary_cross_entropy_with_logits(lgs, yb, reduction="none") * per_ex_w).mean()

            loss = loss_main + cost_weight * out["cost_loss"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        if (ep + 1) % 2 == 0 or ep == n_train_epochs - 1:
            va_out = predict_relsq_gnn(model, va_graphs, max_seq, device=device, return_rollout=False)
            va_m = va_out["memberships"][:, 0]
            va_auc = float(auroc(y_va, va_m)) if len(np.unique(y_va)) > 1 else 0.5
            va_sc = wracc(y_va, (va_m >= 0.5).astype(np.float64)) + 0.05 * va_auc
            if va_sc > best_val_score + 1e-6:
                best_val_score = va_sc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    tr_out = predict_relsq_gnn(model, tr_graphs, max_seq, device=device, return_rollout=True)
    te_out = predict_relsq_gnn(model, te_graphs, max_seq, device=device, return_rollout=True)

    # Leave-one-out token occlusion drop(v) = max(0, logit(G) - logit(G \ {v}))
    if attribution_mode in ("occlusion", "untrained_occlusion"):
        tr_m0 = tr_out["memberships"][:, 0]
        if attribution_mode == "untrained_occlusion":
            pos_cands = np.where(y_tr > 0.5)[0]
        else:
            pos_cands = np.where((y_tr > 0.5) & (tr_m0 >= 0.5))[0]
        if len(pos_cands) < 5:
            pos_cands = np.argsort(tr_m0)[::-1][: min(32, len(tr_m0))]
        if len(pos_cands) > 48:
            order = np.argsort(tr_m0[pos_cands])[::-1][:48]
            pos_cands = pos_cands[order]

        if len(pos_cands) > 0:
            occ_roll = np.zeros_like(tr_out["rollout_attn"])
            with torch.no_grad():
                for li in pos_cands:
                    g = tr_graphs[int(li)]
                    L = int(g["length"])
                    base_lg = float(model(collate_sparse_graphs([g], device=device))["logits"][0, 0].item())
                    # On wide graphs (L > 48), screen via gradient saliency to top-48 positions
                    # so leave-one-out occlusion stays O(1) in distractor width C!
                    if L > 48:
                        grad_scores = tr_out["rollout_attn"][int(li), 0, :L]
                        cand_pos = np.argsort(grad_scores)[::-1][:48]
                    else:
                        cand_pos = np.arange(L, dtype=np.int64)
                    occ_graphs = []
                    for p in cand_pos:
                        g2 = dict(g)
                        t2 = g["token_ids"].copy()
                        t2[int(p)] = 0
                        g2["token_ids"] = t2
                        occ_graphs.append(g2)
                    lgs_occ = model(collate_sparse_graphs(occ_graphs, device=device))["logits"][:, 0].cpu().numpy()
                    drops = np.maximum(0.0, base_lg - lgs_occ)
                    ds_sum = float(drops.sum())
                    if ds_sum > 1e-8:
                        occ_roll[int(li), 0, cand_pos] = drops / ds_sum
            has_occ = occ_roll[:, 0, :].sum(axis=1) > 0
            tr_out["rollout_attn"][has_occ] = occ_roll[has_occ]
            tr_m_for_extract = tr_out["memberships"].copy()
            if attribution_mode == "untrained_occlusion":
                tr_m_for_extract[:, 0] = 0.0
                tr_m_for_extract[has_occ, 0] = 1.0
            elif int(has_occ.sum()) >= 10:
                tr_m_for_extract[~has_occ, 0] = 0.0
        else:
            tr_m_for_extract = tr_out["memberships"]
    else:
        tr_m_for_extract = tr_out["memberships"]

    ex_rules = extract_subgroup_rules(
        vocab=serialized.vocab,
        token_ids=serialized.token_ids[train_idx],
        attention_mask=serialized.attention_mask[train_idx],
        memberships=tr_m_for_extract,
        rollout_attn=tr_out["rollout_attn"],
        edge_matrix=serialized.edge_matrix[train_idx],
        entity_ids=serialized.entity_ids[train_idx],
        y_train=y_tr,
        max_conjuncts=6,
    )
    base_rule = ex_rules[0] if ex_rules else None

    hard = extract_and_evaluate_hard_rule(
        dataset=dataset,
        serialized=serialized,
        train_idx=train_idx,
        test_idx=test_idx,
        tr_out=tr_out,
        te_out=te_out,
        base_rule=base_rule,
        slot=0,
        head_name=head_name,
        allow_aggregates=(pooling_agg == "hybrid"),
        top_k_witems=12,
        val_idx=val_idx if use_val_pruning else None,
        abstain_on_nonpositive_val=abstain_on_nonpositive_val,
    )

    # Also compute training mask of the extracted hard rule (needed by boosting/covering!)
    tr_hard_mask = _evaluate_hard_rule_on_indices(
        dataset, serialized, hard, base_rule, train_idx
    )

    soft_te_m = te_out["memberships"][:, 0]
    elapsed = time.perf_counter() - t0
    return {
        "time_sec": round(elapsed, 3),
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "soft_test_wracc": float(wracc(y_te, (soft_te_m >= 0.5).astype(np.float64))),
        "soft_test_auroc": float(auroc(y_te, soft_te_m)) if len(np.unique(y_te)) > 1 else 0.5,
        "hard_test_wracc": float(hard.test_wracc),
        "hard_test_coverage": float(hard.test_coverage),
        "soft_hard_fidelity": float(hard.soft_hard_fidelity),
        "rule_type": hard.rule_type,
        "rule_len": int(hard.rule_len),
        "prolog": hard.prolog,
        "witems": list(hard.witems),
        "test_mask": hard.test_mask,
        "train_mask": tr_hard_mask,
        "base_clause": base_rule.clause if base_rule is not None else None,
        "hard_rule": hard,
    }


def _evaluate_hard_rule_on_indices(
    dataset: RelationalDataset,
    serialized: SerializedDataset,
    hard: ExtractedHardRule,
    base_rule: Any,
    indices: np.ndarray,
) -> np.ndarray:
    """Re-execute an extracted hard rule (existential or conditional aggregate) on arbitrary indices."""
    import pandas as pd

    if hard.rule_type == "empty":
        return np.zeros(len(indices), dtype=bool)
    if hard.rule_type == "existential" and base_rule is not None and base_rule.clause is not None:
        return evaluate_relational_clause(
            base_rule.clause,
            serialized.vocab,
            serialized.token_ids[indices],
            serialized.entity_ids[indices],
            serialized.edge_matrix[indices],
            serialized.attention_mask[indices],
        )

    # Conditional COUNT or AVG — parse straight from hard.prolog & hard.witems
    target_tbl = dataset.schema.target_table
    id_col = dataset.schema.tables[target_tbl].primary_key
    n_total = len(dataset.tables[target_tbl])
    target_ids = dataset.tables[target_tbl][id_col].tolist()
    id_to_idx = {tid: i for i, tid in enumerate(target_ids)}

    # Identify child table from witems
    parsed = []
    for w in hard.witems:
        parts = w.split("__")
        if len(parts) == 3:
            parsed.append((parts[0], parts[1], parts[2]))
        elif len(parts) == 2:
            parsed.append((parts[0], parts[1], None))
    if not parsed:
        return np.zeros(len(indices), dtype=bool)

    cname = parsed[0][0]
    fk_col = None
    for fk in dataset.schema.foreign_keys:
        if fk.parent_table == target_tbl and fk.child_table == cname:
            fk_col = fk.child_col
            break
    if fk_col is None or cname not in dataset.tables:
        return np.zeros(len(indices), dtype=bool)

    cdf = dataset.tables[cname]
    pidx = cdf[fk_col].map(id_to_idx).to_numpy()
    valid = ~pd.isna(pidx)
    cdf_v = cdf.loc[valid]
    pidx = pidx[valid].astype(np.int64)

    cmask = np.ones(len(cdf_v), dtype=bool)
    num_col = None
    for tbl, col, val in parsed:
        if tbl != cname:
            continue
        if val is None:
            num_col = col
        elif col in cdf_v.columns:
            cmask &= cdf_v[col].astype(str).to_numpy() == str(val)

    cnt = np.bincount(pidx[cmask], minlength=n_total)

    if hard.rule_type == "cond_count":
        # Parse threshold from "... C >= 3."
        thr = float(hard.prolog.split(">=")[-1].rstrip(" ."))
        return (cnt >= thr)[indices]

    if hard.rule_type == "cond_avg" and num_col is not None and num_col in cdf_v.columns:
        nvals = pd.to_numeric(cdf_v[num_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        sums = np.bincount(pidx[cmask], weights=nvals[cmask], minlength=n_total)
        avg = np.where(cnt > 0, sums / np.maximum(cnt, 1.0), np.nan)
        if "Avg >=" in hard.prolog:
            thr = float(hard.prolog.split("Avg >=")[-1].rstrip(" ."))
            m = np.isfinite(avg) & (avg >= thr)
        else:
            thr = float(hard.prolog.split("Avg <=")[-1].rstrip(" ."))
            m = np.isfinite(avg) & (avg <= thr)
        return m[indices]

    return np.zeros(len(indices), dtype=bool)


def train_relsq_gnn_boosted_list(
    dataset: RelationalDataset,
    serialized: SerializedDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    k_max: int = 5,
    d_model: int = 48,
    n_layers: int = 2,
    pooling_agg: str = "hybrid",
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 3e-3,
    min_uncovered: int = 20,
    min_rule_support: int = 8,
    use_mdl_stopping: bool = True,
    seed: int = 42,
    device_str: str = "cpu",
) -> Dict[str, Any]:
    """Boosting-style iterative covering for multi-rule Prolog list extraction.

    Trains sequential RelSQ-GNN slots strictly on the uncovered remainder of train_idx
    (analogous to CN2-SD / SSD++ ordered rule lists), halting automatically via
    training-split prequential MDL gain (never touching test_idx).
    """
    t0 = time.perf_counter()
    all_graphs = build_sparse_entity_graphs(serialized, range(len(serialized.y)))
    y_tr = serialized.y[train_idx].astype(np.int64)
    y_te = serialized.y[test_idx].astype(np.int64)

    covered_tr = np.zeros(len(train_idx), dtype=bool)
    covered_te = np.zeros(len(test_idx), dtype=bool)

    accepted_clauses: List[RelationalClause] = []
    accepted_tr_masks: List[np.ndarray] = []
    accepted_rules: List[Dict[str, Any]] = []

    for r_idx in range(k_max):
        uncov_pos = np.where(~covered_tr)[0]
        if len(uncov_pos) < min_uncovered:
            break
        y_unc = y_tr[uncov_pos]
        if len(np.unique(y_unc)) < 2 or int(y_unc.sum()) < 5:
            break

        # Fit next slot strictly on uncovered training entities
        tr_sub = train_idx[uncov_pos]
        res = train_relsq_gnn_single_slot(
            dataset=dataset,
            serialized=serialized,
            train_idx=tr_sub,
            val_idx=val_idx,
            test_idx=test_idx,
            d_model=d_model,
            n_layers=n_layers,
            pooling_agg=pooling_agg,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            head_name=f"subgroup_{r_idx + 1}",
            seed=seed + 17 * r_idx,
            device_str=device_str,
            precomputed_graphs=all_graphs,
        )

        # Evaluate candidate rule over full train_idx to check uncovered gain + MDL
        m_tr_full = _evaluate_hard_rule_on_indices(
            dataset, serialized, res["hard_rule"], None if res["base_clause"] is None else type("_R", (), {"clause": res["base_clause"]})(), train_idx
        )
        newly_cov = m_tr_full & (~covered_tr)
        if int(newly_cov.sum()) < min_rule_support:
            break

        # Build dummy RelationalClause if conditional aggregate so MDL code-length accounts for rule_len
        clause_for_mdl = res["base_clause"]
        if clause_for_mdl is None:
            clause_for_mdl = RelationalClause(
                variables=["e1"],
                var_tables={"e1": dataset.schema.target_table},
                atom_literals=[
                    ("e1", dataset.schema.target_table, f"lit{j}", "v", f"w{j}")
                    for j in range(max(1, res["rule_len"]))
                ],
            )

        if use_mdl_stopping:
            acc, gain_bits, _ = evaluate_mdl_addition(
                existing_clauses=accepted_clauses,
                existing_masks=accepted_tr_masks,
                candidate_clause=clause_for_mdl,
                candidate_mask=m_tr_full,
                y=y_tr,
                vocab_size=len(serialized.vocab),
                min_gain_bits=1.0,
            )
            if not acc:
                break
        else:
            gain_bits = 0.0

        # Accept rule into ordered Prolog list
        accepted_clauses.append(clause_for_mdl)
        accepted_tr_masks.append(m_tr_full)
        covered_tr |= m_tr_full
        covered_te |= res["test_mask"]
        accepted_rules.append(
            {
                "round": r_idx + 1,
                "prolog": res["prolog"],
                "rule_type": res["rule_type"],
                "rule_len": res["rule_len"],
                "single_test_wracc": res["hard_test_wracc"],
                "single_test_coverage": res["hard_test_coverage"],
                "train_mdl_gain_bits": round(float(gain_bits), 2),
                "soft_test_wracc": res["soft_test_wracc"],
            }
        )

    elapsed = time.perf_counter() - t0
    top1_wracc = accepted_rules[0]["single_test_wracc"] if accepted_rules else 0.0
    union_wracc = float(wracc(y_te.astype(np.float64), covered_te.astype(np.float64))) if accepted_rules else 0.0
    return {
        "time_sec": round(elapsed, 3),
        "k_found": len(accepted_rules),
        "top1_test_wracc": float(top1_wracc),
        "list_union_test_wracc": float(union_wracc),
        "list_union_test_coverage": float(covered_te.mean()),
        "rules": accepted_rules,
        "prolog_list": [r["prolog"] for r in accepted_rules],
    }
