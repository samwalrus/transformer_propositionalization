"""Gated Row-Entity RelSQ-GNN: O(MC) attribute encoding + O(M) row-level RGCNConv.

Solves both the O(M C^2) intra-row/cross-row clique memory explosion and the 1/sqrt(C)
wide-row distractor dilution observed in token-level graphs:
  1. Each database tuple/row e in E(x) is ONE node in the sparse PyG graph (M nodes,
     2 * M_fk directed FK edges — completely independent of table width C!).
  2. Inside each row e, atomic attribute tokens w in W(e) are aggregated via a learned
     per-token scalar relevance gate g_w = sigmoid(gamma_w) combined with coordinate-wise
     max and gated-sum pooling (eliminating wide-row distractor dilution in O(MC) time).
  3. L residual RGCNConv layers operate strictly over the O(M) row FK graph, followed by
     pure global_max_pool (or Hybrid gated log-count + mean/max) readout.
  4. Hierarchical two-stage Leave-One-Out (LOO) occlusion — row-level screening followed
     by exact single-token occlusion inside top witness rows — extracts connected
     variable-bound Prolog clauses directly from the sparse row graph (zero N x m x m
     dense matrices required).
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import RGCNConv, global_max_pool, global_mean_pool
from torch_geometric.utils import scatter

from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import (
    EDGE_FK_CHILD_TO_PARENT,
    EDGE_FK_PARENT_TO_CHILD,
    _build_indexes,
    _extract_neighborhood,
    format_atomic_witem,
)
from sqrt_sd.metrics.subgroup import wracc as compute_wracc
from sqrt_sd.models.rule_extraction import RelationalClause, _parse_witem


@dataclass
class RowEntityGraph:
    """Compact O(MC) row-level relational neighborhood for a single target entity."""

    num_rows: int
    row_table_ids: np.ndarray       # (M,) int16
    row_hop_dists: np.ndarray       # (M,) int16
    tok_ids: np.ndarray             # (T,) int32 — all atomic tokens across M rows
    tok_row_idx: np.ndarray         # (T,) int32 — which local row [0..M-1] owns each token
    fk_src: np.ndarray              # (E_fk,) int32
    fk_dst: np.ndarray              # (E_fk,) int32
    fk_type: np.ndarray             # (E_fk,) int8 — 0: P2C, 1: C2P


@dataclass
class RowSerializedDataset:
    """Memory-light sparse row-entity serialization (ZERO dense N x m x m tensors!)."""

    dataset_name: str
    vocab: List[str]                # index 0 = <PAD>
    table_vocab: List[str]
    target_ids: np.ndarray
    y: np.ndarray
    graphs: List[RowEntityGraph]
    pyg_graphs: Optional[List[Data]] = None


def serialize_row_entity_dataset(
    dataset: RelationalDataset,
    max_hops: int = 4,
    include_target_features: bool = True,
) -> RowSerializedDataset:
    """Serialize a RelationalDataset directly into compact O(MC) row-entity graphs."""
    dataset.validate()
    schema = dataset.schema
    row_by_pk, adj = _build_indexes(dataset)

    target_df = dataset.tables[schema.target_table]
    target_pk_col = schema.tables[schema.target_table].primary_key
    target_pks = target_df[target_pk_col].tolist()

    vocab: List[str] = ["<PAD>"]
    vocab_to_id: Dict[str, int] = {"<PAD>": 0}
    table_vocab: List[str] = sorted(schema.tables.keys())
    table_to_id: Dict[str, int] = {t: i for i, t in enumerate(table_vocab)}

    graphs: List[RowEntityGraph] = []
    for t_pk in target_pks:
        entities, entity_edges = _extract_neighborhood(
            schema.target_table, t_pk, adj, max_hops=max_hops
        )
        m_rows = len(entities)
        row_tbl = np.zeros(m_rows, dtype=np.int16)
        row_hop = np.zeros(m_rows, dtype=np.int16)
        tok_ids: List[int] = []
        tok_row_idx: List[int] = []

        for local_eid, (tbl_name, pk_val, hdist) in enumerate(entities):
            row_tbl[local_eid] = table_to_id[tbl_name]
            row_hop[local_eid] = hdist
            if tbl_name == schema.target_table and not include_target_features:
                continue
            spec = schema.tables[tbl_name]
            row = row_by_pk[tbl_name][pk_val]
            for col in spec.feature_columns:
                val = row[col]
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                w = format_atomic_witem(tbl_name, col, val)
                wid = vocab_to_id.get(w)
                if wid is None:
                    wid = len(vocab)
                    vocab.append(w)
                    vocab_to_id[w] = wid
                tok_ids.append(wid)
                tok_row_idx.append(local_eid)

        fk_s: List[int] = []
        fk_d: List[int] = []
        fk_t: List[int] = []
        for (u, v), etype in entity_edges.items():
            if etype == EDGE_FK_PARENT_TO_CHILD:
                fk_s.append(u)
                fk_d.append(v)
                fk_t.append(0)
            elif etype == EDGE_FK_CHILD_TO_PARENT:
                fk_s.append(u)
                fk_d.append(v)
                fk_t.append(1)

        graphs.append(
            RowEntityGraph(
                num_rows=max(1, m_rows),
                row_table_ids=row_tbl if m_rows > 0 else np.zeros(1, dtype=np.int16),
                row_hop_dists=row_hop if m_rows > 0 else np.zeros(1, dtype=np.int16),
                tok_ids=np.asarray(tok_ids, dtype=np.int32),
                tok_row_idx=np.asarray(tok_row_idx, dtype=np.int32),
                fk_src=np.asarray(fk_s, dtype=np.int32),
                fk_dst=np.asarray(fk_d, dtype=np.int32),
                fk_type=np.asarray(fk_t, dtype=np.int8),
            )
        )

    y = target_df[schema.target_column].to_numpy()
    return RowSerializedDataset(
        dataset_name=schema.name,
        vocab=vocab,
        table_vocab=table_vocab,
        target_ids=np.asarray(target_pks),
        y=y,
        graphs=graphs,
    )


def _collate_row_batch(
    graphs: Sequence[RowEntityGraph],
    indices: Sequence[int],
    drop_row: Optional[Dict[int, int]] = None,
    drop_tok_pos: Optional[Dict[int, int]] = None,
) -> Dict[str, torch.Tensor]:
    """Collate a mini-batch of RowEntityGraphs into flat CSR tensors for fast PyG forward."""
    row_tbls: List[np.ndarray] = []
    batch_ids: List[np.ndarray] = []
    all_tok_ids: List[np.ndarray] = []
    all_tok_rows: List[np.ndarray] = []
    all_src: List[np.ndarray] = []
    all_dst: List[np.ndarray] = []
    all_etype: List[np.ndarray] = []

    row_offset = 0
    for b_i, idx in enumerate(indices):
        g = graphs[int(idx)]
        m = g.num_rows
        row_tbls.append(g.row_table_ids)
        batch_ids.append(np.full(m, b_i, dtype=np.int64))

        tids = g.tok_ids
        trows = g.tok_row_idx
        if len(tids) > 0:
            if drop_row is not None and b_i in drop_row:
                dr = drop_row[b_i]
                keep = trows != dr
                tids = tids[keep]
                trows = trows[keep]
            elif drop_tok_pos is not None and b_i in drop_tok_pos:
                dp = drop_tok_pos[b_i]
                if 0 <= dp < len(tids):
                    mask = np.ones(len(tids), dtype=bool)
                    mask[dp] = False
                    tids = tids[mask]
                    trows = trows[mask]
            if len(tids) > 0:
                all_tok_ids.append(tids.astype(np.int64))
                all_tok_rows.append(trows.astype(np.int64) + row_offset)

        if len(g.fk_src) > 0:
            s = g.fk_src
            d = g.fk_dst
            et = g.fk_type
            if drop_row is not None and b_i in drop_row:
                dr = drop_row[b_i]
                keep = (s != dr) & (d != dr)
                s, d, et = s[keep], d[keep], et[keep]
            if len(s) > 0:
                all_src.append(s.astype(np.int64) + row_offset)
                all_dst.append(d.astype(np.int64) + row_offset)
                all_etype.append(et.astype(np.int64))

        row_offset += m

    if all_tok_ids:
        tok_ids_t = torch.from_numpy(np.concatenate(all_tok_ids))
        tok_rows_t = torch.from_numpy(np.concatenate(all_tok_rows))
    else:
        tok_ids_t = torch.zeros(0, dtype=torch.long)
        tok_rows_t = torch.zeros(0, dtype=torch.long)

    if all_src:
        edge_index = torch.stack(
            [torch.from_numpy(np.concatenate(all_src)), torch.from_numpy(np.concatenate(all_dst))],
            dim=0,
        )
        edge_type = torch.from_numpy(np.concatenate(all_etype))
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_type = torch.zeros(0, dtype=torch.long)

    return {
        "num_rows": row_offset,
        "num_graphs": len(indices),
        "row_table_ids": torch.from_numpy(np.concatenate(row_tbls).astype(np.int64)),
        "batch": torch.from_numpy(np.concatenate(batch_ids)),
        "tok_ids": tok_ids_t,
        "tok_rows": tok_rows_t,
        "edge_index": edge_index,
        "edge_type": edge_type,
    }


class RowEntityRelSQGNN(nn.Module):
    """Gated Row-Entity RelSQ-GNN: O(MC) gated max+sum row encoder + O(M) RGCNConv."""

    def __init__(
        self,
        vocab_size: int,
        num_tables: int,
        d_model: int = 64,
        n_layers: int = 3,
        dropout: float = 0.05,
        pooling_agg: str = "existential",
        aggr: str = "add",
        readout: str = "max",
        use_token_gates: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.pooling_agg = pooling_agg
        self.aggr = aggr
        self.readout = readout
        self.use_token_gates = use_token_gates

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.tok_max_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.tbl_emb = nn.Embedding(max(1, num_tables), d_model)
        # Per-token relevance gate logit (initial sigmoid(0.0) = 0.5; L1 prunes distractors -> 0)
        self.tok_gate_logits = nn.Parameter(torch.zeros(vocab_size))

        self.row_in_proj = nn.Linear(2 * d_model, d_model)

        self.convs = nn.ModuleList(
            [RGCNConv(d_model, d_model, num_relations=2, aggr=aggr) for _ in range(n_layers)]
        )
        self.drop = nn.Dropout(dropout)

        if readout == "max":
            in_dim = d_model
        elif readout == "mean":
            in_dim = d_model
        else:
            in_dim = 2 * d_model

        if pooling_agg == "hybrid":
            self.count_gate = nn.Linear(d_model, 1)
            in_dim += 1
        else:
            self.count_gate = None

        self.head = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

    def token_gates(self) -> torch.Tensor:
        if not self.use_token_gates:
            return torch.ones(self.vocab_size, device=self.tok_gate_logits.device)
        return torch.sigmoid(self.tok_gate_logits)

    def forward(self, batch_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        num_rows = int(batch_dict["num_rows"])
        num_graphs = int(batch_dict["num_graphs"])
        row_tbl = batch_dict["row_table_ids"]
        batch = batch_dict["batch"]
        tok_ids = batch_dict["tok_ids"]
        tok_rows = batch_dict["tok_rows"]
        edge_index = batch_dict["edge_index"]
        edge_type = batch_dict["edge_type"]

        gates = self.token_gates()
        if tok_ids.numel() > 0:
            g_tok = gates[tok_ids].unsqueeze(-1)
            e_sum = g_tok * self.tok_emb(tok_ids)
            e_max = g_tok * F.relu(self.tok_max_emb(tok_ids))
            u_sum = scatter(e_sum, tok_rows, dim=0, dim_size=num_rows, reduce="sum")
            u_max = scatter(e_max, tok_rows, dim=0, dim_size=num_rows, reduce="max")
        else:
            u_sum = torch.zeros((num_rows, self.d_model), device=row_tbl.device)
            u_max = torch.zeros((num_rows, self.d_model), device=row_tbl.device)

        h = F.relu(self.row_in_proj(torch.cat([u_sum, u_max], dim=-1)) + self.tbl_emb(row_tbl))

        for conv in self.convs:
            if edge_index.numel() > 0:
                h_msg = conv(h, edge_index, edge_type)
            else:
                h_msg = torch.zeros_like(h)
            h = h + self.drop(F.relu(h_msg))

        z_max = global_max_pool(h, batch, size=num_graphs)
        if self.readout == "max":
            feat = z_max
        elif self.readout == "mean":
            feat = global_mean_pool(h, batch, size=num_graphs)
        else:
            z_mean = global_mean_pool(h, batch, size=num_graphs)
            feat = torch.cat([z_max, z_mean], dim=-1)

        if self.count_gate is not None:
            cnt = scatter(
                torch.sigmoid(self.count_gate(h)),
                batch,
                dim=0,
                dim_size=num_graphs,
                reduce="sum",
            )
            feat = torch.cat([feat, torch.log1p(cnt)], dim=-1)

        return self.head(feat).squeeze(-1)


# ============================================================================
# Fast Exact Clause Evaluation Directly on Sparse RowEntityGraphs (No Dense Matrix!)
# ============================================================================

def evaluate_clause_on_row_graphs(
    clause: RelationalClause,
    row_ser: RowSerializedDataset,
    indices: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Evaluate a variable-bound existential RelationalClause directly on RowEntityGraphs."""
    vocab_to_id = {w: i for i, w in enumerate(row_ser.vocab)}
    vars_list = list(clause.variables)
    k = len(vars_list)
    if k == 0 or not clause.atom_literals:
        n = len(indices) if indices is not None else len(row_ser.graphs)
        return np.zeros(n, dtype=bool)

    var_to_pos = {v: i for i, v in enumerate(vars_list)}
    req_toks: List[List[int]] = [[] for _ in range(k)]
    for v, _tbl, _col, _val, witem in clause.atom_literals:
        wid = vocab_to_id.get(witem)
        if wid is None:
            n = len(indices) if indices is not None else len(row_ser.graphs)
            return np.zeros(n, dtype=bool)
        req_toks[var_to_pos[v]].append(wid)

    # Directed constraints between variable positions: (u_pos, v_pos, fk_type_0_or_1)
    constraints: List[Tuple[int, int, int]] = []
    for u, v, etype in clause.fk_links:
        if u in var_to_pos and v in var_to_pos:
            fk_t = 0 if etype == EDGE_FK_PARENT_TO_CHILD else 1
            constraints.append((var_to_pos[u], var_to_pos[v], fk_t))

    idxs = list(range(len(row_ser.graphs))) if indices is None else [int(i) for i in indices]
    out = np.zeros(len(idxs), dtype=bool)

    for out_i, g_idx in enumerate(idxs):
        g = row_ser.graphs[g_idx]
        # Build per-row token sets
        row_toks: List[set] = [set() for _ in range(g.num_rows)]
        for tid, rid in zip(g.tok_ids.tolist(), g.tok_row_idx.tolist()):
            row_toks[rid].add(tid)

        # Candidate rows for each variable
        cands: List[List[int]] = []
        possible = True
        for vi in range(k):
            req = req_toks[vi]
            matched = [r for r in range(g.num_rows) if all(t in row_toks[r] for t in req)]
            if not matched:
                possible = False
                break
            cands.append(matched)
        if not possible:
            continue

        # Fast adjacency set for FK links
        edge_set = set(zip(g.fk_src.tolist(), g.fk_dst.tolist(), g.fk_type.tolist()))

        # Backtracking variable assignment (with distinct-row constraint for distinct vars)
        assign = [-1] * k
        # Order variables by smallest candidate list for speed
        order = sorted(range(k), key=lambda vi: len(cands[vi]))
        # Pre-index constraints by which step they become active
        pos_in_order = {vi: step for step, vi in enumerate(order)}
        step_checks: List[List[Tuple[int, int, int]]] = [[] for _ in range(k)]
        for u, v, ft in constraints:
            act = max(pos_in_order[u], pos_in_order[v])
            step_checks[act].append((u, v, ft))

        def _bt(step: int) -> bool:
            if step == k:
                return True
            vi = order[step]
            checks = step_checks[step]
            for r in cands[vi]:
                assign[vi] = r
                ok = True
                for u, v, ft in checks:
                    if (assign[u], assign[v], ft) not in edge_set:
                        ok = False
                        break
                if ok and _bt(step + 1):
                    return True
            assign[vi] = -1
            return False

        out[out_i] = _bt(0)
    return out


# ============================================================================
# Hierarchical Row -> Token LOO Occlusion & Connected Prolog Witness Extraction
# ============================================================================

@torch.no_grad()
def _hierarchical_loo_occlusion(
    model: RowEntityRelSQGNN,
    row_ser: RowSerializedDataset,
    active_pos_idx: np.ndarray,
    max_entities: int = 40,
    top_rows_per_entity: int = 6,
) -> Tuple[List[Dict[int, float]], np.ndarray]:
    """Two-stage exact LOO occlusion: screen rows O(M), then occlude tokens in witness rows O(k C)."""
    model.eval()
    chosen = active_pos_idx[:max_entities]
    vocab_scores = np.zeros(len(row_ser.vocab), dtype=np.float64)
    per_entity_tok_drops: List[Dict[int, float]] = []

    if len(chosen) == 0:
        return per_entity_tok_drops, vocab_scores

    # Base logits for all chosen positive entities
    base_batch = _collate_row_batch(row_ser.graphs, chosen)
    base_logits = model(base_batch).detach().cpu().numpy()

    for loc_i, ent_idx in enumerate(chosen):
        g = row_ser.graphs[int(ent_idx)]
        base_l = float(base_logits[loc_i])

        # Stage 1: Row-level LOO occlusion (O(M) forward batch)
        if g.num_rows > 1:
            row_idxs = [int(ent_idx)] * g.num_rows
            drop_map = {r: r for r in range(g.num_rows)}
            b_row = _collate_row_batch(row_ser.graphs, row_idxs, drop_row=drop_map)
            r_logits = model(b_row).detach().cpu().numpy()
            row_drops = np.maximum(0.0, base_l - r_logits)
        else:
            row_drops = np.ones(1, dtype=np.float64)

        # Pick top witness rows (plus any row with >0 drop)
        pos_rows = np.where(row_drops > 1e-4)[0]
        if len(pos_rows) == 0:
            cand_rows = np.argsort(-row_drops)[:top_rows_per_entity]
        else:
            cand_rows = pos_rows[np.argsort(-row_drops[pos_rows])[:top_rows_per_entity]]
        cand_row_set = set(int(r) for r in cand_rows)

        # Stage 2: Exact single-token LOO occlusion inside witness rows ONLY!
        tok_positions = [p for p, r in enumerate(g.tok_row_idx.tolist()) if r in cand_row_set]
        tok_drop_dict: Dict[int, float] = {}
        if tok_positions:
            # Batch in chunks of 128 to keep peak RAM tiny
            for start in range(0, len(tok_positions), 128):
                chunk = tok_positions[start : start + 128]
                b_tok = _collate_row_batch(
                    row_ser.graphs,
                    [int(ent_idx)] * len(chunk),
                    drop_tok_pos={ci: p for ci, p in enumerate(chunk)},
                )
                t_logits = model(b_tok).detach().cpu().numpy()
                drops = np.maximum(0.0, base_l - t_logits)
                for p, d_val in zip(chunk, drops.tolist()):
                    if d_val > 0.0:
                        tok_drop_dict[p] = float(d_val)
                        vocab_scores[int(g.tok_ids[p])] += float(d_val)

        per_entity_tok_drops.append(tok_drop_dict)

    return per_entity_tok_drops, vocab_scores


def _extract_clause_from_row_witnesses(
    row_ser: RowSerializedDataset,
    active_pos_idx: np.ndarray,
    per_entity_tok_drops: List[Dict[int, float]],
    train_idx: np.ndarray,
    val_idx: Optional[np.ndarray],
    max_conjuncts: int = 6,
    max_hops: int = 4,
) -> Optional[RelationalClause]:
    """Build connected table-aligned Prolog candidate clauses from row-graph witness trees."""
    y = row_ser.y.astype(np.int64)
    y_tr = y[train_idx]
    y_va = y[val_idx] if val_idx is not None and len(val_idx) > 0 else y_tr

    # Collect connected witness subgraphs from each active positive entity
    candidate_sigs: Dict[Tuple, RelationalClause] = {}

    for loc_i, ent_idx in enumerate(active_pos_idx[: len(per_entity_tok_drops)]):
        drops = per_entity_tok_drops[loc_i]
        if not drops:
            continue
        g = row_ser.graphs[int(ent_idx)]

        # Best token drop per row + sorted token positions by drop
        ranked_pos = sorted(drops.keys(), key=lambda p: -drops[p])
        if not ranked_pos:
            continue

        # Build undirected FK adjacency between local rows
        fk_adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for s, d, ft in zip(g.fk_src.tolist(), g.fk_dst.tolist(), g.fk_type.tolist()):
            etype = EDGE_FK_PARENT_TO_CHILD if ft == 0 else EDGE_FK_CHILD_TO_PARENT
            fk_adj[s].append((d, etype))

        # Per-row best attribution token(s)
        row_best_toks: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        for p in ranked_pos:
            r = int(g.tok_row_idx[p])
            row_best_toks[r].append((int(g.tok_ids[p]), drops[p]))

        # Grow Prim spanning tree over rows starting from highest-drop row
        seed_row = int(g.tok_row_idx[ranked_pos[0]])
        visited_rows = [seed_row]
        visited_set = {seed_row}
        tree_links: List[Tuple[int, int, int]] = []

        while len(visited_rows) <= max_hops + 1:
            best_edge = None
            best_score = 0.0
            for u in visited_rows:
                for v, etype in fk_adj.get(u, ()):
                    if v in visited_set:
                        continue
                    sc = row_best_toks[v][0][1] if v in row_best_toks else 0.0
                    if sc > best_score:
                        best_score = sc
                        best_edge = (u, v, etype)
            if best_edge is None:
                break
            u, v, etype = best_edge
            visited_rows.append(v)
            visited_set.add(v)
            tree_links.append((u, v, etype))

        # Collect top witness tokens along the visited witness tree (sorted by drop)
        tree_toks: List[Tuple[int, int, float]] = []  # (row_id, tok_id, drop)
        for r in visited_rows:
            for tid, d_val in row_best_toks.get(r, ())[:2]:
                tree_toks.append((r, tid, d_val))
        tree_toks.sort(key=lambda x: -x[2])

        # Generate prefix clauses of size 1..min(max_conjuncts, len(tree_toks))
        for k_lit in range(1, min(max_conjuncts, len(tree_toks)) + 1):
            sel = tree_toks[:k_lit]
            used_rows = sorted(set(r for r, _, _ in sel), key=lambda r: visited_rows.index(r))
            # Check connectivity via tree_links (include intermediate bridge rows if needed)
            used_set = set(used_rows)
            # Expand to include all rows on paths between used_rows in the spanning tree
            parent_of: Dict[int, Tuple[int, int]] = {}
            for u, v, et in tree_links:
                parent_of[v] = (u, et)
            full_rows_set = set(used_set)
            for r in list(used_set):
                cur = r
                while cur in parent_of and cur != seed_row:
                    p_r, _ = parent_of[cur]
                    full_rows_set.add(p_r)
                    cur = p_r
            full_rows = [r for r in visited_rows if r in full_rows_set]

            # Assign canonical table variable names (e.g., r1, w1, p1, g1)
            tbl_counts: Dict[str, int] = defaultdict(int)
            row_to_var: Dict[int, str] = {}
            var_tables: Dict[str, str] = {}
            for r in full_rows:
                tname = row_ser.table_vocab[int(g.row_table_ids[r])]
                tbl_counts[tname] += 1
                vname = f"{tname[0]}{tbl_counts[tname]}"
                row_to_var[r] = vname
                var_tables[vname] = tname

            atom_lits: List[Tuple[str, str, str, str, str]] = []
            for r, tid, _ in sel:
                w = row_ser.vocab[tid]
                parsed = _parse_witem(w)
                if parsed is None:
                    continue
                tname, col, val = parsed
                atom_lits.append((row_to_var[r], tname, col, val, w))
            if not atom_lits:
                continue

            fk_lits: List[Tuple[str, str, int]] = []
            for u, v, et in tree_links:
                if u in full_rows_set and v in full_rows_set:
                    fk_lits.append((row_to_var[u], row_to_var[v], et))

            # Canonical signature to deduplicate identical candidate clauses
            sig = (
                tuple(sorted((row_ser.table_vocab[int(g.row_table_ids[r])], row_ser.vocab[tid]) for r, tid, _ in sel)),
                tuple(sorted((var_tables[u], var_tables[v], et) for u, v, et in fk_lits)),
            )
            if sig not in candidate_sigs:
                candidate_sigs[sig] = RelationalClause(
                    variables=[row_to_var[r] for r in full_rows],
                    var_tables=var_tables,
                    atom_literals=atom_lits,
                    fk_links=fk_lits,
                )

    if not candidate_sigs:
        return None

    # Score every candidate strictly on train_idx + val_idx (with backward pruning on val_idx)
    best_clause: Optional[RelationalClause] = None
    best_score = -1e9
    for cl in candidate_sigs.values():
        m_tr = evaluate_clause_on_row_graphs(cl, row_ser, train_idx)
        w_tr = compute_wracc(m_tr, y_tr)
        if val_idx is not None and len(val_idx) > 0:
            m_va = evaluate_clause_on_row_graphs(cl, row_ser, val_idx)
            w_va = compute_wracc(m_va, y_va)
        else:
            w_va = w_tr
        # Prioritize validation WRAcc (with tiny tie-break on train WRAcc & simplicity)
        score = w_va + 0.05 * w_tr - 1e-4 * len(cl.atom_literals)
        if score > best_score:
            best_score = score
            best_clause = cl

    return best_clause


def train_row_entity_relsq_gnn(
    dataset: RelationalDataset,
    row_ser: RowSerializedDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    d_model: int = 64,
    n_layers: int = 3,
    pooling_agg: str = "existential",
    aggr: str = "add",
    readout: str = "max",
    use_token_gates: bool = True,
    gate_l1_weight: float = 0.02,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 3e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train Gated Row-Entity RelSQ-GNN and extract a validation-pruned hard Prolog rule."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    y_all = row_ser.y.astype(np.int64)
    y_tr = y_all[train_idx]
    y_va = y_all[val_idx]
    y_te = y_all[test_idx]
    p_bar = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))

    model = RowEntityRelSQGNN(
        vocab_size=len(row_ser.vocab),
        num_tables=len(row_ser.table_vocab),
        d_model=d_model,
        n_layers=n_layers,
        pooling_agg=pooling_agg,
        aggr=aggr,
        readout=readout,
        use_token_gates=use_token_gates,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    va_batch = _collate_row_batch(row_ser.graphs, val_idx)
    te_batch = _collate_row_batch(row_ser.graphs, test_idx)
    tr_batch_eval = _collate_row_batch(row_ser.graphs, train_idx)

    best_va_wracc = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(train_idx)
        for start in range(0, len(perm), batch_size):
            b_idx = perm[start : start + batch_size]
            b_dict = _collate_row_batch(row_ser.graphs, b_idx)
            logits = model(b_dict)
            yb = torch.from_numpy(y_all[b_idx].astype(np.float32))
            weights = torch.where(yb > 0.5, 1.0 - p_bar, p_bar)
            bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
            loss = (weights * bce).mean()
            if use_token_gates and gate_l1_weight > 0.0:
                loss = loss + gate_l1_weight * model.token_gates()[1:].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                va_logits = model(va_batch).cpu().numpy()
                va_w = compute_wracc(va_logits > 0.0, y_va)
            if va_w >= best_va_wracc:
                best_va_wracc = va_w
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tr_probs = torch.sigmoid(model(tr_batch_eval)).cpu().numpy()
        te_probs = torch.sigmoid(model(te_batch)).cpu().numpy()

    soft_te_mask = te_probs >= 0.5
    soft_te_wracc = compute_wracc(soft_te_mask, y_te)

    # Hierarchical Row -> Token LOO Occlusion on active training positives
    pos_tr_local = np.where((y_tr == 1) & (tr_probs >= 0.5))[0]
    if len(pos_tr_local) == 0:
        pos_tr_local = np.where(y_tr == 1)[0]
    pos_tr_local = pos_tr_local[np.argsort(-tr_probs[pos_tr_local])]
    active_pos_global = train_idx[pos_tr_local]

    per_ent_drops, vocab_scores = _hierarchical_loo_occlusion(
        model, row_ser, active_pos_global, max_entities=40, top_rows_per_entity=max(5, n_layers + 2)
    )
    clause = _extract_clause_from_row_witnesses(
        row_ser, active_pos_global, per_ent_drops, train_idx, val_idx,
        max_conjuncts=6, max_hops=max(4, n_layers),
    )

    if clause is not None:
        m_tr = evaluate_clause_on_row_graphs(clause, row_ser, train_idx)
        m_va = evaluate_clause_on_row_graphs(clause, row_ser, val_idx)
        m_te = evaluate_clause_on_row_graphs(clause, row_ser, test_idx)
        w_tr = compute_wracc(m_tr, y_tr)
        w_va = compute_wracc(m_va, y_va)
        w_te = compute_wracc(m_te, y_te)
        if w_va <= 0.0:
            hard_wracc = 0.0
            hard_cov = 0.0
            fidelity = float((~soft_te_mask).mean())
            prolog = "subgroup_1(X) :- false."
            rule_type = "empty"
        else:
            hard_wracc = w_te
            hard_cov = float(m_te.mean())
            fidelity = float((m_te == soft_te_mask).mean())
            prolog = clause.format_prolog(head_name="subgroup_1")
            rule_type = "existential"
    else:
        hard_wracc = 0.0
        hard_cov = 0.0
        fidelity = float((~soft_te_mask).mean())
        prolog = "subgroup_1(X) :- false."
        rule_type = "empty"

    return {
        "hard_test_wracc": float(hard_wracc),
        "soft_test_wracc": float(soft_te_wracc),
        "hard_test_coverage": float(hard_cov),
        "soft_hard_fidelity": float(fidelity),
        "rule_type": rule_type,
        "prolog": prolog,
        "vocab_size": len(row_ser.vocab),
        "time_sec": round(time.perf_counter() - t0, 2),
    }
