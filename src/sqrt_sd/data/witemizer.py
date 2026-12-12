"""Relational witemizer: entity-indexed atomic witems + R_ij edge bias and classic Wordification."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from sqrt_sd.data.schema import RelationalDataset

# Pairwise relational edge types for SQRT attention bias matrix R_ij
EDGE_OTHER = 0
EDGE_SELF = 1
EDGE_SAME_ENTITY = 2
EDGE_FK_PARENT_TO_CHILD = 3
EDGE_FK_CHILD_TO_PARENT = 4
EDGE_SAME_TABLE = 5

EDGE_TYPE_NAMES = {
    EDGE_OTHER: "other",
    EDGE_SELF: "self",
    EDGE_SAME_ENTITY: "same_entity",
    EDGE_FK_PARENT_TO_CHILD: "fk_parent_to_child",
    EDGE_FK_CHILD_TO_PARENT: "fk_child_to_parent",
    EDGE_SAME_TABLE: "same_table",
}


def format_atomic_witem(table_name: str, column: str, value: object) -> str:
    """Format a single relational attribute-value fact as a human-readable atomic witem."""
    return f"{table_name}__{column}__{value}"


@dataclass
class EntityWitemGraph:
    """Entity-indexed atomic witem representation for a single target entity x."""

    target_id: object
    token_ids: np.ndarray        # (m,) int32 atomic witem IDs
    entity_ids: np.ndarray       # (m,) int32 local entity index e_i in E(x)
    table_ids: np.ndarray        # (m,) int16 originating table ID
    hop_dists: np.ndarray        # (m,) int16 BFS hop distance from target entity
    token_costs: np.ndarray      # (m,) float32 scientific actionability cost c_i
    edge_matrix: np.ndarray      # (m, m) int8 pairwise relation R_ij


@dataclass
class SerializedDataset:
    """Full serialized relational dataset ready for SQRT (padded tensors) and BoW baselines."""

    dataset_name: str
    vocab: List[str]
    table_vocab: List[str]
    target_ids: np.ndarray
    y: np.ndarray
    subgroup_mask: Optional[np.ndarray]
    nuisance: Optional[np.ndarray]
    nuisance_names: List[str]
    treatment: Optional[np.ndarray]
    # Padded per-entity tensors of shape (N, M_max, ...)
    token_ids: np.ndarray        # (N, M) int32, 0 = PAD
    attention_mask: np.ndarray   # (N, M) bool, True = valid token
    entity_ids: np.ndarray       # (N, M) int32, -1 = PAD
    table_ids: np.ndarray        # (N, M) int16, -1 = PAD
    hop_dists: np.ndarray        # (N, M) int16, -1 = PAD
    token_costs: np.ndarray      # (N, M) float32
    edge_matrix: np.ndarray      # (N, M, M) int8
    lengths: np.ndarray          # (N,) int32

    def save(self, output_dir: Path | str) -> Path:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        meta = {
            "dataset_name": self.dataset_name,
            "vocab": self.vocab,
            "table_vocab": self.table_vocab,
            "nuisance_names": self.nuisance_names,
            "edge_type_names": EDGE_TYPE_NAMES,
            "num_examples": int(len(self.lengths)),
            "max_witems": int(self.token_ids.shape[1]),
        }
        with (root / "witem_meta.json").open("w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        arrays: Dict[str, np.ndarray] = {
            "target_ids": self.target_ids,
            "y": self.y,
            "token_ids": self.token_ids,
            "attention_mask": self.attention_mask,
            "entity_ids": self.entity_ids,
            "table_ids": self.table_ids,
            "hop_dists": self.hop_dists,
            "token_costs": self.token_costs,
            "edge_matrix": self.edge_matrix,
            "lengths": self.lengths,
        }
        if self.subgroup_mask is not None:
            arrays["subgroup_mask"] = self.subgroup_mask
        if self.nuisance is not None:
            arrays["nuisance"] = self.nuisance
        if self.treatment is not None:
            arrays["treatment"] = self.treatment
        np.savez_compressed(root / "witem_graphs.npz", **arrays)
        return root

    @classmethod
    def load(cls, cache_dir: Path | str) -> "SerializedDataset":
        root = Path(cache_dir)
        with (root / "witem_meta.json").open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        data = np.load(root / "witem_graphs.npz", allow_pickle=False)
        return cls(
            dataset_name=meta["dataset_name"],
            vocab=meta["vocab"],
            table_vocab=meta["table_vocab"],
            target_ids=data["target_ids"],
            y=data["y"],
            subgroup_mask=data["subgroup_mask"] if "subgroup_mask" in data else None,
            nuisance=data["nuisance"] if "nuisance" in data else None,
            nuisance_names=meta["nuisance_names"],
            treatment=data["treatment"] if "treatment" in data else None,
            token_ids=data["token_ids"],
            attention_mask=data["attention_mask"],
            entity_ids=data["entity_ids"],
            table_ids=data["table_ids"],
            hop_dists=data["hop_dists"],
            token_costs=data["token_costs"],
            edge_matrix=data["edge_matrix"],
            lengths=data["lengths"],
        )

    def to_unigram_count_matrix(self) -> sparse.csr_matrix:
        """Build a pre-join bag-of-witems count matrix (classic Wordification n=1, entity ID stripped)."""
        n_examples = self.token_ids.shape[0]
        vocab_size = len(self.vocab)
        rows: List[int] = []
        cols: List[int] = []
        for idx in range(n_examples):
            m = int(self.lengths[idx])
            toks = self.token_ids[idx, :m]
            rows.extend([idx] * m)
            cols.extend(toks.tolist())
        data = np.ones(len(rows), dtype=np.float32)
        mat = sparse.csr_matrix((data, (rows, cols)), shape=(n_examples, vocab_size))
        # Drop PAD token column (index 0)
        return mat[:, 1:].tocsr()


def _build_indexes(dataset: RelationalDataset):
    """Build fast lookup tables for primary keys and foreign-key adjacency traversal."""
    schema = dataset.schema
    # Map table -> pk_value -> row_dict
    row_by_pk: Dict[str, Dict[object, Dict[str, object]]] = {}
    for table_name, spec in schema.tables.items():
        df = dataset.tables[table_name]
        pk_col = spec.primary_key
        records = df.to_dict(orient="records")
        row_by_pk[table_name] = {rec[pk_col]: rec for rec in records}

    # Build bidirectional adjacency maps from foreign keys:
    # Given (table, pk), list neighbors (next_table, next_pk, edge_type)
    adj: Dict[Tuple[str, object], List[Tuple[str, object, int]]] = defaultdict(list)

    # Index parent -> children lookups for each FK
    for fk in schema.foreign_keys:
        child_spec = schema.tables[fk.child_table]
        child_pk = child_spec.primary_key
        child_df = dataset.tables[fk.child_table]
        parent_map = row_by_pk[fk.parent_table]
        # Fast vectorized extraction of child PK and FK column
        child_pks = child_df[child_pk].tolist()
        child_fk_vals = child_df[fk.child_col].tolist()

        if fk.parent_col == schema.tables[fk.parent_table].primary_key:
            for c_pk, p_val in zip(child_pks, child_fk_vals):
                if p_val in parent_map:
                    adj[(fk.parent_table, p_val)].append(
                        (fk.child_table, c_pk, EDGE_FK_PARENT_TO_CHILD)
                    )
                    adj[(fk.child_table, c_pk)].append(
                        (fk.parent_table, p_val, EDGE_FK_CHILD_TO_PARENT)
                    )
        else:
            # General non-PK parent column lookup
            parent_spec = schema.tables[fk.parent_table]
            parent_df = dataset.tables[fk.parent_table]
            parent_index: Dict[object, List[object]] = defaultdict(list)
            for p_pk, p_col_val in zip(
                parent_df[parent_spec.primary_key].tolist(),
                parent_df[fk.parent_col].tolist(),
            ):
                parent_index[p_col_val].append(p_pk)
            for c_pk, p_val in zip(child_pks, child_fk_vals):
                for p_pk in parent_index.get(p_val, ()):
                    adj[(fk.parent_table, p_pk)].append(
                        (fk.child_table, c_pk, EDGE_FK_PARENT_TO_CHILD)
                    )
                    adj[(fk.child_table, c_pk)].append(
                        (fk.parent_table, p_pk, EDGE_FK_CHILD_TO_PARENT)
                    )
    return row_by_pk, adj


def _extract_neighborhood(
    target_table: str,
    target_pk: object,
    adj: Dict[Tuple[str, object], List[Tuple[str, object, int]]],
    max_hops: int,
) -> Tuple[List[Tuple[str, object, int]], Dict[Tuple[int, int], int]]:
    """BFS over foreign keys from a target entity, returning local entities and entity-level FK edges."""
    start = (target_table, target_pk)
    node_to_eid: Dict[Tuple[str, object], int] = {start: 0}
    entities: List[Tuple[str, object, int]] = [(target_table, target_pk, 0)]
    entity_edges: Dict[Tuple[int, int], int] = {}

    queue = deque([(start, 0)])
    while queue:
        node, dist = queue.popleft()
        src_eid = node_to_eid[node]
        if dist >= max_hops:
            continue
        for nxt_table, nxt_pk, edge_type in adj.get(node, ()):
            # Do not traverse back into OTHER target entities (keep entity neighborhoods disjoint)
            if nxt_table == target_table and nxt_pk != target_pk:
                continue
            nxt_node = (nxt_table, nxt_pk)
            if nxt_node not in node_to_eid:
                dst_eid = len(entities)
                node_to_eid[nxt_node] = dst_eid
                entities.append((nxt_table, nxt_pk, dist + 1))
                queue.append((nxt_node, dist + 1))
            else:
                dst_eid = node_to_eid[nxt_node]
            if src_eid != dst_eid:
                entity_edges[(src_eid, dst_eid)] = edge_type
                rev_type = (
                    EDGE_FK_CHILD_TO_PARENT
                    if edge_type == EDGE_FK_PARENT_TO_CHILD
                    else EDGE_FK_PARENT_TO_CHILD
                )
                entity_edges.setdefault((dst_eid, src_eid), rev_type)
    return entities, entity_edges


def serialize_relational_dataset(
    dataset: RelationalDataset,
    max_hops: int = 3,
    include_target_features: bool = True,
) -> SerializedDataset:
    """Serialize a multi-table RelationalDataset into entity-indexed atomic witems + R_ij matrices."""
    dataset.validate()
    schema = dataset.schema
    row_by_pk, adj = _build_indexes(dataset)

    table_vocab = sorted(schema.tables.keys())
    table_to_id = {name: i for i, name in enumerate(table_vocab)}

    vocab: List[str] = ["<PAD>"]
    token_to_id: Dict[str, int] = {"<PAD>": 0}

    target_df = dataset.tables[schema.target_table]
    target_pk_col = schema.tables[schema.target_table].primary_key
    target_pks = target_df[target_pk_col].tolist()

    graphs: List[EntityWitemGraph] = []

    for t_pk in target_pks:
        entities, entity_edges = _extract_neighborhood(
            schema.target_table, t_pk, adj, max_hops=max_hops
        )
        tok_ids: List[int] = []
        e_ids: List[int] = []
        t_ids: List[int] = []
        hops: List[int] = []
        costs: List[float] = []

        for local_eid, (tbl_name, pk_val, hop) in enumerate(entities):
            if tbl_name == schema.target_table and not include_target_features:
                continue
            spec = schema.tables[tbl_name]
            row = row_by_pk[tbl_name][pk_val]
            tbl_id = table_to_id[tbl_name]
            row_cost = float(row[spec.cost_column]) if spec.cost_column and spec.cost_column in row else None
            for col in spec.feature_columns:
                val = row[col]
                # Skip missing values cleanly
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                witem = format_atomic_witem(tbl_name, col, val)
                tid = token_to_id.get(witem)
                if tid is None:
                    tid = len(vocab)
                    vocab.append(witem)
                    token_to_id[witem] = tid
                tok_ids.append(tid)
                e_ids.append(local_eid)
                t_ids.append(tbl_id)
                hops.append(hop)
                costs.append(
                    row_cost if row_cost is not None else schema.get_witem_cost(tbl_name, col, witem)
                )

        m = len(tok_ids)
        e_arr = np.asarray(e_ids, dtype=np.int32)
        t_arr = np.asarray(t_ids, dtype=np.int16)
        edge_mat = np.full((m, m), EDGE_OTHER, dtype=np.int8)
        if m > 0:
            # Same table (different entities)
            same_tbl = t_arr[:, None] == t_arr[None, :]
            edge_mat[same_tbl] = EDGE_SAME_TABLE
            # Same entity (core variable binding R_ij = I[e_i = e_j])
            same_ent = e_arr[:, None] == e_arr[None, :]
            edge_mat[same_ent] = EDGE_SAME_ENTITY
            # Direct foreign-key edges between distinct entities
            if entity_edges:
                # Group token indices by local entity ID for fast vectorized assignment
                ent_to_toks: Dict[int, List[int]] = defaultdict(list)
                for idx_tok, eid in enumerate(e_ids):
                    ent_to_toks[eid].append(idx_tok)
                for (src_e, dst_e), etype in entity_edges.items():
                    src_idx = ent_to_toks.get(src_e)
                    dst_idx = ent_to_toks.get(dst_e)
                    if src_idx and dst_idx:
                        edge_mat[np.ix_(src_idx, dst_idx)] = etype
            # Diagonal self edges
            np.fill_diagonal(edge_mat, EDGE_SELF)

        graphs.append(
            EntityWitemGraph(
                target_id=t_pk,
                token_ids=np.asarray(tok_ids, dtype=np.int32),
                entity_ids=e_arr,
                table_ids=t_arr,
                hop_dists=np.asarray(hops, dtype=np.int16),
                token_costs=np.asarray(costs, dtype=np.float32),
                edge_matrix=edge_mat,
            )
        )

    n_examples = len(graphs)
    lengths = np.asarray([len(g.token_ids) for g in graphs], dtype=np.int32)
    max_len = int(lengths.max()) if n_examples > 0 else 0

    token_ids_pad = np.zeros((n_examples, max_len), dtype=np.int32)
    attn_mask = np.zeros((n_examples, max_len), dtype=bool)
    entity_ids_pad = np.full((n_examples, max_len), -1, dtype=np.int32)
    table_ids_pad = np.full((n_examples, max_len), -1, dtype=np.int16)
    hop_dists_pad = np.full((n_examples, max_len), -1, dtype=np.int16)
    token_costs_pad = np.ones((n_examples, max_len), dtype=np.float32)
    edge_mat_pad = np.zeros((n_examples, max_len, max_len), dtype=np.int8)

    for i, g in enumerate(graphs):
        m = len(g.token_ids)
        if m == 0:
            continue
        token_ids_pad[i, :m] = g.token_ids
        attn_mask[i, :m] = True
        entity_ids_pad[i, :m] = g.entity_ids
        table_ids_pad[i, :m] = g.table_ids
        hop_dists_pad[i, :m] = g.hop_dists
        token_costs_pad[i, :m] = g.token_costs
        edge_mat_pad[i, :m, :m] = g.edge_matrix

    y = target_df[schema.target_column].to_numpy()
    subgroup_mask = (
        target_df[schema.subgroup_column].to_numpy(dtype=bool)
        if schema.subgroup_column
        else None
    )
    nuisance = (
        target_df[schema.nuisance_columns].to_numpy(dtype=np.float32)
        if schema.nuisance_columns
        else None
    )
    treatment = (
        target_df[schema.treatment_column].to_numpy(dtype=np.float32)
        if schema.treatment_column
        else None
    )

    return SerializedDataset(
        dataset_name=schema.name,
        vocab=vocab,
        table_vocab=table_vocab,
        target_ids=np.asarray(target_pks),
        y=y,
        subgroup_mask=subgroup_mask,
        nuisance=nuisance,
        nuisance_names=list(schema.nuisance_columns),
        treatment=treatment,
        token_ids=token_ids_pad,
        attention_mask=attn_mask,
        entity_ids=entity_ids_pad,
        table_ids=table_ids_pad,
        hop_dists=hop_dists_pad,
        token_costs=token_costs_pad,
        edge_matrix=edge_mat_pad,
        lengths=lengths,
    )


def wordification_feature_matrix(
    dataset: RelationalDataset,
    word_att_length: int = 1,
    max_hops: int = 3,
    include_target_features: bool = True,
    max_features: Optional[int] = None,
    cross_table: bool = False,
) -> Tuple[sparse.csr_matrix, List[str]]:
    """Wordification (Perovšek et al., 2015) generating compound witems of length 1..word_att_length.

    Args:
        cross_table: If False (intra-row mode), combines attributes within each single row.
            If True (multi-table mode), additionally joins along foreign-key paths up to
            `word_att_length` tables (e.g. `relatives__role__mother__FK__workplaces__org_type__hospital`),
            enabling cross-table co-reference at the cost of combinatorial growth in BOTH
            table width C and table depth H.
    """
    if word_att_length < 1:
        raise ValueError("word_att_length must be >= 1")
    dataset.validate()
    schema = dataset.schema
    row_by_pk, adj = _build_indexes(dataset)

    target_df = dataset.tables[schema.target_table]
    target_pk_col = schema.tables[schema.target_table].primary_key
    target_pks = target_df[target_pk_col].tolist()

    vocab: List[str] = []
    feat_to_idx: Dict[str, int] = {}
    rows: List[int] = []
    cols: List[int] = []

    def _emit(row_idx: int, feat: str) -> None:
        fidx = feat_to_idx.get(feat)
        if fidx is None:
            if max_features is not None and len(vocab) >= max_features:
                return
            fidx = len(vocab)
            vocab.append(feat)
            feat_to_idx[feat] = fidx
        rows.append(row_idx)
        cols.append(fidx)

    for row_idx, t_pk in enumerate(target_pks):
        entities, entity_edges = _extract_neighborhood(
            schema.target_table, t_pk, adj, max_hops=max_hops
        )
        per_entity_atomics: Dict[int, List[str]] = {}
        for local_eid, (tbl_name, pk_val, _) in enumerate(entities):
            if tbl_name == schema.target_table and not include_target_features:
                per_entity_atomics[local_eid] = []
                continue
            spec = schema.tables[tbl_name]
            row = row_by_pk[tbl_name][pk_val]
            atomics: List[str] = []
            for col in spec.feature_columns:
                val = row[col]
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                atomics.append(format_atomic_witem(tbl_name, col, val))
            atomics.sort()
            per_entity_atomics[local_eid] = atomics
            # Emit intra-row compound witems of length 1..word_att_length
            for k in range(1, min(word_att_length, len(atomics)) + 1):
                for combo in combinations(atomics, k):
                    _emit(row_idx, "__AND__".join(combo))

        if cross_table and word_att_length >= 2:
            # Build directed parent->child FK adjacency inside this entity's local neighborhood
            fk_children: Dict[int, List[int]] = defaultdict(list)
            for (u, v), etype in entity_edges.items():
                if etype == EDGE_FK_PARENT_TO_CHILD:
                    fk_children[u].append(v)

            # 2-table FK cross-witems: w_u__FK__w_v
            for u, children in fk_children.items():
                au = per_entity_atomics.get(u, ())
                if not au:
                    continue
                for v in children:
                    av = per_entity_atomics.get(v, ())
                    if not av:
                        continue
                    for wu in au:
                        for wv in av:
                            _emit(row_idx, f"{wu}__FK__{wv}")
                    # 3-table FK cross-witems: w_u__FK__w_v__FK__w_z
                    if word_att_length >= 3:
                        for z in fk_children.get(v, ()):
                            az = per_entity_atomics.get(z, ())
                            if not az:
                                continue
                            for wu in au:
                                for wv in av:
                                    for wz in az:
                                        _emit(row_idx, f"{wu}__FK__{wv}__FK__{wz}")
                            # 4-table FK cross-witems: w_u__FK__w_v__FK__w_z__FK__w_q
                            if word_att_length >= 4:
                                for q in fk_children.get(z, ()):
                                    aq = per_entity_atomics.get(q, ())
                                    if not aq:
                                        continue
                                    for wu in au:
                                        for wv in av:
                                            for wz in az:
                                                for wq in aq:
                                                    _emit(row_idx, f"{wu}__FK__{wv}__FK__{wz}__FK__{wq}")

    data = np.ones(len(rows), dtype=np.float32)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(len(target_pks), len(vocab)))
    return mat, vocab
