"""Deterministic post-hoc variable-bound relational rule extraction and exact clause evaluation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sqrt_sd.data.witemizer import (
    EDGE_FK_CHILD_TO_PARENT,
    EDGE_FK_PARENT_TO_CHILD,
    EDGE_SAME_ENTITY,
)


def _parse_witem(witem: str) -> Tuple[str, str, str]:
    parts = witem.split("__", 2)
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    return "entity", "attr", witem


@dataclass
class RelationalClause:
    """First-order existential conjunctive clause reconstructed from SQRT attention rollouts."""

    variables: List[str]
    var_tables: Dict[str, str]
    # List of (var_name, table, col, val, witem_str)
    atom_literals: List[Tuple[str, str, str, str, str]]
    # List of (var_u, var_v, edge_type) where edge_type in {FK_PARENT_TO_CHILD, FK_CHILD_TO_PARENT}
    fk_links: List[Tuple[str, str, int]] = field(default_factory=list)

    def format_clause(self) -> str:
        if not self.atom_literals:
            return "<EMPTY>"
        var_prefix = "exists " + ", ".join(self.variables) + ": "
        parts: List[str] = []
        # Order literals grouped cleanly with FK links between variables
        emitted_links = set()
        seen_vars = set()
        for var, tbl, col, val, _ in self.atom_literals:
            # Emit any FK link connecting an already-seen variable to this newly introduced variable
            if var not in seen_vars:
                for u, v, etype in self.fk_links:
                    key = (u, v, etype)
                    if key in emitted_links:
                        continue
                    if (u in seen_vars and v == var) or (v in seen_vars and u == var):
                        if etype == EDGE_FK_PARENT_TO_CHILD:
                            parts.append(f"fk({u}, {v})")
                        else:
                            parts.append(f"fk({v}, {u})")
                        emitted_links.add(key)
                seen_vars.add(var)
            parts.append(f"{tbl}.{col}({var})={val}")
        # Emit any remaining FK links
        for u, v, etype in self.fk_links:
            key = (u, v, etype)
            if key not in emitted_links:
                if etype == EDGE_FK_PARENT_TO_CHILD:
                    parts.append(f"fk({u}, {v})")
                else:
                    parts.append(f"fk({v}, {u})")
        return var_prefix + " AND ".join(parts)


@dataclass
class ExtractedRule:
    """Human-readable variable-bound relational rule extracted for one subgroup slot."""

    slot_index: int
    witems: List[str]
    witem_scores: Dict[str, float]
    coverage: float
    mean_membership: float
    rule_string: str
    clause: Optional[RelationalClause] = None
    clause_string: str = ""


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _reconstruct_relational_clause(
    selected_witems: Sequence[str],
    selected_token_ids: Sequence[int],
    token_ids: np.ndarray,
    attention_mask: np.ndarray,
    rollout_k: np.ndarray,
    edge_matrix: np.ndarray,
    act_indices: np.ndarray,
    bind_threshold: float = 0.55,
) -> RelationalClause:
    """Reconstruct logical variable bindings (same_entity) and FK chain links from active graphs."""
    r = len(selected_witems)
    if r == 0:
        return RelationalClause(variables=[], var_tables={}, atom_literals=[], fk_links=[])

    parsed = [_parse_witem(w) for w in selected_witems]
    uf = _UnionFind(r)

    # Measure co-occurrence of same_entity and FK edges across activating instances
    same_ent_hits = np.zeros((r, r), dtype=np.float64)
    fk_p2c_hits = np.zeros((r, r), dtype=np.float64)
    fk_c2p_hits = np.zeros((r, r), dtype=np.float64)
    both_present = np.zeros((r, r), dtype=np.float64)

    for idx in act_indices:
        valid = attention_mask[idx]
        toks = token_ids[idx, valid]
        weights = rollout_k[idx, valid]
        edges = edge_matrix[idx][np.ix_(valid, valid)]

        # Collect positions of each selected witem in this instance
        pos_map: List[np.ndarray] = [
            np.where(toks == tid)[0] for tid in selected_token_ids
        ]

        for a in range(r):
            pa = pos_map[a]
            if len(pa) == 0:
                continue
            for b in range(a + 1, r):
                pb = pos_map[b]
                if len(pb) == 0:
                    continue
                both_present[a, b] += 1.0
                sub_e = edges[np.ix_(pa, pb)]
                # Weight evidence by whether a linked pair exists among high-rollout occurrences
                # (check exact existence of same_entity / FK link on the highest-scoring pair first)
                w_pair = weights[pa][:, None] + weights[pb][None, :]
                if np.any(sub_e == EDGE_SAME_ENTITY):
                    # Verify the same-entity pair carries competitive rollout mass
                    best_linked = float(w_pair[sub_e == EDGE_SAME_ENTITY].max())
                    best_any = float(w_pair.max())
                    if best_linked >= 0.5 * best_any:
                        same_ent_hits[a, b] += 1.0
                if np.any(sub_e == EDGE_FK_PARENT_TO_CHILD):
                    best_linked = float(w_pair[sub_e == EDGE_FK_PARENT_TO_CHILD].max())
                    best_any = float(w_pair.max())
                    if best_linked >= 0.5 * best_any:
                        fk_p2c_hits[a, b] += 1.0
                if np.any(sub_e == EDGE_FK_CHILD_TO_PARENT):
                    best_linked = float(w_pair[sub_e == EDGE_FK_CHILD_TO_PARENT].max())
                    best_any = float(w_pair.max())
                    if best_linked >= 0.5 * best_any:
                        fk_c2p_hits[a, b] += 1.0

    # Step 1: Merge witems from the same table that bind on the same entity
    for a in range(r):
        for b in range(a + 1, r):
            if parsed[a][0] != parsed[b][0]:
                continue
            denom = both_present[a, b]
            if denom > 0 and (same_ent_hits[a, b] / denom) >= bind_threshold:
                uf.union(a, b)

    # Assign readable variable names per table group (e.g., r1, w1, c1)
    root_to_members: Dict[int, List[int]] = defaultdict(list)
    for a in range(r):
        root_to_members[uf.find(a)].append(a)

    table_counters: Dict[str, int] = defaultdict(int)
    root_to_var: Dict[int, str] = {}
    var_tables: Dict[str, str] = {}
    variables: List[str] = []

    for root in sorted(root_to_members.keys()):
        tbl = parsed[root][0]
        table_counters[tbl] += 1
        prefix = tbl[0].lower() if tbl else "e"
        vname = f"{prefix}{table_counters[tbl]}"
        # Avoid name collisions across tables sharing the same first letter
        if vname in var_tables:
            vname = f"{tbl[:3].lower()}{table_counters[tbl]}"
        root_to_var[root] = vname
        var_tables[vname] = tbl
        variables.append(vname)

    atom_literals = [
        (root_to_var[uf.find(a)], parsed[a][0], parsed[a][1], parsed[a][2], selected_witems[a])
        for a in range(r)
    ]

    # Step 2: Detect foreign-key edges between distinct logical variable groups
    fk_links: List[Tuple[str, str, int]] = []
    roots = sorted(root_to_members.keys())
    for i_idx, r_u in enumerate(roots):
        for r_v in roots[i_idx + 1 :]:
            best_p2c = 0.0
            best_c2p = 0.0
            for a in root_to_members[r_u]:
                for b in root_to_members[r_v]:
                    lo, hi = (a, b) if a < b else (b, a)
                    denom = both_present[lo, hi]
                    if denom <= 0:
                        continue
                    if a < b:
                        best_p2c = max(best_p2c, fk_p2c_hits[lo, hi] / denom)
                        best_c2p = max(best_c2p, fk_c2p_hits[lo, hi] / denom)
                    else:
                        best_p2c = max(best_p2c, fk_c2p_hits[lo, hi] / denom)
                        best_c2p = max(best_c2p, fk_p2c_hits[lo, hi] / denom)
            vu, vv = root_to_var[r_u], root_to_var[r_v]
            if best_p2c >= bind_threshold and best_p2c >= best_c2p:
                fk_links.append((vu, vv, EDGE_FK_PARENT_TO_CHILD))
            elif best_c2p >= bind_threshold:
                fk_links.append((vu, vv, EDGE_FK_CHILD_TO_PARENT))

    return RelationalClause(
        variables=variables,
        var_tables=var_tables,
        atom_literals=atom_literals,
        fk_links=fk_links,
    )


def evaluate_relational_clause(
    clause: RelationalClause,
    vocab: Sequence[str],
    token_ids: np.ndarray,
    entity_ids: np.ndarray,
    edge_matrix: np.ndarray,
    attention_mask: np.ndarray,
) -> np.ndarray:
    """Strictly evaluate an existential variable-bound RelationalClause on every serialized entity.

    Returns a boolean array of shape (N,) indicating which target entities satisfy the hard
    first-order clause (matching all same-entity conjunctions and directed FK links).
    """
    n_examples = token_ids.shape[0]
    if not clause.variables:
        return np.zeros(n_examples, dtype=bool)

    vocab_to_id = {w: i for i, w in enumerate(vocab)}
    var_req_tokens: Dict[str, List[int]] = defaultdict(list)
    for var, _, _, _, witem in clause.atom_literals:
        tid = vocab_to_id.get(witem)
        if tid is None:
            return np.zeros(n_examples, dtype=bool)
        var_req_tokens[var].append(tid)

    # Adjacency list of required FK constraints between variables
    var_constraints: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for u, v, etype in clause.fk_links:
        var_constraints[u].append((v, etype))
        rev = EDGE_FK_CHILD_TO_PARENT if etype == EDGE_FK_PARENT_TO_CHILD else EDGE_FK_PARENT_TO_CHILD
        var_constraints[v].append((u, rev))

    vars_order = list(clause.variables)
    satisfied = np.zeros(n_examples, dtype=bool)

    for i in range(n_examples):
        valid = attention_mask[i]
        toks = token_ids[i, valid]
        eids = entity_ids[i, valid]
        edges = edge_matrix[i][np.ix_(valid, valid)]

        # Map each local entity ID -> set of atomic witem IDs & representative token index
        ent_toks: Dict[int, set[int]] = defaultdict(set)
        ent_rep: Dict[int, int] = {}
        for pos_idx, (tid, eid) in enumerate(zip(toks.tolist(), eids.tolist())):
            ent_toks[eid].add(tid)
            ent_rep.setdefault(eid, pos_idx)

        # Candidate local entities for each logical variable
        cands: Dict[str, List[int]] = {}
        impossible = False
        for v in vars_order:
            req = var_req_tokens[v]
            matched = [eid for eid, tset in ent_toks.items() if all(t in tset for t in req)]
            if not matched:
                impossible = True
                break
            cands[v] = matched
        if impossible:
            continue

        # Backtracking existential subgraph match (distinct entities per variable)
        assignment: Dict[str, int] = {}
        used_entities: set[int] = set()

        def _backtrack(v_idx: int) -> bool:
            if v_idx == len(vars_order):
                return True
            v = vars_order[v_idx]
            for eid in cands[v]:
                if eid in used_entities:
                    continue
                rep_v = ent_rep[eid]
                ok = True
                for other_v, req_edge in var_constraints.get(v, ()):
                    if other_v in assignment:
                        rep_o = ent_rep[assignment[other_v]]
                        if int(edges[rep_v, rep_o]) != req_edge:
                            ok = False
                            break
                if not ok:
                    continue
                assignment[v] = eid
                used_entities.add(eid)
                if _backtrack(v_idx + 1):
                    return True
                del assignment[v]
                used_entities.remove(eid)
            return False

        satisfied[i] = _backtrack(0)

    return satisfied


def _drop_literal_from_clause(clause: RelationalClause, drop_idx: int) -> RelationalClause:
    """Return a new RelationalClause with atom_literals[drop_idx] removed and unused vars/links pruned."""
    new_lits = [lit for idx, lit in enumerate(clause.atom_literals) if idx != drop_idx]
    used_vars = {lit[0] for lit in new_lits}
    new_vars = [v for v in clause.variables if v in used_vars]
    new_var_tables = {v: clause.var_tables[v] for v in new_vars}
    new_links = [lk for lk in clause.fk_links if lk[0] in used_vars and lk[1] in used_vars]
    return RelationalClause(
        variables=new_vars,
        var_tables=new_var_tables,
        atom_literals=new_lits,
        fk_links=new_links,
    )


def prune_relational_clause(
    clause: RelationalClause,
    vocab: Sequence[str],
    token_ids: np.ndarray,
    entity_ids: np.ndarray,
    edge_matrix: np.ndarray,
    attention_mask: np.ndarray,
    y: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    min_improvement: float = -1e-4,
) -> RelationalClause:
    """Greedy backward rule pruning on training data (standard CN2/ILP post-pruning).

    Iteratively drops any literal whose removal increases or preserves (within `min_improvement`)
    weighted hard-rule WRAcc, eliminating over-specific or unlinked distractor conjuncts while
    strictly preserving relational chain bindings that drive WRAcc.
    """
    if len(clause.atom_literals) <= 1:
        return clause

    y_arr = np.asarray(y, dtype=np.float64)
    if sample_weights is None:
        w = np.ones_like(y_arr, dtype=np.float64)
    else:
        w = np.asarray(sample_weights, dtype=np.float64)
    w_sum = max(float(w.sum()), 1e-12)
    y_bar = float(np.sum(w * y_arr) / w_sum)

    def _score(cl: RelationalClause) -> float:
        m = evaluate_relational_clause(cl, vocab, token_ids, entity_ids, edge_matrix, attention_mask)
        return float(np.sum(w * m.astype(np.float64) * (y_arr - y_bar)) / w_sum)

    current = clause
    cur_score = _score(current)

    while len(current.atom_literals) > 1:
        best_cand: Optional[RelationalClause] = None
        best_score = cur_score + min_improvement
        for idx in range(len(current.atom_literals)):
            cand = _drop_literal_from_clause(current, idx)
            sc = _score(cand)
            if sc >= best_score:
                best_score = sc
                best_cand = cand
        if best_cand is None:
            break
        current = best_cand
        cur_score = best_score
    return current


def extract_subgroup_rules(
    vocab: Sequence[str],
    token_ids: np.ndarray,
    attention_mask: np.ndarray,
    memberships: np.ndarray,
    rollout_attn: np.ndarray,
    edge_matrix: Optional[np.ndarray] = None,
    activation_threshold: float = 0.5,
    min_share_of_top: float = 0.22,
    min_abs_score: float = 0.03,
    max_conjuncts: int = 5,
    use_contrastive_lift: bool = True,
) -> List[ExtractedRule]:
    """Extract deterministic variable-bound relational clauses from trained SQRT rollouts."""
    n_examples, n_slots = memberships.shape
    vocab_size = len(vocab)
    rules: List[ExtractedRule] = []

    for k in range(n_slots):
        s_k = memberships[:, k]
        act_mask = s_k >= activation_threshold
        coverage = float(act_mask.mean()) if n_examples > 0 else 0.0
        mean_s = float(s_k.mean()) if n_examples > 0 else 0.0

        # Fall back to top 20% activating instances if hard threshold is empty
        eff_act_mask = act_mask
        if not np.any(eff_act_mask):
            cutoff_s = float(np.quantile(s_k, 0.8))
            eff_act_mask = s_k >= cutoff_s
        inact_mask = ~eff_act_mask

        pos_mass = np.zeros(vocab_size, dtype=np.float64)
        neg_mass = np.zeros(vocab_size, dtype=np.float64)

        n_pos = int(eff_act_mask.sum())
        n_neg = int(inact_mask.sum())

        for i in range(n_examples):
            valid = attention_mask[i]
            toks = token_ids[i, valid]
            weights = rollout_attn[i, k, valid]
            if eff_act_mask[i]:
                np.add.at(pos_mass, toks, weights)
            else:
                np.add.at(neg_mass, toks, weights)

        pos_mean = pos_mass / max(n_pos, 1)
        neg_mean = neg_mass / max(n_neg, 1)

        if use_contrastive_lift and n_neg > 0:
            scores = pos_mean - 0.5 * neg_mean
        else:
            scores = pos_mean

        scores[0] = -1e9

        top_indices = np.argsort(scores)[::-1]
        best_score = float(scores[top_indices[0]]) if len(top_indices) > 0 else 0.0
        cutoff = max(min_abs_score, min_share_of_top * best_score)

        selected_witems: List[str] = []
        selected_tids: List[int] = []
        selected_scores: Dict[str, float] = {}
        for idx in top_indices[:max_conjuncts]:
            sc = float(scores[idx])
            if sc < cutoff or sc <= 0.0:
                break
            tid = int(idx)
            wname = vocab[tid]
            selected_witems.append(wname)
            selected_tids.append(tid)
            selected_scores[wname] = round(sc, 4)

        flat_str = " AND ".join(selected_witems) if selected_witems else "<EMPTY>"

        clause: Optional[RelationalClause] = None
        clause_str = flat_str
        if edge_matrix is not None and selected_witems:
            act_indices = np.where(eff_act_mask)[0]
            clause = _reconstruct_relational_clause(
                selected_witems=selected_witems,
                selected_token_ids=selected_tids,
                token_ids=token_ids,
                attention_mask=attention_mask,
                rollout_k=rollout_attn[:, k, :],
                edge_matrix=edge_matrix,
                act_indices=act_indices,
            )
            clause_str = clause.format_clause()

        rules.append(
            ExtractedRule(
                slot_index=k,
                witems=selected_witems,
                witem_scores=selected_scores,
                coverage=coverage,
                mean_membership=mean_s,
                rule_string=flat_str,
                clause=clause,
                clause_string=clause_str,
            )
        )
    return rules
