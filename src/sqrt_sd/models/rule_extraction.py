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

    def format_prolog(
        self,
        head_name: str = "subgroup_1",
        target_var: str = "X",
        target_table: Optional[str] = None,
    ) -> str:
        """Render the clause as a standard Prolog / Datalog rule with invented head predicate.

        Variables appearing only in the body (e.g., R1, W1, P1) are implicitly existentially
        quantified in Prolog/Datalog, matching Metagol and RSD conventions:
            subgroup_1(X) :- has_relatives(X, R1), relatives_role(R1, mother), ...
        """
        if not self.atom_literals:
            return f"{head_name}({target_var}) :- false."

        var_map = {v: v.upper() for v in self.variables}
        body: List[str] = []
        emitted_links = set()
        seen_vars = set()

        # Connect root non-target witness variable(s) to the target variable X
        child_vars = set()
        for u, v, etype in self.fk_links:
            child_vars.add(v if etype == EDGE_FK_PARENT_TO_CHILD else u)
        roots = [v for v in self.variables if v not in child_vars]
        if not roots and self.variables:
            roots = [self.variables[0]]

        for r in roots:
            tbl = self.var_tables.get(r, "entity")
            if target_table is not None and tbl == target_table:
                var_map[r] = target_var
            else:
                body.append(f"has_{tbl}({target_var}, {var_map[r]})")

        for var, tbl, col, val, _ in self.atom_literals:
            if var not in seen_vars:
                for u, v, etype in self.fk_links:
                    key = (u, v, etype)
                    if key in emitted_links:
                        continue
                    if (u in seen_vars and v == var) or (v in seen_vars and u == var):
                        p, c = (u, v) if etype == EDGE_FK_PARENT_TO_CHILD else (v, u)
                        c_tbl = self.var_tables.get(c, "child")
                        body.append(f"has_{c_tbl}({var_map[p]}, {var_map[c]})")
                        emitted_links.add(key)
                seen_vars.add(var)
            body.append(f"{tbl}_{col}({var_map[var]}, {val})")

        for u, v, etype in self.fk_links:
            key = (u, v, etype)
            if key not in emitted_links:
                p, c = (u, v) if etype == EDGE_FK_PARENT_TO_CHILD else (v, u)
                c_tbl = self.var_tables.get(c, "child")
                body.append(f"has_{c_tbl}({var_map[p]}, {var_map[c]})")

        return f"{head_name}({target_var}) :- " + ", ".join(body) + "."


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


def _extract_witness_lgg_clause(
    vocab: Sequence[str],
    token_ids: np.ndarray,
    entity_ids: np.ndarray,
    attention_mask: np.ndarray,
    rollout_k: np.ndarray,
    edge_matrix: np.ndarray,
    act_indices: np.ndarray,
    inact_indices: np.ndarray,
    cross_k: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    sample_weights: Optional[np.ndarray] = None,
    min_support: float = 0.65,
    max_chain_hops: int = 3,
    max_literals_per_var: int = 4,
) -> Optional[RelationalClause]:
    """Neural Skolem Witness + Mode-Anchored Soft LGG (Least General Generalization) extractor.

    For each activating instance x_i:
      1. Identify the primary witness entity e_0* = argmax_e sum_{p in e} cross_attn[p]
         (using sparse Entmax cross-attention so distractor rows with zero cross-attention
         never win, falling back to rollout when cross_k is None).
      2. Expand greedily along highest-rollout FK-linked neighbor entities e_1*, e_2*, ...
      3. Anchor on enriched mode witems on e_0* (handling disjunctive neural slots cleanly)
         and take the high-support intersection (soft Plotkin LGG) along the witness chain.
    """
    if len(act_indices) == 0:
        return None

    witness_weights = cross_k if cross_k is not None else rollout_k
    # Each witness tree node: (eid, table_name, witems_list, parent_hop_idx, edge_type_from_parent)
    witness_chains: List[List[Tuple[int, str, List[str], int, int]]] = []
    hop_edge_counts: List[Dict[Tuple[int, int], int]] = [defaultdict(int) for _ in range(max_chain_hops)]
    hop_table_counts: List[Dict[str, int]] = [defaultdict(int) for _ in range(max_chain_hops)]

    for idx in act_indices:
        valid = attention_mask[idx]
        toks = token_ids[idx, valid]
        eids = entity_ids[idx, valid]
        w_primary = witness_weights[idx, valid]
        w_roll = rollout_k[idx, valid]
        edges = edge_matrix[idx][np.ix_(valid, valid)]

        if len(toks) == 0:
            continue

        ent_mass_primary: Dict[int, float] = defaultdict(float)
        ent_mass_roll: Dict[int, float] = defaultdict(float)
        ent_toks: Dict[int, List[str]] = defaultdict(list)
        ent_pos: Dict[int, int] = {}
        for pos, (tid, eid, wp, wr) in enumerate(
            zip(toks.tolist(), eids.tolist(), w_primary.tolist(), w_roll.tolist())
        ):
            ent_mass_primary[eid] += wp
            ent_mass_roll[eid] += wr
            ent_toks[eid].append(vocab[tid])
            ent_pos.setdefault(eid, pos)

        # Primary witness e_0*: highest signed additive logit contribution (or cross-attn mass)
        if cross_k is not None:
            e0 = max(ent_mass_primary.keys(), key=lambda e: ent_mass_primary[e])
        else:
            e0 = max(ent_mass_roll.keys(), key=lambda e: ent_mass_roll[e])
        tbl0 = _parse_witem(ent_toks[e0][0])[0]
        chain: List[Tuple[int, str, List[str], int, int]] = [(e0, tbl0, ent_toks[e0], -1, 0)]
        hop_table_counts[0][tbl0] += 1

        # Greedy connected witness TREE expansion (Prim-style): at each step pick the
        # highest-rollout unvisited entity FK-linked to ANY already-visited tree node.
        # This handles both linear chains AND middle-anchor trees (e.g., rel <- work -> proj)!
        visited = {e0}
        for hop in range(1, max_chain_hops):
            best_nxt = None
            best_score = -1.0
            best_parent_hop = 0
            best_etype = 0
            for p_hop, (p_eid, _, _, _, _) in enumerate(chain):
                p_cur = ent_pos[p_eid]
                for cand_e, p_cand in ent_pos.items():
                    if cand_e in visited:
                        continue
                    et = int(edges[p_cur, p_cand])
                    if et in (EDGE_FK_PARENT_TO_CHILD, EDGE_FK_CHILD_TO_PARENT):
                        if ent_mass_roll[cand_e] > best_score:
                            best_score = ent_mass_roll[cand_e]
                            best_nxt = cand_e
                            best_parent_hop = p_hop
                            best_etype = et
            if best_nxt is None:
                break
            tbl_n = _parse_witem(ent_toks[best_nxt][0])[0]
            chain.append((best_nxt, tbl_n, ent_toks[best_nxt], best_parent_hop, best_etype))
            hop_table_counts[hop][tbl_n] += 1
            hop_edge_counts[hop][(best_parent_hop, best_etype)] += 1
            visited.add(best_nxt)

        witness_chains.append(chain)

    if not witness_chains:
        return None

    def _build_lgg_from_chains(sub_chains: List[List[Tuple[int, str, List[str], int, int]]]) -> Optional[RelationalClause]:
        """Align witness trees by canonical table role (not arbitrary BFS discovery order!)."""
        n_c = len(sub_chains)
        if n_c == 0:
            return None

        # Aggregate per-table occurrence counts, witems, and FK edges between tables
        tbl_presence: Dict[str, int] = defaultdict(int)
        tbl_witems: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        edge_counts: Dict[Tuple[str, str, int], int] = defaultdict(int)

        for ch in sub_chains:
            seen_tbls_in_ch: set[str] = set()
            hop_tbls = [node[1] for node in ch]
            for h, (_, th, wlist, ph, et) in enumerate(ch):
                if th in seen_tbls_in_ch:
                    continue
                seen_tbls_in_ch.add(th)
                tbl_presence[th] += 1
                for w in set(wlist):
                    tbl_witems[th][w] += 1
                if h > 0 and 0 <= ph < len(hop_tbls) and hop_tbls[ph] != th:
                    edge_counts[(hop_tbls[ph], th, et)] += 1

        # Keep tables present in >= 50% of witness trees, ordered by presence then name
        kept_tbls = [t for t, cnt in sorted(tbl_presence.items(), key=lambda kv: (-kv[1], kv[0])) if cnt / n_c >= 0.5]
        if not kept_tbls:
            return None

        variables: List[str] = []
        var_tables: Dict[str, str] = {}
        tbl_to_var: Dict[str, str] = {}
        atom_literals: List[Tuple[str, str, str, str, str]] = []
        fk_links: List[Tuple[str, str, int]] = []
        table_counters: Dict[str, int] = defaultdict(int)

        for dom_tbl in kept_tbls:
            n_t = tbl_presence[dom_tbl]
            kept = [
                (w, cnt / n_t)
                for w, cnt in tbl_witems[dom_tbl].items()
                if (cnt / n_t) >= min_support
            ]
            kept.sort(key=lambda kv: (-kv[1], kv[0]))
            kept = kept[:max_literals_per_var]
            if not kept:
                continue

            table_counters[dom_tbl] += 1
            prefix = dom_tbl[0].lower() if dom_tbl else "e"
            vname = f"{prefix}{table_counters[dom_tbl]}"
            if vname in var_tables:
                vname = f"{dom_tbl[:3].lower()}{table_counters[dom_tbl]}"
            variables.append(vname)
            var_tables[vname] = dom_tbl
            tbl_to_var[dom_tbl] = vname

            for w, _ in kept:
                tbl, col, val = _parse_witem(w)
                atom_literals.append((vname, tbl, col, val, w))

        # Reconstruct spanning tree of FK links between kept table variables
        used_pairs: set[Tuple[str, str]] = set()
        for (t_src, t_dst, et), cnt in sorted(edge_counts.items(), key=lambda kv: -kv[1]):
            if t_src in tbl_to_var and t_dst in tbl_to_var and cnt / n_c >= 0.3:
                pair = tuple(sorted((t_src, t_dst)))
                if pair not in used_pairs:
                    used_pairs.add(pair)
                    fk_links.append((tbl_to_var[t_src], tbl_to_var[t_dst], et))

        if not atom_literals:
            return None
        return RelationalClause(
            variables=variables,
            var_tables=var_tables,
            atom_literals=atom_literals,
            fk_links=fk_links,
        )

    # Candidate 0: Table-aligned LGG across ALL witness trees (invariant to which table e0 anchored on!)
    candidate_clauses: List[RelationalClause] = []
    all_cl = _build_lgg_from_chains(witness_chains)
    if all_cl is not None:
        candidate_clauses.append(all_cl)

    # Candidate anchored clusters on e_0* (top enriched witems with >= 12% witness support)
    dom_tbl0, _ = max(hop_table_counts[0].items(), key=lambda kv: kv[1])
    chains_t0 = [ch for ch in witness_chains if ch[0][1] == dom_tbl0]

    base_cl = _build_lgg_from_chains(chains_t0)
    if base_cl is not None:
        candidate_clauses.append(base_cl)

    if len(chains_t0) >= 3:
        bg_counts: Dict[str, int] = defaultdict(int)
        n_bg_ents = 0
        for idx in inact_indices[:500]:
            valid = attention_mask[idx]
            toks = token_ids[idx, valid]
            eids = entity_ids[idx, valid]
            ent_map: Dict[int, set[str]] = defaultdict(set)
            for tid, eid in zip(toks.tolist(), eids.tolist()):
                ent_map[eid].add(vocab[tid])
            for tset in ent_map.values():
                if tset and _parse_witem(next(iter(tset)))[0] == dom_tbl0:
                    n_bg_ents += 1
                    for w in tset:
                        bg_counts[w] += 1

        wit_counts: Dict[str, int] = defaultdict(int)
        for ch in chains_t0:
            for w in set(ch[0][2]):
                wit_counts[w] += 1

        anchors: List[Tuple[float, str]] = []
        for w, cnt in wit_counts.items():
            wf = cnt / len(chains_t0)
            if wf < 0.12:
                continue
            bf = (bg_counts[w] / n_bg_ents) if n_bg_ents > 0 else 0.0
            lift = wf - bf
            if lift > 0.03:
                anchors.append((lift, w))
        anchors.sort(key=lambda kv: -kv[0])

        for _, anchor_w in anchors[:4]:
            anchored = [ch for ch in chains_t0 if anchor_w in ch[0][2]]
            if len(anchored) >= 3:
                cl = _build_lgg_from_chains(anchored)
                if cl is not None:
                    candidate_clauses.append(cl)

    if not candidate_clauses:
        return None
    if len(candidate_clauses) == 1 or y_train is None:
        return candidate_clauses[-1]

    # Pick the candidate anchored LGG clause with highest training weighted WRAcc
    y_arr = np.asarray(y_train, dtype=np.float64)
    w_arr = np.ones_like(y_arr) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    w_sum = max(float(w_arr.sum()), 1e-12)
    y_bar = float(np.sum(w_arr * y_arr) / w_sum)

    best_cl = candidate_clauses[0]
    best_sc = -1e9
    for cl in candidate_clauses:
        m = evaluate_relational_clause(cl, vocab, token_ids, entity_ids, edge_matrix, attention_mask)
        sc = float(np.sum(w_arr * m.astype(np.float64) * (y_arr - y_bar)) / w_sum)
        if sc > best_sc:
            best_sc = sc
            best_cl = cl
    return best_cl


def extract_subgroup_rules(
    vocab: Sequence[str],
    token_ids: np.ndarray,
    attention_mask: np.ndarray,
    memberships: np.ndarray,
    rollout_attn: np.ndarray,
    edge_matrix: Optional[np.ndarray] = None,
    entity_ids: Optional[np.ndarray] = None,
    cross_attn: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    sample_weights: Optional[np.ndarray] = None,
    activation_threshold: float = 0.5,
    min_share_of_top: float = 0.10,
    min_abs_score: float = 0.01,
    max_conjuncts: int = 6,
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
            # Strong contrastive subtraction (0.9 * neg_mean) cancels frequent background
            # distractors whose rollout is identical across positives and negatives, while
            # preserving co-referenced relational conjuncts elevated on activating entities.
            scores = pos_mean - 0.9 * neg_mean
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
        if edge_matrix is not None:
            act_indices = np.where(eff_act_mask)[0]
            inact_indices = np.where(inact_mask)[0]
            # Prefer Neural Skolem Witness + Soft LGG when entity_ids are available
            if entity_ids is not None and len(act_indices) > 0:
                clause = _extract_witness_lgg_clause(
                    vocab=vocab,
                    token_ids=token_ids,
                    entity_ids=entity_ids,
                    attention_mask=attention_mask,
                    rollout_k=rollout_attn[:, k, :],
                    edge_matrix=edge_matrix,
                    act_indices=act_indices,
                    inact_indices=inact_indices,
                    cross_k=cross_attn[:, k, :] if cross_attn is not None else None,
                    y_train=y_train,
                    sample_weights=sample_weights,
                )
            if clause is None and selected_witems:
                clause = _reconstruct_relational_clause(
                    selected_witems=selected_witems,
                    selected_token_ids=selected_tids,
                    token_ids=token_ids,
                    attention_mask=attention_mask,
                    rollout_k=rollout_attn[:, k, :],
                    edge_matrix=edge_matrix,
                    act_indices=act_indices,
                )
            if clause is not None:
                clause_str = clause.format_clause()
                selected_witems = [lit[4] for lit in clause.atom_literals]
                flat_str = " AND ".join(selected_witems) if selected_witems else "<EMPTY>"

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
