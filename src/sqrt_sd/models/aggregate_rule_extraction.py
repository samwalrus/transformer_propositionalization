"""Executable existential and conditional-aggregate Prolog rule extraction with validation pruning.

Given a trained RelSQ model (or an attribution baseline for ablation), extracts and evaluates
executable hard symbolic Prolog rules:
  - Existential first-order conjunctive clauses:
      `subgroup_k(X) :- has_T1(X, E1), T1_col(E1, val), has_T2(E1, E2), ...`
  - Conditional COUNT:
      `subgroup_k(X) :- aggregate_all(count, (has_T(X, E), T_col(E, val), ...), C), C >= tau.`
  - Conditional AVG (restricted strictly to genuinely continuous quantitative columns, never
    categorical identifier codes, and requiring multi-row averaging):
      `subgroup_k(X) :- findall(V, (has_T(X, E), T_col(E, val), T_num(E, V)), L), avg_list(L, Avg), Avg >= tau.`

Candidate predicates are restricted strictly to the top-attributed atomic witems on training
positives; tautological literals (>=98% train support) are stripped; and when `val_idx` is
provided, existential clauses are backward-pruned on `val_idx`, the winning candidate (existential
vs. COUNT vs. AVG) is selected by `val_wracc`, and the extractor abstains (`<EMPTY>`) if
`val_wracc <= 0.0`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import SerializedDataset
from sqrt_sd.metrics.subgroup import wracc
from sqrt_sd.models.rule_extraction import (
    ExtractedRule,
    RelationalClause,
    _drop_literal_from_clause,
    evaluate_relational_clause,
    prune_relational_clause,
)

# Column-name substrings that denote categorical identifier codes rather than continuous quantities
_CATEGORICAL_CODE_TOKENS = (
    "atomtype",
    "atom_type",
    "bondtype",
    "bond_type",
    "type",
    "_id",
    "code",
    "class",
    "label",
    "index",
    "category",
)


def is_quantitative_numeric_column(col_name: str, series: pd.Series) -> bool:
    """Return True iff `series` is a genuinely quantitative numeric column safe for AVG.

    Explicitly rejects categorical integer codes (e.g., Mutagenesis/Carcinogenesis `atomtype`
    codes such as 3, 22, 29), binary 0/1 indicators, and low-cardinality IDs.
    """
    if not pd.api.types.is_numeric_dtype(series):
        return False
    low = col_name.lower()
    if any(tok in low for tok in _CATEGORICAL_CODE_TOKENS):
        return False
    vals = pd.to_numeric(pd.Series(series), errors="coerce").dropna()
    if len(vals) < 10:
        return False
    if vals.nunique() < 4:
        return False
    return True


@dataclass
class ExtractedHardRule:
    """An executable hard symbolic Prolog rule (existential, conditional COUNT, or conditional AVG)."""

    rule_type: str  # "existential" | "cond_count" | "cond_avg" | "empty"
    prolog: str
    rule_len: int
    train_wracc: float
    test_wracc: float
    test_coverage: float
    soft_hard_fidelity: float
    witems: List[str]
    test_mask: np.ndarray
    val_wracc: float = 0.0


def _parse_witem(witem: str) -> Optional[Tuple[str, str, str]]:
    parts = witem.split("__")
    if len(parts) < 3:
        return None
    return parts[0], parts[1], "__".join(parts[2:])


def _eval_child_condition(cdf: pd.DataFrame, cond_lits: Sequence[Tuple[str, str]]) -> np.ndarray:
    mask = np.ones(len(cdf), dtype=bool)
    for col, val in cond_lits:
        if col not in cdf.columns:
            return np.zeros(len(cdf), dtype=bool)
        mask &= cdf[col].astype(str).to_numpy() == val
    return mask


def _format_count_prolog(
    head: str,
    fk_table: str,
    cond_lits: Sequence[Tuple[str, str]],
    thr: int,
    op: str = ">=",
) -> str:
    var = fk_table[0].upper() + "1"
    body_parts = [f"has_{fk_table}(X, {var})"] + [f"{fk_table}_{c}({var}, {v})" for c, v in cond_lits]
    return f"{head}(X) :- aggregate_all(count, ({', '.join(body_parts)}), C), C {op} {thr}."


def _format_numeric_literal_prolog(
    head_name: str,
    child_table: str,
    cond_lits: Sequence[Tuple[str, str]],
    num_col: str,
    thr: float,
    op: str,
) -> str:
    """Render a 1-to-1 numeric threshold honestly as a Prolog numeric literal (not an AVG)."""
    v = f"{child_table[0].upper()}1"
    body = [f"has_{child_table}(X, {v})"]
    for col, val in cond_lits:
        body.append(f"{child_table}_{col}({v}, {val})")
    body.append(f"{child_table}_{num_col}({v}, V)")
    prolog_op = ">=" if op == ">=" else "=<"
    body.append(f"V {prolog_op} {thr:.2f}")
    return f"{head_name}(X) :- " + ", ".join(body) + "."


def _format_avg_prolog(
    head: str,
    fk_table: str,
    cond_lits: Sequence[Tuple[str, str]],
    num_col: str,
    thr: float,
    op: str = ">=",
) -> str:
    var = fk_table[0].upper() + "1"
    body_parts = [f"has_{fk_table}(X, {var})"]
    body_parts.extend(f"{fk_table}_{c}({var}, {v})" for c, v in cond_lits)
    body_parts.append(f"{fk_table}_{num_col}({var}, V)")
    return f"{head}(X) :- findall(V, ({', '.join(body_parts)}), L), avg_list(L, Avg), Avg {op} {thr:.2f}."


def _strip_tautological_literals(
    clause: RelationalClause,
    serialized: SerializedDataset,
    train_idx: np.ndarray,
    max_support_frac: float = 0.98,
) -> RelationalClause:
    """Remove vacuous/tautological literals (e.g., `atom_element(A1, c)` satisfied by >=98%
    of training molecules) whenever removing them does not disconnect required FK chains."""
    if len(clause.atom_literals) <= 1:
        return clause
    toks_tr = serialized.token_ids[train_idx]
    vocab_to_id = {w: i for i, w in enumerate(serialized.vocab)}
    n_tr = max(1, len(train_idx))

    # Count how many literals each variable owns (don't orphan an FK-linked variable!)
    linked_vars = set()
    for u, v, _ in clause.fk_links:
        linked_vars.add(u)
        linked_vars.add(v)

    cur = clause
    changed = True
    while changed and len(cur.atom_literals) > 1:
        changed = False
        var_counts: Dict[str, int] = {}
        for lit in cur.atom_literals:
            var_counts[lit[0]] = var_counts.get(lit[0], 0) + 1
        for idx, lit in enumerate(cur.atom_literals):
            w_id = vocab_to_id.get(lit[4], -1)
            if w_id <= 0:
                continue
            ent_has = np.any(toks_tr == w_id, axis=1).mean()
            # Drop vacuous literal if variable still has >=1 literal OR is not an FK bridge
            if ent_has >= max_support_frac and (var_counts[lit[0]] > 1 or lit[0] not in linked_vars):
                cur = _drop_literal_from_clause(cur, idx)
                changed = True
                break
    return cur


def extract_and_evaluate_hard_rule(
    dataset: RelationalDataset,
    serialized: SerializedDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    tr_out: Dict[str, Any],
    te_out: Dict[str, Any],
    base_rule: Optional[ExtractedRule] = None,
    slot: int = 0,
    head_name: str = "subgroup_1",
    allow_aggregates: bool = True,
    top_k_witems: int = 12,
    val_idx: Optional[np.ndarray] = None,
    abstain_on_nonpositive_val: bool = True,
) -> ExtractedHardRule:
    """Extract the best executable hard Prolog rule (existential or conditional aggregate)
    using `train_idx` for candidate proposal, optional `val_idx` for backward pruning,
    candidate selection, and abstention, and strictly `test_idx` for out-of-sample scoring."""
    y_tr = serialized.y[train_idx].astype(np.float64)
    y_te = serialized.y[test_idx].astype(np.float64)
    y_va = serialized.y[val_idx].astype(np.float64) if val_idx is not None and len(val_idx) > 0 else None
    soft_te = te_out["memberships"][:, slot] >= 0.5
    use_val = y_va is not None and len(val_idx) >= 6 and len(np.unique(y_va)) > 1

    candidates: List[ExtractedHardRule] = []

    # 1. Candidate A: Existential Prolog rule from witness attention (tautology-stripped + val-pruned)
    if base_rule is not None and base_rule.clause is not None and base_rule.clause.atom_literals:
        clause = _strip_tautological_literals(base_rule.clause, serialized, train_idx)
        if use_val and val_idx is not None and len(clause.atom_literals) > 1:
            clause = prune_relational_clause(
                clause,
                serialized.vocab,
                serialized.token_ids[val_idx],
                serialized.entity_ids[val_idx],
                serialized.edge_matrix[val_idx],
                serialized.attention_mask[val_idx],
                y_va,
                min_improvement=-1e-4,
            )
            # Update base_rule.clause in place so downstream train-mask re-evaluation matches!
            base_rule.clause = clause

        ex_tr_mask = evaluate_relational_clause(
            clause,
            serialized.vocab,
            serialized.token_ids[train_idx],
            serialized.entity_ids[train_idx],
            serialized.edge_matrix[train_idx],
            serialized.attention_mask[train_idx],
        )
        ex_te_mask = evaluate_relational_clause(
            clause,
            serialized.vocab,
            serialized.token_ids[test_idx],
            serialized.entity_ids[test_idx],
            serialized.edge_matrix[test_idx],
            serialized.attention_mask[test_idx],
        )
        ex_va_w = 0.0
        if use_val and val_idx is not None:
            ex_va_mask = evaluate_relational_clause(
                clause,
                serialized.vocab,
                serialized.token_ids[val_idx],
                serialized.entity_ids[val_idx],
                serialized.edge_matrix[val_idx],
                serialized.attention_mask[val_idx],
            )
            ex_va_w = float(wracc(y_va, ex_va_mask.astype(np.float64))) if ex_va_mask.sum() >= 2 else -1.0

        candidates.append(
            ExtractedHardRule(
                rule_type="existential",
                prolog=clause.format_prolog(head_name=head_name),
                rule_len=len(clause.atom_literals),
                train_wracc=float(wracc(y_tr, ex_tr_mask.astype(np.float64))),
                test_wracc=float(wracc(y_te, ex_te_mask.astype(np.float64))),
                test_coverage=float(ex_te_mask.mean()),
                soft_hard_fidelity=float(np.mean(ex_te_mask == soft_te)),
                witems=[lit[4] for lit in clause.atom_literals],
                test_mask=ex_te_mask,
                val_wracc=ex_va_w,
            )
        )

    # 2. Candidate B: Conditional COUNT and quantitative Conditional AVG rules
    if allow_aggregates:
        pos_tr_sel = tr_out["memberships"][:, slot] >= 0.5
        if pos_tr_sel.sum() < 3:
            pos_tr_sel = y_tr > 0.5
        attn_pos = (
            tr_out["rollout_attn"][pos_tr_sel, slot, :]
            if "rollout_attn" in tr_out
            else tr_out["cross_attn"][pos_tr_sel, slot, :]
        )
        toks_pos = serialized.token_ids[train_idx][pos_tr_sel]
        mask_pos = serialized.attention_mask[train_idx][pos_tr_sel]

        witem_scores: Dict[str, float] = {}
        for row_toks, row_attn, row_m in zip(toks_pos, attn_pos, mask_pos):
            for tid, a, valid in zip(row_toks, row_attn, row_m):
                if not valid or int(tid) == 0:
                    continue
                tid_i = int(tid)
                if 0 < tid_i < len(serialized.vocab):
                    wname = serialized.vocab[tid_i]
                    witem_scores[wname] = witem_scores.get(wname, 0.0) + float(a)

        top_witems = [w for w, _ in sorted(witem_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k_witems]]
        by_table: Dict[str, List[Tuple[str, str]]] = {}
        for w in top_witems:
            parsed = _parse_witem(w)
            if parsed is not None:
                tname, col, val = parsed
                by_table.setdefault(tname, []).append((col, val))

        target_table = dataset.schema.target_table
        target_df = dataset.tables[target_table]
        target_pk = dataset.schema.tables[target_table].primary_key
        n_total = len(target_df)
        id_to_row = {v: i for i, v in enumerate(target_df[target_pk].values)}

        best_cnt_cand: Optional[ExtractedHardRule] = None
        best_avg_cand: Optional[ExtractedHardRule] = None

        for fk in dataset.schema.foreign_keys:
            if fk.parent_table == target_table:
                cname, cfk = fk.child_table, fk.child_col
            elif fk.child_table == target_table:
                cname, cfk = fk.parent_table, fk.parent_col
            else:
                continue
            if cname not in by_table:
                continue

            cdf = dataset.tables[cname]
            cspec = dataset.schema.tables[cname]
            parent_idx = cdf[cfk].map(id_to_row).to_numpy()
            valid_fk = pd.notna(parent_idx)
            cdf_v = cdf.loc[valid_fk].reset_index(drop=True)
            pidx = parent_idx[valid_fk].astype(np.int64)

            cat_lits = [
                (c, v)
                for (c, v) in by_table[cname]
                if c in cdf_v.columns and not pd.api.types.is_numeric_dtype(cdf_v[c])
            ][:6]
            # Strictly quantitative continuous columns only (blocks atomtype / ID codes!)
            num_cols = [
                c
                for c in cspec.feature_columns
                if c in cdf_v.columns and is_quantitative_numeric_column(c, cdf_v[c])
            ]

            cond_candidates: List[List[Tuple[str, str]]] = [[lit] for lit in cat_lits]
            for i in range(len(cat_lits)):
                for j in range(i + 1, len(cat_lits)):
                    if cat_lits[i][0] != cat_lits[j][0]:
                        cond_candidates.append([cat_lits[i], cat_lits[j]])

            for cond_lits in cond_candidates:
                cmask = _eval_child_condition(cdf_v, cond_lits)
                if cmask.sum() < 5:
                    continue
                cnt = np.bincount(pidx[cmask], minlength=n_total)
                cnt_tr = cnt[train_idx]
                cnt_te = cnt[test_idx]
                cnt_va = cnt[val_idx] if use_val and val_idx is not None else None
                w_list = [f"{cname}__{c}__{v}" for c, v in cond_lits]

                # 2a. Conditional COUNT thresholds (fit strictly on train_idx)
                for thr in np.unique(cnt_tr):
                    if thr < 2:
                        continue
                    m_tr = cnt_tr >= thr
                    if m_tr.sum() < 5 or m_tr.sum() > len(train_idx) - 5:
                        continue
                    sc_tr = float(wracc(y_tr, m_tr.astype(np.float64)))
                    sc_va = 0.0
                    if use_val and cnt_va is not None:
                        m_va = cnt_va >= thr
                        sc_va = float(wracc(y_va, m_va.astype(np.float64))) if m_va.sum() >= 2 else -1.0
                    key_cur = sc_va if use_val else sc_tr
                    key_best = (
                        (best_cnt_cand.val_wracc if use_val else best_cnt_cand.train_wracc)
                        if best_cnt_cand is not None
                        else -1e9
                    )
                    if key_cur > key_best + 1e-4 or (
                        abs(key_cur - key_best) <= 1e-4
                        and best_cnt_cand is not None
                        and sc_tr > best_cnt_cand.train_wracc + 1e-4
                    ):
                        m_te = cnt_te >= thr
                        best_cnt_cand = ExtractedHardRule(
                            rule_type="cond_count",
                            prolog=_format_count_prolog(head_name, cname, cond_lits, int(thr), ">="),
                            rule_len=len(cond_lits) + 1,
                            train_wracc=sc_tr,
                            test_wracc=float(wracc(y_te, m_te.astype(np.float64))),
                            test_coverage=float(m_te.mean()),
                            soft_hard_fidelity=float(np.mean(m_te == soft_te)),
                            witems=w_list,
                            test_mask=m_te,
                            val_wracc=sc_va,
                        )

                # 2b. Conditional AVG thresholds (strictly quantitative + multi-row averaging)
                for ncol in num_cols:
                    nvals = pd.to_numeric(cdf_v[ncol], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                    sums = np.bincount(pidx[cmask], weights=nvals[cmask], minlength=n_total)
                    avg = np.where(cnt > 0, sums / np.maximum(cnt, 1.0), np.nan)
                    avg_tr = avg[train_idx]
                    avg_te = avg[test_idx]
                    avg_va = avg[val_idx] if use_val and val_idx is not None else None
                    fin = avg_tr[np.isfinite(avg_tr)]
                    if len(fin) < 8 or np.std(fin) < 1e-6:
                        continue
                    # Distinguish genuine multi-row conditional AVG from 1-to-1 numeric literal
                    is_multi_row = float((cnt_tr[np.isfinite(avg_tr)] >= 2).mean()) >= 0.15
                    thrs = np.unique(np.quantile(fin, np.linspace(0.1, 0.9, 17)))
                    for thr in thrs:
                        for op in (">=", "<="):
                            m_tr = np.isfinite(avg_tr) & (avg_tr >= thr if op == ">=" else avg_tr <= thr)
                            if m_tr.sum() < 5 or m_tr.sum() > len(train_idx) - 5:
                                continue
                            sc_tr = float(wracc(y_tr, m_tr.astype(np.float64)))
                            sc_va = 0.0
                            if use_val and avg_va is not None:
                                m_va = np.isfinite(avg_va) & (avg_va >= thr if op == ">=" else avg_va <= thr)
                                sc_va = float(wracc(y_va, m_va.astype(np.float64))) if m_va.sum() >= 2 else -1.0
                            key_cur = sc_va if use_val else sc_tr
                            key_best = (
                                (best_avg_cand.val_wracc if use_val else best_avg_cand.train_wracc)
                                if best_avg_cand is not None
                                else -1e9
                            )
                            if key_cur > key_best + 1e-4 or (
                                abs(key_cur - key_best) <= 1e-4
                                and best_avg_cand is not None
                                and sc_tr > best_avg_cand.train_wracc + 1e-4
                            ):
                                m_te = np.isfinite(avg_te) & (avg_te >= thr if op == ">=" else avg_te <= thr)
                                r_type = "cond_avg" if is_multi_row else "numeric_literal"
                                p_str = (
                                    _format_avg_prolog(head_name, cname, cond_lits, ncol, float(thr), op)
                                    if is_multi_row
                                    else _format_numeric_literal_prolog(head_name, cname, cond_lits, ncol, float(thr), op)
                                )
                                best_avg_cand = ExtractedHardRule(
                                    rule_type=r_type,
                                    prolog=p_str,
                                    rule_len=len(cond_lits) + 1,
                                    train_wracc=sc_tr,
                                    test_wracc=float(wracc(y_te, m_te.astype(np.float64))),
                                    test_coverage=float(m_te.mean()),
                                    soft_hard_fidelity=float(np.mean(m_te == soft_te)),
                                    witems=w_list + [f"{cname}__{ncol}"],
                                    test_mask=m_te,
                                    val_wracc=sc_va,
                                )

        if best_cnt_cand is not None:
            candidates.append(best_cnt_cand)
        if best_avg_cand is not None:
            candidates.append(best_avg_cand)

    empty_rule = ExtractedHardRule(
        rule_type="empty",
        prolog=f"{head_name}(X) :- false.",
        rule_len=0,
        train_wracc=0.0,
        test_wracc=0.0,
        test_coverage=0.0,
        soft_hard_fidelity=float(np.mean(~soft_te)),
        witems=[],
        test_mask=np.zeros(len(test_idx), dtype=bool),
        val_wracc=0.0,
    )
    if not candidates:
        return empty_rule

    # Select winning candidate strictly by validation WRAcc (when available), else training WRAcc
    if use_val:
        candidates.sort(key=lambda r: (round(r.val_wracc, 4), r.train_wracc, -r.rule_len), reverse=True)
        winner = candidates[0]
        if abstain_on_nonpositive_val and winner.val_wracc <= 0.0:
            return empty_rule
        return winner

    candidates.sort(key=lambda r: (round(r.train_wracc, 4), -r.rule_len), reverse=True)
    return candidates[0]
