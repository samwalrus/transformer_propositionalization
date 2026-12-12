"""Executable conditional-aggregate Prolog rule extraction for Hybrid RelSQ models.

Closes Limitation #2 cleanly: given a trained RelSQ-Hybrid model (or any RelSQ model),
extracts and evaluates *actual hard symbolic Prolog rules* — both pure existential
clauses (`subgroup_k(X) :- ...`) AND conditional aggregate clauses:
  - Conditional COUNT:
      `subgroup_k(X) :- aggregate_all(count, (has_T(X, E), T_col(E, val), ...), C), C >= tau.`
  - Conditional AVG:
      `subgroup_k(X) :- findall(V, (has_T(X, E), T_col(E, val), T_num(E, V)), L), avg_list(L, Avg), Avg >= tau.`

Candidate predicates are restricted strictly to the model's top-attended atomic witems
on training positives (keeping extraction faithful to the learned attention), and all
thresholds are selected strictly on `train_idx` and evaluated out-of-sample on `test_idx`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import SerializedDataset
from sqrt_sd.metrics.subgroup import wracc
from sqrt_sd.models.rule_extraction import ExtractedRule, evaluate_relational_clause


@dataclass
class ExtractedHardRule:
    """An executable hard symbolic Prolog rule (existential, conditional COUNT, or conditional AVG)."""

    rule_type: str  # "existential" | "cond_count" | "cond_avg"
    prolog: str
    rule_len: int
    train_wracc: float
    test_wracc: float
    test_coverage: float
    soft_hard_fidelity: float
    witems: List[str]
    test_mask: np.ndarray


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
) -> ExtractedHardRule:
    """Extract the best executable hard Prolog rule (existential or conditional aggregate) on train_idx
    and evaluate it cleanly out-of-sample on test_idx."""
    y_tr = serialized.y[train_idx].astype(np.float64)
    y_te = serialized.y[test_idx].astype(np.float64)
    soft_te = (te_out["memberships"][:, slot] >= 0.5)

    # 1. Candidate A: Standard Skolem Existential Prolog rule from witness attention
    if base_rule is not None and base_rule.clause is not None:
        clause = base_rule.clause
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
        prolog_str = clause.format_prolog(head_name=head_name)
        rlen = len(clause.atom_literals)
        witems_ex = [lit[4] for lit in clause.atom_literals]
    else:
        ex_tr_mask = np.zeros(len(train_idx), dtype=bool)
        ex_te_mask = np.zeros(len(test_idx), dtype=bool)
        prolog_str = f"% <EMPTY>"
        rlen = 0
        witems_ex = []

    best_rule = ExtractedHardRule(
        rule_type="existential",
        prolog=prolog_str,
        rule_len=rlen,
        train_wracc=wracc(y_tr, ex_tr_mask.astype(np.float64)),
        test_wracc=wracc(y_te, ex_te_mask.astype(np.float64)),
        test_coverage=float(ex_te_mask.mean()),
        soft_hard_fidelity=float(np.mean(ex_te_mask == soft_te)),
        witems=witems_ex,
        test_mask=ex_te_mask,
    )

    if not allow_aggregates:
        return best_rule

    # 2. Candidate B: Conditional COUNT and Conditional AVG rules built strictly from
    # the model's top-attended atomic witems on training positives!
    pos_tr_sel = tr_out["memberships"][:, slot] >= 0.5
    if pos_tr_sel.sum() < 3:
        pos_tr_sel = y_tr > 0.5
    attn_pos = tr_out["rollout_attn"][pos_tr_sel, slot, :] if "rollout_attn" in tr_out else tr_out["cross_attn"][pos_tr_sel, slot, :]
    toks_pos = serialized.token_ids[train_idx][pos_tr_sel]
    mask_pos = serialized.attention_mask[train_idx][pos_tr_sel]

    # Rank atomic witems by mean attention mass on model-activating training instances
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

        # Restrict categorical conditions strictly to top-attended witems of child table `cname`
        cat_lits = [
            (c, v)
            for (c, v) in by_table[cname]
            if c in cdf_v.columns and not pd.api.types.is_numeric_dtype(cdf_v[c])
        ][:6]
        num_cols = [c for c in cspec.feature_columns if c in cdf_v.columns and pd.api.types.is_numeric_dtype(cdf_v[c])]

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
            w_list = [f"{cname}__{c}__{v}" for c, v in cond_lits]

            # 2a. Conditional COUNT thresholds (strictly fit on train_idx)
            uniq_c = np.unique(cnt_tr)
            for thr in uniq_c:
                if thr < 2:  # thr=1 is just existential!
                    continue
                m_tr = cnt_tr >= thr
                if m_tr.sum() < 5 or m_tr.sum() > len(train_idx) - 5:
                    continue
                sc_tr = wracc(y_tr, m_tr.astype(np.float64))
                if sc_tr > best_rule.train_wracc + 1e-4:
                    m_te = cnt_te >= thr
                    best_rule = ExtractedHardRule(
                        rule_type="cond_count",
                        prolog=_format_count_prolog(head_name, cname, cond_lits, int(thr), ">="),
                        rule_len=len(cond_lits) + 1,
                        train_wracc=sc_tr,
                        test_wracc=wracc(y_te, m_te.astype(np.float64)),
                        test_coverage=float(m_te.mean()),
                        soft_hard_fidelity=float(np.mean(m_te == soft_te)),
                        witems=w_list,
                        test_mask=m_te,
                    )

            # 2b. Conditional AVG thresholds over numeric columns of `cname` (strictly fit on train_idx)
            for ncol in num_cols:
                nvals = pd.to_numeric(cdf_v[ncol], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                sums = np.bincount(pidx[cmask], weights=nvals[cmask], minlength=n_total)
                avg = np.where(cnt > 0, sums / np.maximum(cnt, 1.0), np.nan)
                avg_tr = avg[train_idx]
                avg_te = avg[test_idx]
                fin = avg_tr[np.isfinite(avg_tr)]
                if len(fin) < 8 or np.std(fin) < 1e-6:
                    continue
                thrs = np.unique(np.quantile(fin, np.linspace(0.1, 0.9, 17)))
                for thr in thrs:
                    for op in (">=", "<="):
                        m_tr = np.isfinite(avg_tr) & (avg_tr >= thr if op == ">=" else avg_tr <= thr)
                        if m_tr.sum() < 5 or m_tr.sum() > len(train_idx) - 5:
                            continue
                        sc_tr = wracc(y_tr, m_tr.astype(np.float64))
                        if sc_tr > best_rule.train_wracc + 1e-4:
                            m_te = np.isfinite(avg_te) & (avg_te >= thr if op == ">=" else avg_te <= thr)
                            best_rule = ExtractedHardRule(
                                rule_type="cond_avg",
                                prolog=_format_avg_prolog(head_name, cname, cond_lits, ncol, float(thr), op),
                                rule_len=len(cond_lits) + 1,
                                train_wracc=sc_tr,
                                test_wracc=wracc(y_te, m_te.astype(np.float64)),
                                test_coverage=float(m_te.mean()),
                                soft_hard_fidelity=float(np.mean(m_te == soft_te)),
                                witems=w_list + [f"{cname}__{ncol}"],
                                test_mask=m_te,
                            )

    return best_rule
