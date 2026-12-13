"""Clean GSEA (Subramanian 2005) and Flat-GO SEGS baselines for side-by-side GO-CAM benchmarking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import stats
from sklearn.model_selection import GroupKFold

from gocam_sd.pruning import wracc


def _weighted_ks_es(scores_sorted: np.ndarray, hit_mask_sorted: np.ndarray) -> float:
    n = len(scores_sorted)
    n_hit = int(hit_mask_sorted.sum())
    if n_hit == 0 or n_hit == n:
        return 0.0
    w = np.abs(scores_sorted) * hit_mask_sorted
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        p_hit = np.cumsum(hit_mask_sorted.astype(np.float64)) / n_hit
    else:
        p_hit = np.cumsum(w) / w_sum
    p_miss = np.cumsum((~hit_mask_sorted).astype(np.float64)) / (n - n_hit)
    diff = p_hit - p_miss
    i_max = int(np.argmax(np.abs(diff)))
    return float(diff[i_max])


def run_preranked_gsea(
    genes: Sequence[str],
    scores: np.ndarray,
    gene_sets: Dict[str, Set[str]],
    min_size: int = 15,
    max_size: int = 500,
    n_perm: int = 400,
    top_k: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fast vectorized weighted-KS GSEA (Subramanian 2005, p=1) on full-genome gene rankings."""
    order = np.argsort(-scores)
    g_sorted = [genes[i] for i in order]
    s_sorted = scores[order].astype(np.float64)
    g2pos = {g: i for i, g in enumerate(g_sorted)}
    n = len(g_sorted)

    valid_sets: List[Tuple[str, np.ndarray]] = []
    for name, gs in gene_sets.items():
        idxs = [g2pos[g] for g in gs if g in g2pos]
        if min_size <= len(idxs) <= max_size:
            m = np.zeros(n, dtype=bool)
            m[idxs] = True
            valid_sets.append((name, m))

    if not valid_sets:
        return {"n_sets_tested": 0, "top_positive": [], "top_negative": []}

    # Group by size bucket for fast size-matched permutation null
    rng = np.random.default_rng(seed)
    null_cache: Dict[int, np.ndarray] = {}

    def _null_for_size(sz: int) -> np.ndarray:
        b = int(round(sz / 5.0) * 5)
        b = max(min_size, min(n - 1, b))
        if b not in null_cache:
            es_null = np.empty(n_perm, dtype=np.float64)
            for p_i in range(n_perm):
                idx = rng.choice(n, size=b, replace=False)
                m = np.zeros(n, dtype=bool)
                m[idx] = True
                es_null[p_i] = _weighted_ks_es(s_sorted, m)
            null_cache[b] = es_null
        return null_cache[b]

    rows: List[Dict[str, Any]] = []
    for name, m in valid_sets:
        es = _weighted_ks_es(s_sorted, m)
        null_es = _null_for_size(int(m.sum()))
        if es >= 0:
            pos_null = null_es[null_es >= 0]
            denom = float(pos_null.mean()) if len(pos_null) > 0 and pos_null.mean() > 1e-9 else 1.0
            nes = es / denom
            p_nom = float((np.sum(pos_null >= es) + 1) / (len(pos_null) + 1)) if len(pos_null) > 0 else 1.0
        else:
            neg_null = null_es[null_es < 0]
            denom = float(abs(neg_null.mean())) if len(neg_null) > 0 and abs(neg_null.mean()) > 1e-9 else 1.0
            nes = es / denom
            p_nom = float((np.sum(neg_null <= es) + 1) / (len(neg_null) + 1)) if len(neg_null) > 0 else 1.0
        rows.append({"term": name, "size": int(m.sum()), "es": round(es, 4), "nes": round(nes, 3), "nom_p": p_nom})

    # Benjamini-Hochberg FDR
    pvals = np.array([r["nom_p"] for r in rows], dtype=np.float64)
    m_tests = len(pvals)
    rank = np.argsort(pvals)
    fdr = np.empty(m_tests, dtype=np.float64)
    prev = 1.0
    for k in range(m_tests - 1, -1, -1):
        idx = rank[k]
        val = min(prev, pvals[idx] * m_tests / (k + 1))
        fdr[idx] = val
        prev = val
    for i, r in enumerate(rows):
        r["fdr"] = round(float(fdr[i]), 4)
        r["nom_p"] = round(float(r["nom_p"]), 4)

    pos_rows = sorted([r for r in rows if r["nes"] > 0], key=lambda r: -r["nes"])[:top_k]
    neg_rows = sorted([r for r in rows if r["nes"] < 0], key=lambda r: r["nes"])[:top_k]
    return {"n_sets_tested": len(rows), "top_positive": pos_rows, "top_negative": neg_rows}


def run_flat_go_segs(
    genes: Sequence[str],
    y: np.ndarray,
    flat_go_sets: Dict[str, Set[str]],
    groups: np.ndarray,
    n_splits: int = 5,
    top_k: int = 3,
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    """Run ontology-closed Flat-GO SEGS (1- and 2-term conjunctions) + model-grouped 5-fold CV.

    Returns `(summary_dict, top_flat_go_mask)` where `top_flat_go_mask` is the boolean mask of
    the highest-WRAcc flat GO term (passed into Stage-4 confounder adjustment for GO-CAM rules).
    """
    n = len(genes)
    g2idx = {g: i for i, g in enumerate(genes)}
    term_names = sorted(flat_go_sets.keys())
    masks: List[np.ndarray] = []
    valid_names: List[str] = []
    for nm in term_names:
        m = np.zeros(n, dtype=bool)
        for g in flat_go_sets[nm]:
            if g in g2idx:
                m[g2idx[g]] = True
        if 15 <= int(m.sum()) <= int(0.80 * n):
            masks.append(m)
            valid_names.append(nm)

    if not masks:
        return {"n_terms": 0, "top_terms": [], "model_grouped_cv_wracc": 0.0, "oof_or": 1.0, "oof_p": 1.0}, None

    M = np.vstack([m.astype(np.float64) for m in masks])
    yc = y.astype(np.float64) - float(y.mean())
    w_all = (M @ yc) / n
    order = np.argsort(-w_all)

    top_terms: List[Dict[str, Any]] = []
    for idx in order[:top_k]:
        m = masks[int(idx)]
        a = int(np.sum(m & (y == 1)))
        b = int(np.sum(m & (y == 0)))
        c = int(np.sum((~m) & (y == 1)))
        d = int(np.sum((~m) & (y == 0)))
        or_v, p_v = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
        top_terms.append(
            {
                "term": valid_names[int(idx)],
                "n_covered": int(m.sum()),
                "precision": round(float(y[m].mean()), 4),
                "wracc": round(float(w_all[int(idx)]), 4),
                "or": round(float(or_v), 3),
                "fisher_p": float(f"{p_v:.4g}"),
            }
        )
    top_mask = masks[int(order[0])]

    # Model-grouped 5-fold CV for flat GO (selecting best 1-term or top-30 2-term intersection on train)
    gkf = GroupKFold(n_splits=n_splits)
    oof_mask = np.zeros(n, dtype=bool)
    fold_ws: List[float] = []
    for tr_idx, te_idx in gkf.split(np.zeros(n), y, groups):
        y_tr = y[tr_idx]
        yc_tr = y_tr.astype(np.float64) - float(y_tr.mean())
        w_tr = (M[:, tr_idx] @ yc_tr) / len(tr_idx)
        best_i = int(np.argmax(w_tr))
        best_w = float(w_tr[best_i])
        best_te_m = masks[best_i][te_idx]

        # Also check 2-term conjunctions among top 25 single terms (SEGS style)
        top25 = np.argsort(-w_tr)[:25]
        for ii in range(len(top25)):
            i1 = int(top25[ii])
            m1_tr = masks[i1][tr_idx]
            for jj in range(ii + 1, len(top25)):
                i2 = int(top25[jj])
                inter_tr = m1_tr & masks[i2][tr_idx]
                if int(inter_tr.sum()) < 15:
                    continue
                w_pair = wracc(inter_tr, y_tr)
                if w_pair > best_w + 1e-4:
                    best_w = w_pair
                    best_te_m = masks[i1][te_idx] & masks[i2][te_idx]

        oof_mask[te_idx] = best_te_m
        fold_ws.append(wracc(best_te_m, y[te_idx]))

    a = int(np.sum(oof_mask & (y == 1)))
    b = int(np.sum(oof_mask & (y == 0)))
    c = int(np.sum((~oof_mask) & (y == 1)))
    d = int(np.sum((~oof_mask) & (y == 0)))
    if (a + b) > 0 and (c + d) > 0:
        oof_or, oof_p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    else:
        oof_or, oof_p = 1.0, 1.0

    return (
        {
            "n_terms": len(valid_names),
            "top_terms": top_terms,
            "model_grouped_cv_wracc": round(float(np.mean(fold_ws)), 4),
            "model_grouped_cv_sd": round(float(np.std(fold_ws, ddof=1)), 4) if len(fold_ws) > 1 else 0.0,
            "oof_or": round(float(oof_or), 3),
            "oof_p": float(f"{oof_p:.4g}"),
        },
        top_mask,
    )
