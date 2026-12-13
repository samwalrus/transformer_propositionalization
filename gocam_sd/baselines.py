"""GSEA (Subramanian 2005), Flat-GO SEGS, and SEGS INTERACT (STRING v12.0 PPI) baselines."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import stats
from sklearn.model_selection import GroupKFold

from gocam_sd.pruning import wracc


def _fisher_or_ci(a: int, b: int, c: int, d: int) -> Tuple[float, Tuple[float, float], float]:
    """Two-sided Fisher exact test + Haldane-Anscombe 95% CI for 2x2 table [[a, b], [c, d]]."""
    if (a + b) == 0 or (c + d) == 0:
        return 1.0, (1.0, 1.0), 1.0
    or_v, p_v = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    log_or = np.log((aa * dd) / (bb * cc))
    se = np.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ci = (round(float(np.exp(log_or - 1.96 * se)), 3), round(float(np.exp(log_or + 1.96 * se)), 3))
    return round(float(or_v), 3), ci, float(f"{p_v:.4g}")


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
    n_perm: int = 300,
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
) -> Tuple[Dict[str, Any], Optional[np.ndarray], Dict[str, np.ndarray]]:
    """Run ontology-closed Flat-GO SEGS (1- and 2-term conjunctions) + model-grouped 5-fold CV.

    Returns `(summary_dict, top_flat_go_mask, all_flat_masks_dict)`.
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
        return (
            {
                "n_terms": 0,
                "top_terms": [],
                "model_grouped_cv_wracc": 0.0,
                "model_grouped_cv_sd": 0.0,
                "oof_wracc": 0.0,
                "oof_or": 1.0,
                "oof_ci95": [1.0, 1.0],
                "oof_p": 1.0,
            },
            None,
            {},
        )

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
        or_v, ci_v, p_v = _fisher_or_ci(a, b, c, d)
        top_terms.append(
            {
                "term": valid_names[int(idx)],
                "n_covered": int(m.sum()),
                "precision": round(float(y[m].mean()), 4),
                "wracc": round(float(w_all[int(idx)]), 4),
                "or": or_v,
                "ci95": list(ci_v),
                "fisher_p": p_v,
            }
        )
    top_mask = masks[int(order[0])]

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
    oof_or, oof_ci, oof_p = _fisher_or_ci(a, b, c, d)

    all_flat_masks = {nm: m for nm, m in zip(valid_names, masks)}
    return (
        {
            "n_terms": len(valid_names),
            "top_terms": top_terms,
            "model_grouped_cv_wracc": round(float(np.mean(fold_ws)), 4),
            "model_grouped_cv_sd": round(float(np.std(fold_ws, ddof=1)), 4) if len(fold_ws) > 1 else 0.0,
            "oof_wracc": round(wracc(oof_mask, y), 4),
            "oof_or": oof_or,
            "oof_ci95": list(oof_ci),
            "oof_p": oof_p,
        },
        top_mask,
        all_flat_masks,
    )


def compute_flat_go_sample_perm_p(
    all_flat_masks: Dict[str, np.ndarray],
    groups: np.ndarray,
    obs_oof_wracc: float,
    X_full: np.ndarray,
    sample_labels: np.ndarray,
    direction: str,
    pair_ids: Optional[np.ndarray],
    gocam_row_indices: np.ndarray,
    top_pct: float = 0.15,
    n_perm: int = 200,
    seed: int = 42,
) -> float:
    """Design-respecting sample-label permutation p-value for Flat-GO SEGS OOF WRAcc."""
    from gocam_sd.datasets import compute_fast_t_only

    if not all_flat_masks:
        return 1.0
    masks = list(all_flat_masks.values())
    M = np.vstack([m.astype(np.float64) for m in masks])
    n_gc = len(gocam_row_indices)
    splits = list(GroupKFold(n_splits=5).split(np.zeros(n_gc), np.zeros(n_gc), groups))

    pair_diff = None
    n_pairs = 0
    if pair_ids is not None:
        uniq = np.unique(pair_ids)
        diffs = []
        for u in uniq:
            i1 = np.where((pair_ids == u) & (sample_labels == 1))[0]
            i0 = np.where((pair_ids == u) & (sample_labels == 0))[0]
            if len(i1) > 0 and len(i0) > 0:
                diffs.append(np.mean(X_full[:, i1], axis=1) - np.mean(X_full[:, i0], axis=1))
        pair_diff = np.column_stack(diffs)
        n_pairs = pair_diff.shape[1]

    rng = np.random.default_rng(seed)
    null_oofs = np.zeros(n_perm, dtype=np.float64)
    for b in range(n_perm):
        if pair_diff is not None:
            signs = rng.choice(np.array([-1.0, 1.0]), size=n_pairs)
            if np.all(signs > 0):
                signs[0] = -1.0
            _, y_full_b = compute_fast_t_only(
                X_full, sample_labels, direction=direction, top_pct=top_pct,
                pair_diff_matrix=pair_diff, pair_signs=signs,
            )
        else:
            lbl_b = rng.permutation(sample_labels)
            _, y_full_b = compute_fast_t_only(X_full, lbl_b, direction=direction, top_pct=top_pct)
        y_b = y_full_b[gocam_row_indices]
        oof_m = np.zeros(n_gc, dtype=bool)
        for tr_idx, te_idx in splits:
            yc_tr = y_b[tr_idx].astype(np.float64) - float(y_b[tr_idx].mean())
            bi = int(np.argmax((M[:, tr_idx] @ yc_tr) / len(tr_idx)))
            oof_m[te_idx] = masks[bi][te_idx]
        null_oofs[b] = wracc(oof_m, y_b)
    return round(float((np.sum(null_oofs >= obs_oof_wracc) + 1) / (n_perm + 1)), 4)


def run_segs_interact_string(
    genes: Sequence[str],
    y: np.ndarray,
    string_ppi: Dict[str, Set[str]],
    go_archive: Any,
    groups: np.ndarray,
    n_splits: int = 5,
    max_terms: int = 400,
) -> Dict[str, Any]:
    """SEGS INTERACT(X, Y) ^ GO_term(Y) baseline over undirected high-confidence STRING v12.0 PPI.

    Evaluates generic PPI neighbor rules `has_string_partner_with(GO_term)` on the EXACT same
    gene universe and model-grouped CV splits as GO-CAM causal-partner rules, testing whether
    GO-CAM's directed causal semantics add value beyond undirected PPI neighborhoods.
    """
    if not string_ppi:
        return {"status": "no_string_ppi", "n_features": 0}

    n = len(genes)
    # Build neighbor-closed GO terms: gene g has a STRING partner annotated with GO term T
    # To keep runtime fast (~0.2s), restrict GO terms to ontology-closed terms with 20..2500 human genes
    all_partners: Set[str] = set()
    gene_neighbors: List[Set[str]] = []
    n_with_ppi = 0
    for g in genes:
        nbrs = string_ppi.get(g, set())
        gene_neighbors.append(nbrs)
        if nbrs:
            n_with_ppi += 1
            all_partners.update(nbrs)

    # Precompute ancestor sets for all partner genes
    term_to_partners: Dict[str, Set[str]] = {}
    for p in all_partners:
        for direct in go_archive.gene_to_direct_go.get(p, ()):
            for anc in go_archive.ancestors(direct):
                s = term_to_partners.get(anc)
                if s is None:
                    term_to_partners[anc] = {p}
                else:
                    s.add(p)

    # Filter informative partner GO terms (excluding ultra-broad root terms > 4000 partners)
    cand_tids = [
        (tid, ps)
        for tid, ps in term_to_partners.items()
        if 15 <= len(ps) <= 3500
    ]
    # Keep top `max_terms` most specific/balanced terms if huge
    cand_tids.sort(key=lambda kv: (abs(len(kv[1]) - 300), kv[0]))
    cand_tids = cand_tids[:max_terms]

    masks: List[np.ndarray] = []
    names: List[str] = []
    min_sup = max(15, int(0.015 * n))
    max_sup = int(0.85 * n)
    for tid, pset in cand_tids:
        m = np.array([bool(nbrs & pset) for nbrs in gene_neighbors], dtype=bool)
        s = int(m.sum())
        if min_sup <= s <= max_sup:
            masks.append(m)
            nm = go_archive.term_names.get(tid, tid)
            names.append(f"INTERACT_STRING({tid}: {nm})")

    if not masks:
        return {"n_features": 0, "ppi_coverage_pct": round(100.0 * n_with_ppi / max(1, n), 1)}

    M = np.vstack([m.astype(np.float64) for m in masks])
    yc = y.astype(np.float64) - float(y.mean())
    w_all = (M @ yc) / n
    best_full = int(np.argmax(w_all))

    gkf = GroupKFold(n_splits=n_splits)
    oof_mask = np.zeros(n, dtype=bool)
    fold_ws: List[float] = []
    for tr_idx, te_idx in gkf.split(np.zeros(n), y, groups):
        y_tr = y[tr_idx]
        yc_tr = y_tr.astype(np.float64) - float(y_tr.mean())
        w_tr = (M[:, tr_idx] @ yc_tr) / len(tr_idx)
        bi = int(np.argmax(w_tr))
        te_m = masks[bi][te_idx]
        oof_mask[te_idx] = te_m
        fold_ws.append(wracc(te_m, y[te_idx]))

    a = int(np.sum(oof_mask & (y == 1)))
    b = int(np.sum(oof_mask & (y == 0)))
    c = int(np.sum((~oof_mask) & (y == 1)))
    d = int(np.sum((~oof_mask) & (y == 0)))
    oof_or, oof_ci, oof_p = _fisher_or_ci(a, b, c, d)

    return {
        "n_features": len(names),
        "ppi_coverage_pct": round(100.0 * n_with_ppi / max(1, n), 1),
        "top_rule": names[best_full],
        "top_wracc": round(float(w_all[best_full]), 4),
        "model_grouped_cv_wracc": round(float(np.mean(fold_ws)), 4),
        "model_grouped_cv_sd": round(float(np.std(fold_ws, ddof=1)), 4) if len(fold_ws) > 1 else 0.0,
        "oof_wracc": round(wracc(oof_mask, y), 4),
        "oof_or": oof_or,
        "oof_ci95": list(oof_ci),
        "oof_p": oof_p,
    }
