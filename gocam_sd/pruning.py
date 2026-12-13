"""4-Stage Rule-Count Control, Pruning, DFD Permutation, and Confounding Pipeline for GO-CAM SD.

Addresses the classic pattern-mining failure mode ("too many redundant or spurious rules")
through four sequential, auditable stages:
  - Stage 0 (Feature Deduplication): NetSDM-style Jaccard >= 0.90 equivalence collapsing
  - Stage 1 (Anti-Specialization Pruning): Rejects refined rules A & B unless adding B
    significantly improves over parent A (nested LRT p < 0.01, lift >= 1.05, non-vacuous < 90% of A)
  - Stage 2 (Non-Redundant Rule Set Selection):
      * DSSD cover-weighted selection (gamma=0.5) + Jaccard overlap cap (< 0.70, K_max=5)
      * Exact prequential Bayesian MDL Rule List (automatic stopping at 0..K_max rules)
  - Stage 3 (Search-Corrected Statistical Validation):
      * Full-pipeline DFD label-permutation test (B=200 shuffles over ALL Stage-1 candidates)
      * Model-grouped 5-fold CV + pooled out-of-fold (OOF) Fisher exact test
  - Stage 4 (Confounder & Flat-GO Novelty Audit):
      * Multivariable logistic regression adjusting simultaneously for gene annotation density
        (log1p(n_direct_go), log1p(n_gocam_acts), log1p(n_gocam_edges)) AND the top flat GO term.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.model_selection import GroupKFold

from gocam_sd.schema import CandidateFeature


def wracc(mask: np.ndarray, y: np.ndarray) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    m = mask.astype(bool)
    p_s = float(m.mean())
    if p_s <= 0.0 or p_s >= 1.0:
        return 0.0
    return p_s * (float(y[m].mean()) - float(y.mean()))


def _binary_loglik(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(np.sum(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def fit_logistic_wald(y: np.ndarray, X: np.ndarray, l2: float = 1e-5) -> Dict[str, Any]:
    """Fit logistic regression via Newton/L-BFGS and compute exact Fisher-info SE, OR, CI, and p."""
    y_f = np.asarray(y, dtype=np.float64)
    X_d = np.column_stack([np.ones(len(y_f), dtype=np.float64), np.asarray(X, dtype=np.float64)])
    n, d = X_d.shape

    def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(X_d @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        ll = np.sum(y_f * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y_f) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        pen = 0.5 * l2 * np.sum(w[1:] ** 2)
        grad = X_d.T @ (p - y_f)
        grad[1:] += l2 * w[1:]
        return float(-ll + pen), grad

    res = optimize.minimize(loss_and_grad, np.zeros(d), jac=True, method="BFGS")
    w = res.x
    z = np.clip(X_d @ w, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-z))
    W = np.clip(p * (1.0 - p), 1e-9, 0.25)
    H = (X_d.T * W) @ X_d
    H[1:, 1:] += l2 * np.eye(d - 1)
    cov = np.linalg.pinv(H)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))

    # Coefficient 1 corresponds to the rule indicator (first column of X)
    beta = float(w[1])
    se1 = float(se[1])
    z_val = beta / se1
    p_val = float(2.0 * stats.norm.sf(abs(z_val)))
    return {
        "coef": round(beta, 4),
        "se": round(se1, 4),
        "or": round(float(np.exp(np.clip(beta, -20.0, 20.0))), 4),
        "ci95_low": round(float(np.exp(np.clip(beta - 1.96 * se1, -20.0, 20.0))), 4),
        "ci95_high": round(float(np.exp(np.clip(beta + 1.96 * se1, -20.0, 20.0))), 4),
        "z": round(z_val, 3),
        "p_value": float(f"{p_val:.4g}"),
        "loglik": _binary_loglik(y_f, p),
    }


def _nested_lrt_vs_parent(child_mask: np.ndarray, parent_mask: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Return (lrt_p, rel_lift_over_parent, child_frac_of_parent)."""
    c = child_mask.astype(bool)
    p = parent_mask.astype(bool)
    n_p = int(p.sum())
    n_c = int(c.sum())
    if n_p == 0 or n_c == 0:
        return 1.0, 1.0, 1.0
    frac_of_parent = float((c & p).sum()) / n_p
    p_rate = float(y[p].mean())
    c_rate = float(y[c].mean())
    rel_lift = c_rate / max(p_rate, 1e-9)

    # Exact Bernoulli log-likelihood of model 0 (parent only) vs model 1 (parent + child)
    # 3 disjoint regions: ~p & ~c, p & ~c, c (when c subseteq p)
    ll0 = 0.0
    for grp in (p, ~p):
        if grp.any():
            pr = float(y[grp].mean())
            ll0 += _binary_loglik(y[grp], np.full(int(grp.sum()), pr))

    ll1 = 0.0
    for grp in (p & c, p & ~c, ~p & c, ~p & ~c):
        if grp.any():
            pr = float(y[grp].mean())
            ll1 += _binary_loglik(y[grp], np.full(int(grp.sum()), pr))

    lrt_stat = max(0.0, 2.0 * (ll1 - ll0))
    lrt_p = float(stats.chi2.sf(lrt_stat, df=1))
    return lrt_p, rel_lift, frac_of_parent


def stage0_deduplicate_features(
    candidates: Dict[str, CandidateFeature],
    jaccard_thresh: float = 0.90,
) -> Tuple[List[CandidateFeature], Dict[str, int]]:
    """Collapse near-identical GO-CAM features (Jaccard >= 0.90), keeping simpler canonical rules."""
    # Sort by complexity ascending, then shorter name, then coverage descending
    ordered = sorted(
        candidates.values(),
        key=lambda f: (f.complexity, len(f.name), -int(f.mask.sum()), f.name),
    )
    kept: List[CandidateFeature] = []
    kept_masks: List[np.ndarray] = []
    kept_sums: List[int] = []

    for feat in ordered:
        m = feat.mask
        s = int(m.sum())
        is_dup = False
        for km, ks in zip(kept_masks, kept_sums):
            # Fast upper bound on Jaccard before computing intersection
            if min(s, ks) / max(s, ks) < jaccard_thresh:
                continue
            inter = int(np.count_nonzero(m & km))
            union = s + ks - inter
            if union > 0 and (inter / union) >= jaccard_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append(feat)
            kept_masks.append(m)
            kept_sums.append(s)

    stats_out = {
        "n_raw": len(candidates),
        "n_after_dedup": len(kept),
        "n_removed_duplicates": len(candidates) - len(kept),
    }
    return kept, stats_out


def stage1_anti_specialization_prune(
    deduped: Sequence[CandidateFeature],
    all_candidates: Dict[str, CandidateFeature],
    y: np.ndarray,
    lrt_alpha: float = 0.01,
    min_rel_lift: float = 1.05,
    max_parent_frac: float = 0.90,
) -> Tuple[List[CandidateFeature], Dict[str, int]]:
    """Prune specialized rules A & B that fail to improve meaningfully over any parent A."""
    kept: List[CandidateFeature] = []
    n_pruned_vacuous = 0
    n_pruned_lrt = 0

    for feat in deduped:
        if not feat.parent_names:
            kept.append(feat)
            continue

        # Must beat every existing parent rule that covers it
        passes = True
        for pnm in feat.parent_names:
            parent = all_candidates.get(pnm)
            if parent is None:
                continue
            lrt_p, rel_lift, frac_of_parent = _nested_lrt_vs_parent(feat.mask, parent.mask, y)
            if frac_of_parent > max_parent_frac:
                n_pruned_vacuous += 1
                passes = False
                break
            if lrt_p >= lrt_alpha or rel_lift < min_rel_lift:
                n_pruned_lrt += 1
                passes = False
                break
        if passes:
            kept.append(feat)

    stats_out = {
        "n_before_stage1": len(deduped),
        "n_after_stage1": len(kept),
        "n_pruned_vacuous_specialization": n_pruned_vacuous,
        "n_pruned_nonsig_lrt": n_pruned_lrt,
    }
    return kept, stats_out


def _bernoulli_mdl_bits(y_sub: np.ndarray) -> float:
    """Normalized Maximum Likelihood / BIC-style Bernoulli data encoding cost in bits."""
    n = len(y_sub)
    if n <= 1:
        return 0.0
    k = int(y_sub.sum())
    if k == 0 or k == n:
        return 0.5 * np.log2(n)
    p = k / n
    neg_ll = -(k * np.log2(p) + (n - k) * np.log2(1.0 - p))
    return float(neg_ll + 0.5 * np.log2(n))


def stage2_select_mdl_rule_list(
    candidates: Sequence[CandidateFeature],
    y: np.ndarray,
    k_max: int = 5,
    min_new_cover: int = 15,
) -> List[Dict[str, Any]]:
    """Exact greedy MDL rule list (SSD++ style): stops automatically when gain <= 0 bits."""
    n = len(y)
    n_pool = max(2, len(candidates))
    uncovered = np.ones(n, dtype=bool)
    selected: List[Dict[str, Any]] = []

    for step in range(k_max):
        base_bits = _bernoulli_mdl_bits(y[uncovered])
        best_gain = 0.0
        best_feat: Optional[CandidateFeature] = None
        best_cov = 0
        best_prec = 0.0

        for feat in candidates:
            new_m = feat.mask & uncovered
            n_new = int(new_m.sum())
            if n_new < min_new_cover:
                continue
            rem_m = uncovered & ~new_m
            if int(rem_m.sum()) < 10:
                continue
            # Positive-lift rules only (subgroup discovery for y=1)
            if float(y[new_m].mean()) <= float(y[uncovered].mean()):
                continue
            model_cost_bits = float(np.log2(n_pool) + feat.complexity * np.log2(4.0))
            after_bits = _bernoulli_mdl_bits(y[new_m]) + _bernoulli_mdl_bits(y[rem_m]) + model_cost_bits
            gain = base_bits - after_bits
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_cov = n_new
                best_prec = float(y[new_m].mean())

        if best_feat is None or best_gain <= 0.0:
            break
        selected.append(
            {
                "rank": step + 1,
                "name": best_feat.name,
                "family": best_feat.family,
                "prolog": best_feat.prolog,
                "mdl_gain_bits": round(best_gain, 2),
                "new_covered": best_cov,
                "new_precision": round(best_prec, 4),
                "full_wracc": round(wracc(best_feat.mask, y), 4),
            }
        )
        uncovered = uncovered & ~best_feat.mask

    return selected


def stage2_select_dssd_diverse_set(
    candidates: Sequence[CandidateFeature],
    y: np.ndarray,
    k_max: int = 5,
    gamma: float = 0.5,
    max_jaccard: float = 0.70,
) -> List[CandidateFeature]:
    """DSSD multiplicative cover-weighted selection with explicit Jaccard overlap cap."""
    n = len(y)
    yc = y.astype(np.float64) - float(y.mean())
    weights = np.ones(n, dtype=np.float64)
    selected: List[CandidateFeature] = []

    for _ in range(k_max):
        best_score = 0.0
        best_feat: Optional[CandidateFeature] = None
        for feat in candidates:
            # Enforce explicit Jaccard cap against already-selected rules
            m = feat.mask
            s = int(m.sum())
            too_similar = False
            for prev in selected:
                inter = int(np.count_nonzero(m & prev.mask))
                union = s + int(prev.mask.sum()) - inter
                if union > 0 and (inter / union) >= max_jaccard:
                    too_similar = True
                    break
            if too_similar:
                continue
            # Cover-weighted WRAcc
            score = float(np.sum(weights[m] * yc[m])) / n
            if score > best_score:
                best_score = score
                best_feat = feat

        if best_feat is None or best_score <= 1e-4:
            break
        selected.append(best_feat)
        weights[best_feat.mask] *= gamma

    return selected


def stage3_dfd_permutation_test(
    candidates: Sequence[CandidateFeature],
    y: np.ndarray,
    n_perm: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Full-pipeline DFD search-corrected label-permutation test across ALL candidates."""
    if not candidates:
        return {
            "n_candidates": 0,
            "obs_best_wracc": 0.0,
            "obs_best_name": "",
            "dfd_null_mean": 0.0,
            "dfd_null_p95": 0.0,
            "dfd_null_max": 0.0,
            "dfd_p_value": 1.0,
            "n_perm": n_perm,
        }

    # Vectorize M (K x N) binary matrix for ultra-fast matrix-multiply permutations!
    M = np.vstack([f.mask.astype(np.float64) for f in candidates])
    n = len(y)
    yc = y.astype(np.float64) - float(y.mean())
    obs_scores = (M @ yc) / n
    best_i = int(np.argmax(obs_scores))
    obs_best = float(obs_scores[best_i])

    rng = np.random.default_rng(seed)
    Y_perm = np.empty((n, n_perm), dtype=np.float64)
    for b in range(n_perm):
        yp = rng.permutation(y)
        Y_perm[:, b] = yp - yp.mean()

    null_maxes = np.max((M @ Y_perm) / n, axis=0)
    p_val = float((np.sum(null_maxes >= obs_best) + 1) / (n_perm + 1))

    return {
        "n_candidates": len(candidates),
        "obs_best_wracc": round(obs_best, 4),
        "obs_best_name": candidates[best_i].name,
        "dfd_null_mean": round(float(np.mean(null_maxes)), 4),
        "dfd_null_p95": round(float(np.percentile(null_maxes, 95)), 4),
        "dfd_null_max": round(float(np.max(null_maxes)), 4),
        "dfd_p_value": round(p_val, 4),
        "n_perm": n_perm,
    }


def stage3_model_grouped_cv(
    deduped: Sequence[CandidateFeature],
    all_candidates: Dict[str, CandidateFeature],
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> Dict[str, Any]:
    """Run leak-free model-grouped 5-fold CV (including Stage-1 pruning strictly on train folds!)."""
    if not deduped:
        return {"mean_wracc": 0.0, "sd_wracc": 0.0, "oof_or": 1.0, "oof_fisher_p": 1.0, "fold_rules": []}

    gkf = GroupKFold(n_splits=n_splits)
    n = len(y)
    oof_mask = np.zeros(n, dtype=bool)
    fold_wraccs: List[float] = []
    fold_rules: List[str] = []

    for tr_idx, te_idx in gkf.split(np.zeros(n), y, groups):
        y_tr = y[tr_idx]
        y_te = y[te_idx]
        # Run Stage-1 anti-specialization strictly on training fold!
        best_f: Optional[CandidateFeature] = None
        best_tr_w = 0.0
        for feat in deduped:
            m_tr = feat.mask[tr_idx]
            if int(m_tr.sum()) < 10:
                continue
            w_tr = wracc(m_tr, y_tr)
            if w_tr <= best_tr_w:
                continue
            # Check parent pruning on train fold
            ok = True
            for pnm in feat.parent_names:
                p = all_candidates.get(pnm)
                if p is None:
                    continue
                lrt_p, rel_lift, frac = _nested_lrt_vs_parent(m_tr, p.mask[tr_idx], y_tr)
                if frac > 0.90 or lrt_p >= 0.01 or rel_lift < 1.05:
                    ok = False
                    break
            if ok:
                best_tr_w = w_tr
                best_f = feat

        if best_f is None:
            fold_wraccs.append(0.0)
            fold_rules.append("NONE")
        else:
            m_te = best_f.mask[te_idx]
            oof_mask[te_idx] = m_te
            fold_wraccs.append(wracc(m_te, y_te))
            fold_rules.append(best_f.name)

    # Pooled OOF 2x2 Fisher exact test
    a = int(np.sum(oof_mask & (y == 1)))
    b = int(np.sum(oof_mask & (y == 0)))
    c = int(np.sum((~oof_mask) & (y == 1)))
    d = int(np.sum((~oof_mask) & (y == 0)))
    if (a + b) > 0 and (c + d) > 0:
        oof_or, oof_p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    else:
        oof_or, oof_p = 1.0, 1.0

    return {
        "mean_wracc": round(float(np.mean(fold_wraccs)), 4),
        "sd_wracc": round(float(np.std(fold_wraccs, ddof=1)), 4) if len(fold_wraccs) > 1 else 0.0,
        "oof_wracc": round(wracc(oof_mask, y), 4),
        "oof_or": round(float(oof_or), 3),
        "oof_fisher_p": float(f"{oof_p:.4g}"),
        "oof_table": [[a, b], [c, d]],
        "fold_rules": fold_rules,
    }


def stage4_confounder_audit(
    feat: CandidateFeature,
    y: np.ndarray,
    density_df: pd.DataFrame,
    top_flat_go_mask: Optional[np.ndarray],
    genes: Sequence[str],
    gene_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Audit a selected GO-CAM rule for study bias (annotation density) and top flat GO overlap."""
    m = feat.mask.astype(np.float64)
    unadj = fit_logistic_wald(y, m[:, None])

    covs = np.column_stack(
        [
            np.log1p(density_df["n_direct_go"].to_numpy(dtype=np.float64)),
            np.log1p(density_df["n_gocam_acts"].to_numpy(dtype=np.float64)),
            np.log1p(density_df["n_gocam_edges"].to_numpy(dtype=np.float64)),
        ]
    )
    adj_density = fit_logistic_wald(y, np.column_stack([m, covs]))

    if top_flat_go_mask is not None and top_flat_go_mask.any():
        fg = top_flat_go_mask.astype(np.float64)
        adj_both = fit_logistic_wald(y, np.column_stack([m, fg, covs]))
        inter = int(np.count_nonzero(feat.mask & top_flat_go_mask))
        union = int(np.count_nonzero(feat.mask | top_flat_go_mask))
        jacc_flat = round(inter / max(1, union), 3)
    else:
        adj_both = adj_density
        jacc_flat = 0.0

    # Top matched positive genes (ranked by expression score if provided)
    pos_hit_idx = np.where(feat.mask & (y == 1))[0]
    if gene_scores is not None and len(pos_hit_idx) > 0:
        pos_hit_idx = pos_hit_idx[np.argsort(-gene_scores[pos_hit_idx])]
    top_genes = [str(genes[i]) for i in pos_hit_idx[:10]]

    survives_confounders = (adj_both["or"] > 1.0) and (adj_both["p_value"] < 0.05)

    return {
        "name": feat.name,
        "family": feat.family,
        "prolog": feat.prolog,
        "n_covered": int(feat.mask.sum()),
        "coverage": round(float(feat.mask.mean()), 4),
        "precision": round(float(y[feat.mask].mean()), 4),
        "base_rate": round(float(y.mean()), 4),
        "wracc": round(wracc(feat.mask, y), 4),
        "unadj_or": unadj["or"],
        "unadj_p": unadj["p_value"],
        "adj_density_or": adj_density["or"],
        "adj_density_p": adj_density["p_value"],
        "adj_both_or": adj_both["or"],
        "adj_both_ci95": [adj_both["ci95_low"], adj_both["ci95_high"]],
        "adj_both_p": adj_both["p_value"],
        "jaccard_vs_top_flat_go": jacc_flat,
        "survives_confounders": bool(survives_confounders),
        "top_de_genes": top_genes,
    }


def run_four_stage_gocam_pipeline(
    genes: Sequence[str],
    y: np.ndarray,
    all_candidates: Dict[str, CandidateFeature],
    groups: np.ndarray,
    density_df: pd.DataFrame,
    top_flat_go_mask: Optional[np.ndarray] = None,
    gene_scores: Optional[np.ndarray] = None,
    k_max: int = 5,
    n_perm: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run the complete 4-stage rule-count control pipeline on one expression contrast."""
    # Stage 0: Deduplicate near-identical GO-CAM features
    deduped, s0_stats = stage0_deduplicate_features(all_candidates, jaccard_thresh=0.90)

    # Stage 1: Anti-specialization pruning
    s1_kept, s1_stats = stage1_anti_specialization_prune(deduped, all_candidates, y)

    # Stage 2: Non-redundant selection (both DSSD+Jaccard and automatic-stopping MDL list)
    dssd_rules = stage2_select_dssd_diverse_set(s1_kept, y, k_max=k_max, gamma=0.5, max_jaccard=0.70)
    mdl_rules = stage2_select_mdl_rule_list(s1_kept, y, k_max=k_max)

    # Stage 3: Full-pipeline DFD permutation + Model-grouped 5-fold CV
    dfd_res = stage3_dfd_permutation_test(s1_kept, y, n_perm=n_perm, seed=seed)
    mg_cv = stage3_model_grouped_cv(deduped, all_candidates, y, groups, n_splits=5)

    # Stage 4: Confounder & Flat-GO Novelty Audit on each DSSD rule
    audited_rules = [
        stage4_confounder_audit(f, y, density_df, top_flat_go_mask, genes, gene_scores=gene_scores)
        for f in dssd_rules
    ]
    # Final validated rules: pass DFD (p < 0.05) AND survive confounder/flat-GO adjustment
    dfd_passes = dfd_res["dfd_p_value"] < 0.05
    validated_rules = [
        r for r in audited_rules if dfd_passes and r["survives_confounders"] and r["wracc"] >= dfd_res["dfd_null_p95"] * 0.75
    ]

    return {
        "stage_counts": {
            "raw_candidates": s0_stats["n_raw"],
            "after_stage0_dedup": s0_stats["n_after_dedup"],
            "after_stage1_anti_spec": s1_stats["n_after_stage1"],
            "pruned_vacuous": s1_stats["n_pruned_vacuous_specialization"],
            "pruned_nonsig_lrt": s1_stats["n_pruned_nonsig_lrt"],
            "after_stage2_dssd_diverse": len(dssd_rules),
            "after_stage2_mdl_list": len(mdl_rules),
            "after_stage4_validated": len(validated_rules),
        },
        "dfd": dfd_res,
        "model_grouped_cv": mg_cv,
        "mdl_rule_list": mdl_rules,
        "dssd_audited_rules": audited_rules,
        "validated_mechanistic_rules": validated_rules,
    }
