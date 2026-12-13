"""4-Stage Rule-Count Control, Sample-Label Permutation Calibration, and Confounder Audit.

Replaces naive gene-exchangeable validation with:
  - Stage 0: Jaccard >= 0.90 feature deduplication (retaining simpler canonical predicates)
  - Stage 1: Nested Bernoulli LRT anti-specialization pruning (p < 0.01, lift >= 1.05, < 90% of parent)
  - Stage 2: DSSD diverse rule-set selection (gamma=0.5, Jaccard < 0.70, K_max=5)
             + optional Bayesian MDL rule-list diagnostic
  - Stage 3: Design-respecting SAMPLE/DONOR-LABEL permutation test (recomputing DE and rerunning
             Stage-1 pruning + Model-Grouped 5-Fold CV on every null permutation to handle
             inter-gene correlation [Goeman & Buhlmann 2007] and calibrate empirical null FPR)
  - Stage 4: Multivariable logistic adjustment for gene annotation density, gene mean/SD expression,
             highest-WRAcc flat GO term, AND highest-Jaccard (nearest) flat GO term — evaluated
             strictly OUT-OF-FOLD (on pooled model-grouped OOF predictions and 50/50 donor splits).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.model_selection import GroupKFold

from gocam_sd.datasets import compute_fast_t_only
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


def _fisher_or_ci(a: int, b: int, c: int, d: int) -> Tuple[float, List[float], float]:
    if (a + b) == 0 or (c + d) == 0:
        return 1.0, [1.0, 1.0], 1.0
    or_v, p_v = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    log_or = np.log((aa * dd) / (bb * cc))
    se = np.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ci = [round(float(np.exp(log_or - 1.96 * se)), 3), round(float(np.exp(log_or + 1.96 * se)), 3)]
    return round(float(or_v), 3), ci, float(f"{p_v:.4g}")


def _binary_loglik(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(np.sum(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def fit_logistic_wald(y: np.ndarray, X: np.ndarray, l2: float = 1e-4) -> Dict[str, Any]:
    """Fit logistic regression via BFGS and compute Fisher-info SE, OR, 95% CI, and Wald p."""
    y_f = np.asarray(y, dtype=np.float64)
    X_raw = np.asarray(X, dtype=np.float64).copy()
    # Standardize continuous covariates (columns 1..end; column 0 is binary rule indicator!)
    if X_raw.shape[1] > 1:
        for j in range(1, X_raw.shape[1]):
            col = X_raw[:, j]
            sd = float(np.std(col))
            if sd > 1e-8:
                X_raw[:, j] = (col - float(np.mean(col))) / sd
            else:
                X_raw[:, j] = 0.0

    X_d = np.column_stack([np.ones(len(y_f), dtype=np.float64), X_raw])
    _, d = X_d.shape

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

    beta = float(w[1])
    se1 = float(se[1])
    z_val = beta / se1
    p_val = float(2.0 * stats.norm.sf(abs(z_val)))
    return {
        "coef": round(beta, 4),
        "se": round(se1, 4),
        "or": round(float(np.exp(np.clip(beta, -20.0, 20.0))), 3),
        "ci95_low": round(float(np.exp(np.clip(beta - 1.96 * se1, -20.0, 20.0))), 3),
        "ci95_high": round(float(np.exp(np.clip(beta + 1.96 * se1, -20.0, 20.0))), 3),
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
    """Collapse near-identical GO-CAM features (Jaccard >= 0.90), retaining simpler canonical rules."""
    ordered = sorted(
        candidates.values(),
        key=lambda f: (f.complexity, f.schema_level, len(f.name), -int(f.mask.sum()), f.name),
    )
    kept: List[CandidateFeature] = []
    kept_masks: List[np.ndarray] = []
    kept_sums: List[int] = []

    for feat in ordered:
        m = feat.mask
        s = int(m.sum())
        is_dup = False
        for km, ks in zip(kept_masks, kept_sums):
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

    return kept, {
        "n_raw": len(candidates),
        "n_after_dedup": len(kept),
        "n_removed_duplicates": len(candidates) - len(kept),
    }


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

    return kept, {
        "n_before_stage1": len(deduped),
        "n_after_stage1": len(kept),
        "n_pruned_vacuous_specialization": n_pruned_vacuous,
        "n_pruned_nonsig_lrt": n_pruned_lrt,
    }


def _bernoulli_mdl_bits(y_sub: np.ndarray) -> float:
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
    """Greedy Bernoulli MDL rule list diagnostic (stops automatically when gain <= 0 bits)."""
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
            score = float(np.sum(weights[m] * yc[m])) / n
            if score > best_score:
                best_score = score
                best_feat = feat

        if best_feat is None or best_score <= 1e-4:
            break
        selected.append(best_feat)
        weights[best_feat.mask] *= gamma

    return selected


# ---------------------------------------------------------------------------
# Fast Exact Stage-1 + Model-Grouped CV Core (shared by Observed + Sample Permutations!)
# ---------------------------------------------------------------------------
class _FastSearchIndex:
    """Precomputed binary masks & parent pointers for sub-millisecond exact Stage-1 argmax."""

    def __init__(
        self,
        deduped: Sequence[CandidateFeature],
        all_candidates: Dict[str, CandidateFeature],
    ) -> None:
        self.deduped = list(deduped)
        self.M = np.vstack([f.mask.astype(np.float64) for f in self.deduped]) if self.deduped else np.zeros((0, 0))
        self.masks_bool = [f.mask for f in self.deduped]
        self.parent_masks: List[List[np.ndarray]] = []
        for f in self.deduped:
            pm = [all_candidates[p].mask for p in f.parent_names if p in all_candidates]
            self.parent_masks.append(pm)

    def best_stage1_rule(
        self,
        y_sub: np.ndarray,
        idx: Optional[np.ndarray] = None,
        min_sub_support: int = 10,
    ) -> Tuple[int, float]:
        """Return (best_candidate_idx, best_wracc) passing Stage-1 pruning on `idx`."""
        if len(self.deduped) == 0:
            return -1, 0.0
        n_sub = len(y_sub)
        yc = y_sub.astype(np.float64) - float(y_sub.mean())
        M_sub = self.M if idx is None else self.M[:, idx]
        w_all = (M_sub @ yc) / n_sub
        order = np.argsort(-w_all)

        for ci in order:
            w = float(w_all[ci])
            if w <= 0.0:
                break
            m = self.masks_bool[ci] if idx is None else self.masks_bool[ci][idx]
            if int(m.sum()) < min_sub_support:
                continue
            pms = self.parent_masks[ci]
            if not pms:
                return int(ci), w
            ok = True
            for pm_full in pms:
                pm = pm_full if idx is None else pm_full[idx]
                lrt_p, rel_lift, frac = _nested_lrt_vs_parent(m, pm, y_sub)
                if frac > 0.90 or lrt_p >= 0.01 or rel_lift < 1.05:
                    ok = False
                    break
            if ok:
                return int(ci), w
        return -1, 0.0


def stage3_model_grouped_cv(
    deduped: Sequence[CandidateFeature],
    all_candidates: Dict[str, CandidateFeature],
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    fast_index: Optional[_FastSearchIndex] = None,
    precomputed_splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Leak-free Model-Grouped 5-Fold CV (Stage-1 pruning strictly inside each train fold)."""
    n = len(y)
    if not deduped:
        return (
            {
                "mean_wracc": 0.0,
                "sd_wracc": 0.0,
                "oof_wracc": 0.0,
                "oof_or": 1.0,
                "oof_ci95": [1.0, 1.0],
                "oof_fisher_p": 1.0,
                "oof_table": [[0, 0], [0, 0]],
                "fold_rules": [],
            },
            np.zeros(n, dtype=bool),
        )

    fidx = fast_index if fast_index is not None else _FastSearchIndex(deduped, all_candidates)
    splits = (
        precomputed_splits
        if precomputed_splits is not None
        else list(GroupKFold(n_splits=n_splits).split(np.zeros(n), y, groups))
    )

    oof_mask = np.zeros(n, dtype=bool)
    fold_wraccs: List[float] = []
    fold_rules: List[str] = []

    for tr_idx, te_idx in splits:
        ci, _ = fidx.best_stage1_rule(y[tr_idx], idx=tr_idx, min_sub_support=10)
        if ci < 0:
            fold_wraccs.append(0.0)
            fold_rules.append("NONE")
        else:
            m_te = fidx.masks_bool[ci][te_idx]
            oof_mask[te_idx] = m_te
            fold_wraccs.append(wracc(m_te, y[te_idx]))
            fold_rules.append(fidx.deduped[ci].name)

    a = int(np.sum(oof_mask & (y == 1)))
    b = int(np.sum(oof_mask & (y == 0)))
    c = int(np.sum((~oof_mask) & (y == 1)))
    d = int(np.sum((~oof_mask) & (y == 0)))
    oof_or, oof_ci, oof_p = _fisher_or_ci(a, b, c, d)

    return (
        {
            "mean_wracc": round(float(np.mean(fold_wraccs)), 4),
            "sd_wracc": round(float(np.std(fold_wraccs, ddof=1)), 4) if len(fold_wraccs) > 1 else 0.0,
            "oof_wracc": round(wracc(oof_mask, y), 4),
            "oof_or": oof_or,
            "oof_ci95": oof_ci,
            "oof_fisher_p": oof_p,
            "oof_table": [[a, b], [c, d]],
            "fold_rules": fold_rules,
        },
        oof_mask,
    )


def stage3_gene_dfd_permutation_test(
    candidates: Sequence[CandidateFeature],
    y: np.ndarray,
    n_perm: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Legacy gene-shuffling DFD test (retained strictly to audit Type-I error inflation vs sample-label null)."""
    if not candidates:
        return {"obs_best_wracc": 0.0, "dfd_null_p95": 0.0, "dfd_p_value": 1.0}
    M = np.vstack([f.mask.astype(np.float64) for f in candidates])
    n = len(y)
    yc = y.astype(np.float64) - float(y.mean())
    obs_scores = (M @ yc) / n
    obs_best = float(np.max(obs_scores))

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
        "dfd_null_p95": round(float(np.percentile(null_maxes, 95)), 4),
        "dfd_p_value": round(p_val, 4),
    }


def stage3_sample_label_permutation_test(
    X_full: np.ndarray,
    sample_labels: np.ndarray,
    direction: str,
    pair_ids: Optional[np.ndarray],
    gocam_row_indices: np.ndarray,
    top_pct: float,
    deduped: Sequence[CandidateFeature],
    all_candidates: Dict[str, CandidateFeature],
    groups: np.ndarray,
    obs_best_wracc: float,
    obs_oof_wracc: float,
    n_perm: int = 200,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Design-respecting SAMPLE/DONOR-LABEL permutation test (Goeman & Buhlmann 2007).

    Permutes sample/donor labels (sign-flipping within donor pairs for paired designs;
    shuffling independent donor labels for unpaired designs), recomputes directional t-stats
    and top-pct binary `y` across ALL tested genes, and reruns Stage-1 pruning + Model-Grouped
    5-Fold CV end-to-end on every permutation.

    Also measures empirical False Positive Rates (FPR) of naive gene-shuffling DFD and naive
    OOF Fisher exact test under these correlated real-expression null draws!
    """
    n_gc = len(gocam_row_indices)
    fidx = _FastSearchIndex(deduped, all_candidates)
    splits = list(GroupKFold(n_splits=n_splits).split(np.zeros(n_gc), np.zeros(n_gc), groups))

    # Precompute paired difference matrix if paired design
    pair_diff: Optional[np.ndarray] = None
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
    null_best_wraccs = np.zeros(n_perm, dtype=np.float64)
    null_oof_wraccs = np.zeros(n_perm, dtype=np.float64)
    null_oof_fisher_ps = np.ones(n_perm, dtype=np.float64)
    null_gene_dfd_fp = 0
    n_gene_dfd_checked = min(40, n_perm)

    # Atomic-only matrix for quick gene-shuffling FPR check on null draws
    atomic_M = np.vstack([f.mask.astype(np.float64) for f in deduped if not f.parent_names])

    for b in range(n_perm):
        if pair_diff is not None:
            signs = rng.choice(np.array([-1.0, 1.0]), size=n_pairs)
            # Avoid the all-+1 observed configuration when n_pairs is small
            if np.all(signs > 0):
                signs[0] = -1.0
            _, y_full_b = compute_fast_t_only(
                X_full, sample_labels, direction=direction, top_pct=top_pct,
                pair_diff_matrix=pair_diff, pair_signs=signs,
            )
        else:
            lbl_b = rng.permutation(sample_labels)
            _, y_full_b = compute_fast_t_only(
                X_full, lbl_b, direction=direction, top_pct=top_pct,
            )

        y_b = y_full_b[gocam_row_indices]
        if int(y_b.sum()) < 15 or int(y_b.sum()) > n_gc - 15:
            continue

        _, best_w_b = fidx.best_stage1_rule(y_b, idx=None, min_sub_support=15)
        mg_b, _ = stage3_model_grouped_cv(
            deduped, all_candidates, y_b, groups, n_splits=n_splits,
            fast_index=fidx, precomputed_splits=splits,
        )
        null_best_wraccs[b] = best_w_b
        null_oof_wraccs[b] = mg_b["oof_wracc"]
        null_oof_fisher_ps[b] = mg_b["oof_fisher_p"]

        # Empirical check: would naive gene-shuffling DFD falsely trigger p < 0.05 on this NULL draw?
        if b < n_gene_dfd_checked and len(atomic_M) > 0:
            yc_b = y_b.astype(np.float64) - float(y_b.mean())
            Y_g = np.empty((n_gc, 60), dtype=np.float64)
            for j in range(60):
                yg = rng.permutation(y_b)
                Y_g[:, j] = yg - yg.mean()
            g_null = np.max((atomic_M @ Y_g) / n_gc, axis=0)
            p_g = (np.sum(g_null >= best_w_b) + 1) / 61.0
            if p_g < 0.05:
                null_gene_dfd_fp += 1

    p_best = float((np.sum(null_best_wraccs >= obs_best_wracc) + 1) / (n_perm + 1))
    p_oof = float((np.sum(null_oof_wraccs >= obs_oof_wracc) + 1) / (n_perm + 1))

    # Empirical FPR of naive OOF Fisher exact test (p < 0.05 AND positive OOF WRAcc) under sample-permuted nulls!
    naive_oof_fisher_fpr = float(np.mean((null_oof_fisher_ps < 0.05) & (null_oof_wraccs > 0.0)))
    naive_gene_dfd_fpr = float(null_gene_dfd_fp / max(1, n_gene_dfd_checked))

    return {
        "n_perm": n_perm,
        "design": "paired_sign_flip" if pair_diff is not None else "donor_label_shuffle",
        "obs_best_wracc": round(float(obs_best_wracc), 4),
        "sample_null_best_mean": round(float(np.mean(null_best_wraccs)), 4),
        "sample_null_best_p95": round(float(np.percentile(null_best_wraccs, 95)), 4),
        "sample_perm_p_wracc": round(p_best, 4),
        "obs_oof_wracc": round(float(obs_oof_wracc), 4),
        "sample_null_oof_mean": round(float(np.mean(null_oof_wraccs)), 4),
        "sample_null_oof_p95": round(float(np.percentile(null_oof_wraccs, 95)), 4),
        "sample_perm_p_oof": round(p_oof, 4),
        "empirical_null_fpr_gene_dfd": round(naive_gene_dfd_fpr, 3),
        "empirical_null_fpr_oof_fisher": round(naive_oof_fisher_fpr, 3),
    }


def _find_nearest_flat_go(
    mask: np.ndarray,
    all_flat_masks: Optional[Dict[str, np.ndarray]],
) -> Tuple[str, Optional[np.ndarray], float]:
    """Find the ontology-closed flat GO term with the HIGHEST Jaccard similarity to `mask`."""
    if not all_flat_masks:
        return "", None, 0.0
    m = mask.astype(bool)
    s = int(m.sum())
    best_j = -1.0
    best_nm = ""
    best_m: Optional[np.ndarray] = None
    for nm, fm in all_flat_masks.items():
        inter = int(np.count_nonzero(m & fm))
        union = s + int(fm.sum()) - inter
        j = inter / max(1, union)
        if j > best_j:
            best_j = j
            best_nm = nm
            best_m = fm
    return best_nm, best_m, round(float(max(0.0, best_j)), 3)


def stage4_confounder_audit(
    mask: np.ndarray,
    y: np.ndarray,
    density_df: pd.DataFrame,
    mean_expr: Optional[np.ndarray],
    sd_expr: Optional[np.ndarray],
    top_flat_go_mask: Optional[np.ndarray],
    all_flat_masks: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Multivariable logistic adjustment for annotation density, mean/SD expression, top flat GO, AND nearest flat GO."""
    m = mask.astype(np.float64)
    if int(mask.sum()) < 5 or int(mask.sum()) > len(y) - 5:
        return {
            "unadj_or": 1.0, "unadj_ci95": [1.0, 1.0], "unadj_p": 1.0,
            "adj_full_or": 1.0, "adj_full_ci95": [1.0, 1.0], "adj_full_p": 1.0,
            "jaccard_vs_top_flat_go": 0.0, "jaccard_vs_nearest_flat_go": 0.0,
            "nearest_flat_go_term": "", "survives_confounders": False,
        }

    unadj = fit_logistic_wald(y, m[:, None])
    cov_cols = [
        np.log1p(density_df["n_direct_go"].to_numpy(dtype=np.float64)),
        np.log1p(density_df["n_gocam_acts"].to_numpy(dtype=np.float64)),
        np.log1p(density_df["n_gocam_edges"].to_numpy(dtype=np.float64)),
    ]
    if mean_expr is not None:
        cov_cols.append(np.asarray(mean_expr, dtype=np.float64))

    jacc_top = 0.0
    if top_flat_go_mask is not None and top_flat_go_mask.any():
        cov_cols.append(top_flat_go_mask.astype(np.float64))
        inter = int(np.count_nonzero(mask & top_flat_go_mask))
        union = int(np.count_nonzero(mask | top_flat_go_mask))
        jacc_top = round(inter / max(1, union), 3)

    near_nm, near_mask, jacc_near = _find_nearest_flat_go(mask, all_flat_masks)
    if near_mask is not None and near_mask.any():
        # Add nearest flat GO term too unless identical to top_flat_go_mask
        if top_flat_go_mask is None or not np.array_equal(near_mask, top_flat_go_mask):
            cov_cols.append(near_mask.astype(np.float64))

    X_full = np.column_stack([m] + cov_cols)
    adj_full = fit_logistic_wald(y, X_full)

    return {
        "unadj_or": unadj["or"],
        "unadj_ci95": [unadj["ci95_low"], unadj["ci95_high"]],
        "unadj_p": unadj["p_value"],
        "adj_full_or": adj_full["or"],
        "adj_full_ci95": [adj_full["ci95_low"], adj_full["ci95_high"]],
        "adj_full_p": adj_full["p_value"],
        "jaccard_vs_top_flat_go": jacc_top,
        "jaccard_vs_nearest_flat_go": jacc_near,
        "nearest_flat_go_term": near_nm,
        "survives_confounders": bool(adj_full["or"] > 1.0 and adj_full["p_value"] < 0.05),
    }


def run_schema_ablation(
    all_candidates: Dict[str, CandidateFeature],
    y: np.ndarray,
    groups: np.ndarray,
    X_full: Optional[np.ndarray] = None,
    sample_labels: Optional[np.ndarray] = None,
    direction: str = "up",
    pair_ids: Optional[np.ndarray] = None,
    gocam_row_indices: Optional[np.ndarray] = None,
    top_pct: float = 0.15,
    n_perm_ablation: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Progressive structural ablation: L1 (activity-only) -> L2 (+directed edges) -> L3 (+joins & Cond-Agg)."""
    out: Dict[str, Any] = {}
    for tag, max_lvl in (
        ("L1_activity_only", 1),
        ("L2_plus_directed_edges", 2),
        ("L3_full_relational", 3),
    ):
        sub_cands = {k: v for k, v in all_candidates.items() if v.schema_level <= max_lvl}
        deduped, _ = stage0_deduplicate_features(sub_cands, jaccard_thresh=0.90)
        fidx = _FastSearchIndex(deduped, sub_cands)
        ci, best_w = fidx.best_stage1_rule(y, idx=None, min_sub_support=15)
        mg, _ = stage3_model_grouped_cv(deduped, sub_cands, y, groups, n_splits=5, fast_index=fidx)
        rec = {
            "n_candidates": len(deduped),
            "top_rule": fidx.deduped[ci].name if ci >= 0 else "NONE",
            "top_wracc": round(float(best_w), 4),
            "mg_cv_wracc": mg["mean_wracc"],
            "mg_cv_sd": mg["sd_wracc"],
            "oof_wracc": mg["oof_wracc"],
            "oof_or": mg["oof_or"],
            "oof_ci95": mg["oof_ci95"],
            "oof_fisher_p": mg["oof_fisher_p"],
        }
        if X_full is not None and sample_labels is not None and gocam_row_indices is not None:
            sp = stage3_sample_label_permutation_test(
                X_full, sample_labels, direction, pair_ids, gocam_row_indices, top_pct,
                deduped, sub_cands, groups, best_w, mg["oof_wracc"],
                n_perm=n_perm_ablation, seed=seed,
            )
            rec["sample_perm_p_oof"] = sp["sample_perm_p_oof"]
        out[tag] = rec
    return out


def run_donor_holdout_validation(
    X_full: np.ndarray,
    sample_labels: np.ndarray,
    direction: str,
    pair_ids: Optional[np.ndarray],
    gocam_row_indices: np.ndarray,
    top_pct: float,
    deduped: Sequence[CandidateFeature],
    all_candidates: Dict[str, CandidateFeature],
    density_df: pd.DataFrame,
    mean_expr: np.ndarray,
    sd_expr: np.ndarray,
    all_flat_masks: Optional[Dict[str, np.ndarray]],
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """50/50 stratified donor-split hold-out validation for large-N cohorts.

    On each split: discover the single top Stage-1 rule strictly on Train Donors, freeze that
    exact Prolog rule, and score its WRAcc, OR, CI, and Stage-4 confounder-adjusted OR on Test Donors.
    """
    rng = np.random.default_rng(seed)
    fidx = _FastSearchIndex(deduped, all_candidates)
    split_records: List[Dict[str, Any]] = []

    for s in range(n_splits):
        if pair_ids is not None:
            uniq = np.unique(pair_ids)
            perm_u = rng.permutation(uniq)
            half = len(perm_u) // 2
            tr_u = set(perm_u[:half].tolist())
            tr_cols = np.array([i for i, u in enumerate(pair_ids) if u in tr_u], dtype=np.int64)
            te_cols = np.array([i for i, u in enumerate(pair_ids) if u not in tr_u], dtype=np.int64)
            _, y_tr_full = compute_fast_t_only(
                X_full[:, tr_cols], sample_labels[tr_cols], direction=direction,
                pair_ids=pair_ids[tr_cols], top_pct=top_pct,
            )
            _, y_te_full = compute_fast_t_only(
                X_full[:, te_cols], sample_labels[te_cols], direction=direction,
                pair_ids=pair_ids[te_cols], top_pct=top_pct,
            )
        else:
            pos_i = rng.permutation(np.where(sample_labels == 1)[0])
            neg_i = rng.permutation(np.where(sample_labels == 0)[0])
            tr_cols = np.concatenate([pos_i[: len(pos_i) // 2], neg_i[: len(neg_i) // 2]])
            te_cols = np.concatenate([pos_i[len(pos_i) // 2 :], neg_i[len(neg_i) // 2 :]])
            _, y_tr_full = compute_fast_t_only(X_full[:, tr_cols], sample_labels[tr_cols], direction=direction, top_pct=top_pct)
            _, y_te_full = compute_fast_t_only(X_full[:, te_cols], sample_labels[te_cols], direction=direction, top_pct=top_pct)

        y_tr = y_tr_full[gocam_row_indices]
        y_te = y_te_full[gocam_row_indices]
        ci, tr_w = fidx.best_stage1_rule(y_tr, idx=None, min_sub_support=15)
        if ci < 0:
            continue
        feat = fidx.deduped[ci]
        m = feat.mask
        te_w = wracc(m, y_te)
        a = int(np.sum(m & (y_te == 1)))
        b = int(np.sum(m & (y_te == 0)))
        c = int(np.sum((~m) & (y_te == 1)))
        d = int(np.sum((~m) & (y_te == 0)))
        te_or, te_ci, te_p = _fisher_or_ci(a, b, c, d)

        # Find top flat GO term on train donors for honest confounder adjustment on test donors
        top_fg_mask = None
        if all_flat_masks:
            best_fg_w = -1.0
            for fm in all_flat_masks.values():
                fw = wracc(fm, y_tr)
                if fw > best_fg_w:
                    best_fg_w = fw
                    top_fg_mask = fm
        adj_te = stage4_confounder_audit(m, y_te, density_df, mean_expr, sd_expr, top_fg_mask, all_flat_masks)
        split_records.append(
            {
                "split": s,
                "discovered_rule": feat.name,
                "prolog": feat.prolog,
                "train_wracc": round(float(tr_w), 4),
                "test_wracc": round(float(te_w), 4),
                "test_or": te_or,
                "test_ci95": te_ci,
                "test_fisher_p": te_p,
                "test_adj_or": adj_te["adj_full_or"],
                "test_adj_ci95": adj_te["adj_full_ci95"],
                "test_adj_p": adj_te["adj_full_p"],
                "jaccard_nearest_flat_go": adj_te["jaccard_vs_nearest_flat_go"],
            }
        )

    if not split_records:
        return {"n_splits": 0}
    return {
        "n_splits": len(split_records),
        "mean_test_wracc": round(float(np.mean([r["test_wracc"] for r in split_records])), 4),
        "sd_test_wracc": round(float(np.std([r["test_wracc"] for r in split_records], ddof=1)), 4) if len(split_records) > 1 else 0.0,
        "median_test_or": round(float(np.median([r["test_or"] for r in split_records])), 3),
        "median_test_adj_or": round(float(np.median([r["test_adj_or"] for r in split_records])), 3),
        "splits_adj_p05": int(sum(1 for r in split_records if r["test_adj_p"] < 0.05 and r["test_adj_or"] > 1.0)),
        "example_split0": split_records[0],
        "all_splits": split_records,
    }


def run_four_stage_gocam_pipeline(
    genes: Sequence[str],
    y: np.ndarray,
    all_candidates: Dict[str, CandidateFeature],
    groups: np.ndarray,
    density_df: pd.DataFrame,
    top_flat_go_mask: Optional[np.ndarray] = None,
    all_flat_masks: Optional[Dict[str, np.ndarray]] = None,
    gene_scores: Optional[np.ndarray] = None,
    mean_expr: Optional[np.ndarray] = None,
    sd_expr: Optional[np.ndarray] = None,
    X_full: Optional[np.ndarray] = None,
    sample_labels: Optional[np.ndarray] = None,
    direction: str = "up",
    pair_ids: Optional[np.ndarray] = None,
    gocam_row_indices: Optional[np.ndarray] = None,
    top_pct: float = 0.15,
    k_max: int = 5,
    n_perm: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run the complete calibrated GO-CAM Relational Subgroup Discovery pipeline."""
    # Stage 0: Jaccard >= 0.90 feature deduplication
    deduped, s0_stats = stage0_deduplicate_features(all_candidates, jaccard_thresh=0.90)

    # Stage 1: Anti-specialization pruning
    s1_kept, s1_stats = stage1_anti_specialization_prune(deduped, all_candidates, y)

    # Stage 2: DSSD non-redundant rule set (+ MDL diagnostic)
    dssd_rules = stage2_select_dssd_diverse_set(s1_kept, y, k_max=k_max, gamma=0.5, max_jaccard=0.70)
    mdl_rules = stage2_select_mdl_rule_list(s1_kept, y, k_max=k_max)

    # Stage 3a: Leak-free Model-Grouped 5-Fold CV (Stage-1 strictly inside train folds!)
    fidx = _FastSearchIndex(deduped, all_candidates)
    _, obs_best_wracc = fidx.best_stage1_rule(y, idx=None, min_sub_support=15)
    mg_cv, oof_mask = stage3_model_grouped_cv(deduped, all_candidates, y, groups, n_splits=5, fast_index=fidx)

    # Stage 3b: Legacy gene-shuffling DFD (for explicit calibration contrast only)
    gene_dfd = stage3_gene_dfd_permutation_test(s1_kept, y, n_perm=n_perm, seed=seed)

    # Stage 3c: PRIMARY design-respecting SAMPLE/DONOR-LABEL permutation test
    if X_full is not None and sample_labels is not None and gocam_row_indices is not None:
        sample_perm = stage3_sample_label_permutation_test(
            X_full, sample_labels, direction, pair_ids, gocam_row_indices, top_pct,
            deduped, all_candidates, groups, obs_best_wracc, mg_cv["oof_wracc"],
            n_perm=n_perm, seed=seed,
        )
    else:
        sample_perm = {
            "n_perm": 0,
            "design": "unavailable",
            "sample_perm_p_wracc": gene_dfd["dfd_p_value"],
            "sample_perm_p_oof": mg_cv["oof_fisher_p"],
            "empirical_null_fpr_gene_dfd": None,
            "empirical_null_fpr_oof_fisher": None,
        }

    # Stage 4a: STRICTLY OUT-OF-FOLD confounder adjustment on pooled OOF rule predictions!
    oof_confounder_audit = stage4_confounder_audit(
        oof_mask, y, density_df, mean_expr, sd_expr, top_flat_go_mask, all_flat_masks,
    )

    # Stage 4b: Per-rule audit on DSSD candidates (reported with explicit in-sample caveat)
    audited_rules: List[Dict[str, Any]] = []
    for feat in dssd_rules:
        aud = stage4_confounder_audit(
            feat.mask, y, density_df, mean_expr, sd_expr, top_flat_go_mask, all_flat_masks,
        )
        pos_hit_idx = np.where(feat.mask & (y == 1))[0]
        if gene_scores is not None and len(pos_hit_idx) > 0:
            pos_hit_idx = pos_hit_idx[np.argsort(-gene_scores[pos_hit_idx])]
        audited_rules.append(
            {
                "name": feat.name,
                "family": feat.family,
                "schema_level": feat.schema_level,
                "prolog": feat.prolog,
                "n_covered": int(feat.mask.sum()),
                "coverage": round(float(feat.mask.mean()), 4),
                "precision": round(float(y[feat.mask].mean()), 4),
                "base_rate": round(float(y.mean()), 4),
                "wracc": round(wracc(feat.mask, y), 4),
                **aud,
                "top_de_genes": [str(genes[i]) for i in pos_hit_idx[:10]],
            }
        )

    # Local contrast gate (cross-contrast BH-FDR applied across all primary contrasts in run_benchmark.py!)
    passes_sample_oof = (
        sample_perm["sample_perm_p_oof"] < 0.05
        and mg_cv["oof_wracc"] > 0.0
        and oof_confounder_audit["survives_confounders"]
    )
    supported_rules = [r for r in audited_rules if passes_sample_oof and r["survives_confounders"]]

    return {
        "stage_counts": {
            "raw_candidates": s0_stats["n_raw"],
            "after_stage0_dedup": s0_stats["n_after_dedup"],
            "after_stage1_anti_spec": s1_stats["n_after_stage1"],
            "pruned_vacuous": s1_stats["n_pruned_vacuous_specialization"],
            "pruned_nonsig_lrt": s1_stats["n_pruned_nonsig_lrt"],
            "after_stage2_dssd_diverse": len(dssd_rules),
            "after_stage2_mdl_list": len(mdl_rules),
            "after_local_gate_rules": len(supported_rules),
        },
        "gene_dfd_legacy": gene_dfd,
        "sample_permutation": sample_perm,
        "model_grouped_cv": mg_cv,
        "oof_confounder_audit": oof_confounder_audit,
        "mdl_rule_list": mdl_rules,
        "dssd_audited_rules": audited_rules,
        "passes_local_sample_oof_gate": bool(passes_sample_oof),
        "validated_mechanistic_rules": supported_rules,
    }
