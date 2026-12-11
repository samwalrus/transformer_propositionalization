"""Evaluation metrics and statistical verification utilities for SQRT benchmarks."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from scipy import optimize, sparse, stats


def wracc(y: np.ndarray, subgroup_weights: np.ndarray) -> float:
    """Weighted Relative Accuracy for hard ({0, 1}) or soft ([0, 1]) subgroup membership.

    WRAcc(s) = (1/N) * sum_i s_i * (y_i - mean(y))
    Note that for binary s_i in {0, 1}, this is algebraically identical to
    p(S) * (E[y | S] - E[y]).
    """
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(subgroup_weights, dtype=np.float64)
    if len(y_arr) == 0:
        return 0.0
    return float(np.mean(s_arr * (y_arr - np.mean(y_arr))))


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact AUROC computed via rank statistics (handles ties cleanly)."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_t == 1))
    n_neg = int(np.sum(y_t == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = stats.rankdata(y_s)
    pos_rank_sum = float(np.sum(ranks[y_t == 1]))
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def jaccard_index(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Jaccard overlap |A ∩ B| / |A ∪ B| between two boolean masks."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    union = int(np.sum(a | b))
    if union == 0:
        return 1.0
    return float(np.sum(a & b) / union)


def rule_recovery_f1(
    predicted_witems: Iterable[str],
    true_witems: Iterable[str],
) -> Dict[str, float]:
    """Compute Precision, Recall, and F1 between extracted and ground-truth atomic witems."""
    pred = set(predicted_witems)
    true = set(true_witems)
    if not pred and not true:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred or not true:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp = len(pred & true)
    precision = tp / len(pred)
    recall = tp / len(true)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def normalized_mutual_info(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized Mutual Information NMI(A, B) = 2 I(A; B) / (H(A) + H(B)) for discrete arrays."""
    x = np.asarray(a)
    y = np.asarray(b)
    n = len(x)
    if n == 0:
        return 0.0
    _, x_idx = np.unique(x, return_inverse=True)
    _, y_idx = np.unique(y, return_inverse=True)
    nx = int(x_idx.max()) + 1
    ny = int(y_idx.max()) + 1
    joint = np.zeros((nx, ny), dtype=np.float64)
    np.add.at(joint, (x_idx, y_idx), 1.0)
    pxy = joint / n
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)

    hx = -np.sum(px[px > 0] * np.log(px[px > 0]))
    hy = -np.sum(py[py > 0] * np.log(py[py > 0]))
    if hx + hy <= 1e-12:
        return 0.0
    nz = pxy > 0
    mi = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px[:, None] * py[None, :])[nz])))
    return float(max(0.0, 2.0 * mi / (hx + hy)))


def fit_l2_logistic_cv(
    X: sparse.spmatrix | np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    l2_reg: float = 1.0,
    seed: int = 42,
) -> Dict[str, float]:
    """Cross-validated L2-regularized logistic regression (pure SciPy/NumPy) for leakage checks."""
    y_arr = np.asarray(y, dtype=np.float64)
    n_samples, n_features = X.shape
    X_csr = sparse.csr_matrix(X, dtype=np.float64)

    rng = np.random.default_rng(seed)
    # Stratified fold assignment for binary labels
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    folds = np.zeros(n_samples, dtype=np.int64)
    for k, idx in enumerate(pos_idx):
        folds[idx] = k % n_folds
    for k, idx in enumerate(neg_idx):
        folds[idx] = k % n_folds

    oof_probs = np.zeros(n_samples, dtype=np.float64)

    for fold in range(n_folds):
        val_mask = folds == fold
        tr_mask = ~val_mask
        X_tr = X_csr[tr_mask]
        y_tr = y_arr[tr_mask]
        X_va = X_csr[val_mask]
        n_tr = X_tr.shape[0]

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            logits = np.clip(X_tr.dot(w) + b, -30.0, 30.0)
            # Numerically stable binary cross-entropy
            loss_data = np.mean(np.logaddexp(0.0, logits) - y_tr * logits)
            loss = float(loss_data + 0.5 * (l2_reg / n_tr) * np.dot(w, w))
            probs = 1.0 / (1.0 + np.exp(-logits))
            diff = (probs - y_tr) / n_tr
            grad_w = np.asarray(X_tr.T.dot(diff)).ravel() + (l2_reg / n_tr) * w
            grad_b = float(np.sum(diff))
            return loss, np.append(grad_w, grad_b)

        init = np.zeros(n_features + 1, dtype=np.float64)
        res = optimize.minimize(
            loss_and_grad,
            init,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 200},
        )
        w_hat, b_hat = res.x[:-1], res.x[-1]
        va_logits = np.clip(X_va.dot(w_hat) + b_hat, -30.0, 30.0)
        oof_probs[val_mask] = 1.0 / (1.0 + np.exp(-va_logits))

    pred_mask = oof_probs >= 0.5
    return {
        "cv_auroc": auroc(y_arr, oof_probs),
        "cv_wracc": wracc(y_arr, pred_mask.astype(np.float64)),
        "cv_accuracy": float(np.mean(pred_mask == (y_arr == 1))),
    }


def emm_slope_summary(
    y: np.ndarray,
    treatment: np.ndarray,
    subgroup_mask: np.ndarray,
    nuisance: np.ndarray | None = None,
) -> Dict[str, float]:
    """Estimate mean shift and causal treatment slope inside vs. outside subgroup S*."""
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(treatment, dtype=np.float64)
    s_mask = np.asarray(subgroup_mask, dtype=bool)

    def _fit_slope(mask: np.ndarray) -> float:
        cols = [np.ones(int(np.sum(mask)), dtype=np.float64), t_arr[mask]]
        if nuisance is not None:
            z = np.asarray(nuisance, dtype=np.float64)
            if z.ndim == 1:
                z = z[:, None]
            cols.append(z[mask])
        design = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(design, y_arr[mask], rcond=None)
        return float(coef[1])

    slope_global = _fit_slope(np.ones(len(y_arr), dtype=bool))
    slope_in = _fit_slope(s_mask)
    slope_out = _fit_slope(~s_mask)

    mean_in = float(np.mean(y_arr[s_mask]))
    mean_out = float(np.mean(y_arr[~s_mask]))
    wracc_mean = wracc(y_arr, s_mask.astype(np.float64))

    return {
        "mean_in": mean_in,
        "mean_out": mean_out,
        "mean_diff": mean_in - mean_out,
        "wracc_on_y": wracc_mean,
        "slope_global": slope_global,
        "slope_in": slope_in,
        "slope_out": slope_out,
        "slope_diff": slope_in - slope_out,
    }
