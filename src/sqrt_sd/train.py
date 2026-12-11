"""Training and evaluation loop for SQRT across WRAcc, Nuisance-Conditioned, and Perturbation EMM tasks."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge

from sqrt_sd.data.witemizer import SerializedDataset
from sqrt_sd.metrics.subgroup import (
    auroc,
    emm_slope_summary,
    jaccard_index,
    normalized_mutual_info,
    rule_recovery_f1,
    wracc,
)
from sqrt_sd.models.losses import (
    attention_entropy_loss,
    cost_sparsity_loss,
    nuisance_conditioned_loss,
    perturbation_emm_loss,
    slot_diversity_loss,
    wracc_loss,
)
from sqrt_sd.models.rule_extraction import ExtractedRule, extract_subgroup_rules
from sqrt_sd.models.sqrt import SQRTConfig, SQRTModel


@dataclass
class TrainConfig:
    """Optimization and regularization settings for SQRT."""

    objective: str = "wracc"  # "wracc" | "nuisance" | "emm"
    epochs: int = 80
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-4
    bce_weight: float = 0.05
    orth_weight: float = 0.25
    cost_weight: float = 0.0
    entropy_weight: float = 0.01
    div_weight: float = 0.1
    seed: int = 42
    device: str = "cpu"
    patience: int = 25


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fit_nuisance_residuals(
    y_train: np.ndarray,
    z_train: np.ndarray,
    y_eval: np.ndarray,
    z_eval: np.ndarray,
    is_binary_y: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit M_0(y | Z) strictly on training split and return residuals (y - y_hat_0(Z))."""
    z_tr = z_train[:, None] if z_train.ndim == 1 else z_train
    z_ev = z_eval[:, None] if z_eval.ndim == 1 else z_eval
    if is_binary_y:
        clf = LogisticRegression(max_iter=500)
        clf.fit(z_tr, y_train.astype(int))
        p_tr = clf.predict_proba(z_tr)[:, 1]
        p_ev = clf.predict_proba(z_ev)[:, 1]
        return (y_train - p_tr).astype(np.float32), (y_eval - p_ev).astype(np.float32)
    reg = Ridge(alpha=1.0)
    reg.fit(z_tr, y_train)
    return (y_train - reg.predict(z_tr)).astype(np.float32), (y_eval - reg.predict(z_ev)).astype(np.float32)


def _slice_to_tensors(
    dataset: SerializedDataset,
    indices: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    idx = np.asarray(indices, dtype=np.int64)
    max_len = max(1, int(dataset.lengths[idx].max()))
    out = {
        "token_ids": torch.as_tensor(dataset.token_ids[idx, :max_len], dtype=torch.long, device=device),
        "attention_mask": torch.as_tensor(dataset.attention_mask[idx, :max_len], dtype=torch.bool, device=device),
        "edge_matrix": torch.as_tensor(dataset.edge_matrix[idx, :max_len, :max_len], dtype=torch.long, device=device),
        "table_ids": torch.as_tensor(dataset.table_ids[idx, :max_len], dtype=torch.long, device=device),
        "token_costs": torch.as_tensor(dataset.token_costs[idx, :max_len], dtype=torch.float32, device=device),
        "lengths": torch.as_tensor(dataset.lengths[idx], dtype=torch.long, device=device),
        "y": torch.as_tensor(dataset.y[idx], dtype=torch.float32, device=device),
    }
    if dataset.nuisance is not None:
        out["nuisance"] = torch.as_tensor(dataset.nuisance[idx], dtype=torch.float32, device=device)
    if dataset.treatment is not None:
        out["treatment"] = torch.as_tensor(dataset.treatment[idx], dtype=torch.float32, device=device)
    return out


@torch.no_grad()
def predict_sqrt(
    model: SQRTModel,
    dataset: SerializedDataset,
    indices: np.ndarray,
    batch_size: int = 32,
    device: torch.device | str = "cpu",
    compute_rollout: bool = True,
) -> Dict[str, np.ndarray]:
    """Run length-bucketed batched inference with per-batch sequence trimming."""
    dev = torch.device(device)
    model.eval()
    idx = np.asarray(indices, dtype=np.int64)
    n = len(idx)
    max_len = max(1, int(dataset.lengths[idx].max()))
    k_slots = model.config.num_subgroups

    # Sort by length to avoid padding short graphs to a single long outlier
    order = np.argsort(dataset.lengths[idx])
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n)
    sorted_idx = idx[order]

    memberships = np.zeros((n, k_slots), dtype=np.float32)
    cross_attn = np.zeros((n, k_slots, max_len), dtype=np.float32)
    rollout_attn = np.zeros((n, k_slots, max_len), dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_idx = sorted_idx[start:end]
        b_len = max(1, int(dataset.lengths[b_idx].max()))
        tok = torch.as_tensor(dataset.token_ids[b_idx, :b_len], dtype=torch.long, device=dev)
        msk = torch.as_tensor(dataset.attention_mask[b_idx, :b_len], dtype=torch.bool, device=dev)
        edg = torch.as_tensor(dataset.edge_matrix[b_idx, :b_len, :b_len], dtype=torch.long, device=dev)
        tbl = torch.as_tensor(dataset.table_ids[b_idx, :b_len], dtype=torch.long, device=dev)
        out = model(tok, msk, edge_matrix=edg, table_ids=tbl, compute_rollout=compute_rollout)
        memberships[start:end] = out.memberships.cpu().numpy()
        cross_attn[start:end, :, :b_len] = out.cross_attn.cpu().numpy()
        rollout_attn[start:end, :, :b_len] = out.rollout_attn.cpu().numpy()

    return {
        "memberships": memberships[inv_order],
        "cross_attn": cross_attn[inv_order],
        "rollout_attn": rollout_attn[inv_order],
        "max_len": np.array(max_len),
    }


def _eval_split_score(
    objective: str,
    memberships: np.ndarray,
    y: np.ndarray,
    y_resid: Optional[np.ndarray] = None,
    treatment: Optional[np.ndarray] = None,
) -> float:
    """Scalar validation selection criterion aligned with the active objective (best slot)."""
    k_slots = memberships.shape[1]
    scores: List[float] = []
    for k in range(k_slots):
        s_k = memberships[:, k]
        if objective == "wracc":
            scores.append(wracc(y, s_k))
        elif objective == "nuisance":
            assert y_resid is not None
            scores.append(wracc(y_resid, s_k))
        elif objective == "emm":
            assert treatment is not None
            y_target = y_resid if y_resid is not None else y
            s_t = torch.as_tensor(s_k[:, None], dtype=torch.float32)
            y_t = torch.as_tensor(y_target, dtype=torch.float32)
            t_t = torch.as_tensor(treatment, dtype=torch.float32)
            loss_emm, _ = perturbation_emm_loss(s_t, y_t, t_t)
            scores.append(float(-loss_emm.item()))
        else:
            raise ValueError(f"Unknown objective: {objective}")
    return float(max(scores))


def train_and_evaluate_sqrt(
    dataset: SerializedDataset,
    model_cfg: SQRTConfig,
    train_cfg: TrainConfig,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    true_witems: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Train SQRT end-to-end on train_idx, select best epoch on val_idx, and evaluate on test_idx."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    device = select_device(train_cfg.device)

    model = SQRTModel(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    # Fit nuisance baseline strictly on train split if objective uses nuisance residualization
    y_resid_tr: Optional[np.ndarray] = None
    y_resid_va: Optional[np.ndarray] = None
    y_resid_te: Optional[np.ndarray] = None

    if train_cfg.objective in ("nuisance", "emm") and dataset.nuisance is not None:
        is_binary = train_cfg.objective == "nuisance"
        y_resid_tr, y_resid_va = fit_nuisance_residuals(
            dataset.y[train_idx],
            dataset.nuisance[train_idx],
            dataset.y[val_idx],
            dataset.nuisance[val_idx],
            is_binary_y=is_binary,
        )
        _, y_resid_te = fit_nuisance_residuals(
            dataset.y[train_idx],
            dataset.nuisance[train_idx],
            dataset.y[test_idx],
            dataset.nuisance[test_idx],
            is_binary_y=is_binary,
        )

    tr_tensors = _slice_to_tensors(dataset, train_idx, device)
    if y_resid_tr is not None:
        tr_tensors["y_resid"] = torch.as_tensor(y_resid_tr, dtype=torch.float32, device=device)

    n_train = len(train_idx)
    rng = np.random.default_rng(train_cfg.seed)

    best_val_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    need_rollout_train = train_cfg.cost_weight > 0.0

    for epoch in range(train_cfg.epochs):
        model.train()
        # Mild noisy-length bucketing so very long outlier graphs do not inflate short batches
        noisy_len = dataset.lengths[train_idx].astype(np.float64) + rng.normal(0.0, 20.0, size=n_train)
        perm = np.argsort(noisy_len)
        batch_starts = list(range(0, n_train, train_cfg.batch_size))
        rng.shuffle(batch_starts)
        for start in batch_starts:
            b_idx = perm[start : start + train_cfg.batch_size]
            if len(b_idx) < 4:
                continue
            b_t = torch.as_tensor(b_idx, dtype=torch.long, device=device)
            b_len = max(1, int(tr_tensors["lengths"][b_t].max().item()))
            out = model(
                token_ids=tr_tensors["token_ids"][b_t, :b_len],
                attention_mask=tr_tensors["attention_mask"][b_t, :b_len],
                edge_matrix=tr_tensors["edge_matrix"][b_t, :b_len, :b_len],
                table_ids=tr_tensors["table_ids"][b_t, :b_len],
                compute_rollout=need_rollout_train,
            )

            if train_cfg.objective == "wracc":
                main_loss = wracc_loss(
                    out.memberships,
                    tr_tensors["y"][b_t],
                    logits=out.logits,
                    bce_weight=train_cfg.bce_weight,
                )
            elif train_cfg.objective == "nuisance":
                main_loss, _, _ = nuisance_conditioned_loss(
                    out.memberships,
                    tr_tensors["y_resid"][b_t],
                    tr_tensors["nuisance"][b_t],
                    orth_weight=train_cfg.orth_weight,
                )
            elif train_cfg.objective == "emm":
                y_target = tr_tensors["y_resid"][b_t] if "y_resid" in tr_tensors else tr_tensors["y"][b_t]
                main_loss, _ = perturbation_emm_loss(
                    out.memberships,
                    y_target,
                    tr_tensors["treatment"][b_t],
                )
            else:
                raise ValueError(f"Unknown objective: {train_cfg.objective}")

            reg_loss = torch.zeros((), device=device, dtype=out.memberships.dtype)
            if train_cfg.cost_weight > 0.0:
                reg_loss = reg_loss + train_cfg.cost_weight * cost_sparsity_loss(
                    out.rollout_attn,
                    tr_tensors["token_costs"][b_t, :b_len],
                )
            if train_cfg.entropy_weight > 0.0:
                reg_loss = reg_loss + train_cfg.entropy_weight * attention_entropy_loss(out.cross_attn)
            if train_cfg.div_weight > 0.0 and model_cfg.num_subgroups > 1:
                reg_loss = reg_loss + train_cfg.div_weight * slot_diversity_loss(out.memberships)

            loss = main_loss + reg_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        # Validation evaluation
        val_preds = predict_sqrt(
            model,
            dataset,
            val_idx,
            batch_size=32,
            device=device,
            compute_rollout=need_rollout_train,
        )
        val_score = _eval_split_score(
            train_cfg.objective,
            val_preds["memberships"],
            dataset.y[val_idx],
            y_resid=y_resid_va,
            treatment=dataset.treatment[val_idx] if dataset.treatment is not None else None,
        )
        # Apply cost penalty to validation selection as well when soft language bias is active
        if train_cfg.cost_weight > 0.0:
            max_l = int(val_preds["max_len"])
            val_costs = dataset.token_costs[val_idx, :max_l]
            mean_cost = float((val_preds["rollout_attn"] * val_costs[:, None, :]).sum(axis=-1).mean())
            val_score = val_score - train_cfg.cost_weight * mean_cost

        if val_score > best_val_score + 1e-5:
            best_val_score = val_score
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= train_cfg.patience:
                break

    model.load_state_dict(best_state)
    test_preds = predict_sqrt(model, dataset, test_idx, batch_size=32, device=device, compute_rollout=True)

    # Pick best subgroup slot on validation set for reporting single-slot metrics
    val_preds_best = predict_sqrt(model, dataset, val_idx, batch_size=32, device=device, compute_rollout=False)
    slot_scores = [
        _eval_split_score(
            train_cfg.objective,
            val_preds_best["memberships"][:, [k]],
            dataset.y[val_idx],
            y_resid=y_resid_va,
            treatment=dataset.treatment[val_idx] if dataset.treatment is not None else None,
        )
        for k in range(model_cfg.num_subgroups)
    ]
    best_slot = int(np.argmax(slot_scores))

    s_test = test_preds["memberships"][:, best_slot]
    s_test_bin = s_test >= 0.5
    y_test = dataset.y[test_idx]

    max_l_te = int(test_preds["max_len"])
    rules: List[ExtractedRule] = extract_subgroup_rules(
        vocab=dataset.vocab,
        token_ids=dataset.token_ids[test_idx, :max_l_te],
        attention_mask=dataset.attention_mask[test_idx, :max_l_te],
        memberships=test_preds["memberships"],
        rollout_attn=test_preds["rollout_attn"],
    )
    best_rule = rules[best_slot]

    metrics: Dict[str, object] = {
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "best_slot": best_slot,
        "test_coverage": float(s_test_bin.mean()),
        "test_wracc": wracc(y_test, s_test_bin.astype(np.float64)),
        "test_soft_wracc": wracc(y_test, s_test.astype(np.float64)),
        "extracted_rule": best_rule.rule_string,
        "extracted_witems": best_rule.witems,
        "extracted_rule_len": len(best_rule.witems),
        "extracted_witem_scores": best_rule.witem_scores,
        "mean_rollout_cost": float(
            (test_preds["rollout_attn"][:, best_slot, :] * dataset.token_costs[test_idx, :max_l_te])
            .sum(axis=-1)
            .mean()
        ),
    }

    if train_cfg.objective != "emm":
        metrics["test_auroc"] = auroc(y_test, s_test)

    if y_resid_te is not None:
        metrics["test_resid_wracc"] = wracc(y_resid_te, s_test_bin.astype(np.float64))

    if dataset.subgroup_mask is not None:
        s_true = dataset.subgroup_mask[test_idx]
        metrics["test_jaccard_S_star"] = jaccard_index(s_test_bin, s_true)
        metrics["test_auroc_S_star"] = auroc(s_true.astype(int), s_test)

    if dataset.nuisance is not None:
        nmi_vals = {}
        for j, name in enumerate(dataset.nuisance_names):
            nmi_vals[name] = round(
                normalized_mutual_info(s_test_bin.astype(int), dataset.nuisance[test_idx, j]),
                5,
            )
        metrics["test_nuisance_nmi"] = nmi_vals
        metrics["test_max_nuisance_nmi"] = float(max(nmi_vals.values())) if nmi_vals else 0.0

    if train_cfg.objective == "emm" and dataset.treatment is not None:
        if s_test_bin.sum() >= 5 and (~s_test_bin).sum() >= 5:
            emm_s = emm_slope_summary(
                y=y_test,
                treatment=dataset.treatment[test_idx],
                subgroup_mask=s_test_bin,
                nuisance=dataset.nuisance[test_idx] if dataset.nuisance is not None else None,
            )
            metrics["test_slope_in"] = emm_s["slope_in"]
            metrics["test_slope_out"] = emm_s["slope_out"]
            metrics["test_slope_diff"] = emm_s["slope_diff"]
        else:
            metrics["test_slope_in"] = 0.0
            metrics["test_slope_out"] = 0.0
            metrics["test_slope_diff"] = 0.0

    if true_witems is not None:
        rf1 = rule_recovery_f1(best_rule.witems, true_witems)
        metrics["rule_precision"] = rf1["precision"]
        metrics["rule_recall"] = rf1["recall"]
        metrics["rule_f1"] = rf1["f1"]

    return {"model": model, "metrics": metrics, "rules": rules}
