"""Training and evaluation loop for SQRT across WRAcc, Nuisance-Conditioned, and Perturbation EMM tasks."""

from __future__ import annotations

import copy
import time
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
    correlation_emm_loss,
    cost_sparsity_loss,
    description_diversity_loss,
    nuisance_conditioned_loss,
    perturbation_emm_loss,
    set_wracc_loss,
    slot_diversity_loss,
    wracc_loss,
)
from sqrt_sd.models.mdl import compute_subgroup_list_mdl, evaluate_mdl_addition
from sqrt_sd.models.rule_extraction import (
    ExtractedRule,
    RelationalClause,
    evaluate_relational_clause,
    extract_subgroup_rules,
    prune_relational_clause,
)
from sqrt_sd.models.sqrt import SQRTConfig, SQRTModel


@dataclass
class TrainConfig:
    """Optimization and regularization settings for SQRT."""

    objective: str = "wracc"  # "wracc" | "set_wracc" | "nuisance" | "emm" | "corr_emm"
    emm_direction: str = "abs"  # for corr_emm: "abs" | "higher" | "lower"
    epochs: int = 80
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-4
    bce_weight: float = 0.05
    overlap_gamma: float = 0.5   # DSSD multiplicative overlap parameter in [0, 1] (0=CN2, 0.5=DSSD, 1=independent)
    desc_div_weight: float = 0.0  # Description-based diversity penalty over witem profiles
    orth_weight: float = 0.25
    cost_weight: float = 0.0
    entropy_weight: float = 0.01
    div_weight: float = 0.0      # Legacy slot cosine overlap (superseded by set_wracc overlap_gamma)
    seed: int = 42
    device: str = "cpu"
    patience: int = 25
    sparse_warmup_epochs: int = 12  # Smooth softmax cross-attn warmup before snapping to sparse Entmax/Sparsemax
    use_cosine_lr: bool = False     # Optional cosine LR decay (disabled by default to avoid choking saddle escapes)
    num_restarts: int = 1           # Optional validation-selected restarts (strictly no test peeking)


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
    token_val_scores = np.zeros((n, k_slots, max_len), dtype=np.float32)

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
        token_val_scores[start:end, :, :b_len] = out.token_val_scores.cpu().numpy()

    return {
        "memberships": memberships[inv_order],
        "cross_attn": cross_attn[inv_order],
        "rollout_attn": rollout_attn[inv_order],
        "token_val_scores": token_val_scores[inv_order],
        "max_len": np.array(max_len),
    }


def _eval_split_score(
    objective: str,
    memberships: np.ndarray,
    y: np.ndarray,
    y_resid: Optional[np.ndarray] = None,
    treatment: Optional[np.ndarray] = None,
    overlap_gamma: float = 0.5,
) -> float:
    """Scalar validation selection criterion aligned with the active objective."""
    if objective == "set_wracc":
        s_t = torch.as_tensor(memberships, dtype=torch.float32)
        y_t = torch.as_tensor(y, dtype=torch.float32)
        return float(-set_wracc_loss(s_t, y_t, overlap_gamma=overlap_gamma).item())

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
        elif objective == "corr_emm":
            assert treatment is not None
            s_t = torch.as_tensor(s_k[:, None], dtype=torch.float32)
            y1_t = torch.as_tensor(y, dtype=torch.float32)
            y2_t = torch.as_tensor(treatment, dtype=torch.float32)
            loss_c, _ = correlation_emm_loss(s_t, y1_t, y2_t, direction="abs")
            scores.append(float(-loss_c.item()))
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
    sample_weights: Optional[np.ndarray] = None,
    prev_vocab_profiles: Optional[np.ndarray] = None,
    prune_rules: bool = True,
) -> Dict[str, object]:
    """Train SQRT end-to-end on train_idx, select best epoch on val_idx, and evaluate on test_idx."""
    if train_cfg.num_restarts > 1:
        best_run: Optional[Dict[str, object]] = None
        best_v = -1e18
        for r_idx in range(train_cfg.num_restarts):
            sub_cfg = copy.deepcopy(train_cfg)
            sub_cfg.num_restarts = 1
            sub_cfg.seed = train_cfg.seed + 1009 * r_idx
            run = train_and_evaluate_sqrt(
                dataset=dataset,
                model_cfg=model_cfg,
                train_cfg=sub_cfg,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                true_witems=true_witems,
                sample_weights=sample_weights,
                prev_vocab_profiles=prev_vocab_profiles,
                prune_rules=prune_rules,
            )
            v_sc = float(run.get("best_val_score", -1e18))
            if v_sc > best_v:
                best_v = v_sc
                best_run = run
        assert best_run is not None
        return best_run

    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    device = select_device(train_cfg.device)

    model = SQRTModel(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, train_cfg.epochs),
            eta_min=train_cfg.lr * 0.05,
        )
        if train_cfg.use_cosine_lr
        else None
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
    if sample_weights is not None:
        tr_tensors["sample_weights"] = torch.as_tensor(
            sample_weights[train_idx], dtype=torch.float32, device=device
        )
    prev_prof_t: Optional[torch.Tensor] = None
    if prev_vocab_profiles is not None and len(prev_vocab_profiles) > 0:
        prev_prof_t = torch.as_tensor(prev_vocab_profiles, dtype=torch.float32, device=device)

    n_train = len(train_idx)
    rng = np.random.default_rng(train_cfg.seed)

    best_val_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0

    need_rollout_train = (
        (train_cfg.cost_weight > 0.0)
        or (train_cfg.desc_div_weight > 0.0 and (model_cfg.num_subgroups > 1 or prev_prof_t is not None))
    )

    for epoch in range(train_cfg.epochs):
        model.train()
        # Smooth softmax warmup prevents sparse Entmax/Sparsemax dead-support at random init
        use_warmup_softmax = (
            model_cfg.pooling_attn != "softmax" and epoch < train_cfg.sparse_warmup_epochs
        )
        pool_override = "softmax" if use_warmup_softmax else None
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
                pooling_attn_override=pool_override,
            )

            if train_cfg.objective == "wracc":
                main_loss = wracc_loss(
                    out.memberships,
                    tr_tensors["y"][b_t],
                    logits=out.logits,
                    bce_weight=train_cfg.bce_weight,
                    sample_weights=tr_tensors.get("sample_weights", None)[b_t]
                    if "sample_weights" in tr_tensors
                    else None,
                )
            elif train_cfg.objective == "set_wracc":
                main_loss = set_wracc_loss(
                    out.memberships,
                    tr_tensors["y"][b_t],
                    overlap_gamma=train_cfg.overlap_gamma,
                )
            elif train_cfg.objective == "nuisance":
                main_loss, _, _ = nuisance_conditioned_loss(
                    out.memberships,
                    tr_tensors["y_resid"][b_t],
                    tr_tensors["nuisance"][b_t],
                    orth_weight=train_cfg.orth_weight,
                    logits=out.logits,
                )
            elif train_cfg.objective == "emm":
                y_target = tr_tensors["y_resid"][b_t] if "y_resid" in tr_tensors else tr_tensors["y"][b_t]
                main_loss, _ = perturbation_emm_loss(
                    out.memberships,
                    y_target,
                    tr_tensors["treatment"][b_t],
                )
            elif train_cfg.objective == "corr_emm":
                main_loss, _ = correlation_emm_loss(
                    out.memberships,
                    tr_tensors["y"][b_t],
                    tr_tensors["treatment"][b_t],
                    direction=train_cfg.emm_direction,
                )
            else:
                raise ValueError(f"Unknown objective: {train_cfg.objective}")

            reg_loss = torch.zeros((), device=device, dtype=out.memberships.dtype)
            if train_cfg.cost_weight > 0.0:
                reg_loss = reg_loss + train_cfg.cost_weight * cost_sparsity_loss(
                    out.rollout_attn,
                    tr_tensors["token_costs"][b_t, :b_len],
                )
            if train_cfg.entropy_weight > 0.0 and not use_warmup_softmax:
                reg_loss = reg_loss + train_cfg.entropy_weight * attention_entropy_loss(out.cross_attn)
            if train_cfg.div_weight > 0.0 and model_cfg.num_subgroups > 1:
                reg_loss = reg_loss + train_cfg.div_weight * slot_diversity_loss(out.memberships)
            if train_cfg.desc_div_weight > 0.0 and model_cfg.num_subgroups > 1:
                reg_loss = reg_loss + train_cfg.desc_div_weight * description_diversity_loss(
                    out.rollout_attn,
                    tr_tensors["token_ids"][b_t, :b_len],
                    tr_tensors["attention_mask"][b_t, :b_len],
                    vocab_size=model_cfg.vocab_size,
                    memberships=out.memberships,
                )
            if train_cfg.desc_div_weight > 0.0 and prev_prof_t is not None:
                # Penalize cosine^2 similarity between current slot's witem profile and previously discovered rules
                w_cur = out.rollout_attn[:, 0, :] * tr_tensors["attention_mask"][b_t, :b_len].to(
                    out.rollout_attn.dtype
                )
                w_cur = w_cur * out.memberships[:, 0].detach().clamp(min=0.05)[:, None]
                prof = out.rollout_attn.new_zeros((model_cfg.vocab_size,))
                prof.scatter_add_(0, tr_tensors["token_ids"][b_t, :b_len].reshape(-1), w_cur.reshape(-1))
                prof = prof[1:]
                prof_norm = prof / prof.norm(p=2).clamp(min=1e-6)
                cos_prev = torch.matmul(prev_prof_t, prof_norm)
                reg_loss = reg_loss + train_cfg.desc_div_weight * (cos_prev * cos_prev).mean()

            loss = main_loss + reg_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        # Validation evaluation
        val_preds = predict_sqrt(
            model,
            dataset,
            val_idx,
            batch_size=32,
            device=device,
            compute_rollout=need_rollout_train,
        )
        if sample_weights is not None and train_cfg.objective == "wracc":
            sw_va = sample_weights[val_idx].astype(np.float64)
            y_va = dataset.y[val_idx].astype(np.float64)
            sw_sum = max(float(sw_va.sum()), 1e-8)
            y_bar_w = float(np.sum(sw_va * y_va) / sw_sum)
            val_score = float(
                np.max(np.sum(val_preds["memberships"] * (sw_va * (y_va - y_bar_w))[:, None], axis=0) / sw_sum)
            )
        else:
            val_score = _eval_split_score(
                train_cfg.objective,
                val_preds["memberships"],
                dataset.y[val_idx],
                y_resid=y_resid_va,
                treatment=dataset.treatment[val_idx] if dataset.treatment is not None else None,
                overlap_gamma=train_cfg.overlap_gamma,
            )
        # Apply cost penalty to validation selection as well when soft language bias is active
        if train_cfg.cost_weight > 0.0:
            max_l = int(val_preds["max_len"])
            val_costs = dataset.token_costs[val_idx, :max_l]
            mean_cost = float((val_preds["rollout_attn"] * val_costs[:, None, :]).sum(axis=-1).mean())
            val_score = val_score - train_cfg.cost_weight * mean_cost

        if not use_warmup_softmax:
            if val_score > best_val_score + 1e-5:
                best_val_score = val_score
                best_state = copy.deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= train_cfg.patience:
                    break
        elif best_val_score == -1e9:
            # Keep a valid fallback state if total epochs <= sparse_warmup_epochs
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_preds = predict_sqrt(model, dataset, test_idx, batch_size=32, device=device, compute_rollout=True)

    # Pick best subgroup slot on validation set for reporting single-slot metrics
    val_preds_best = predict_sqrt(model, dataset, val_idx, batch_size=32, device=device, compute_rollout=False)
    slot_eval_obj = "wracc" if train_cfg.objective == "set_wracc" else train_cfg.objective
    slot_scores = [
        _eval_split_score(
            slot_eval_obj,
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
    tok_te = dataset.token_ids[test_idx, :max_l_te]
    ent_te = dataset.entity_ids[test_idx, :max_l_te]
    msk_te = dataset.attention_mask[test_idx, :max_l_te]
    edg_te = dataset.edge_matrix[test_idx, :max_l_te, :max_l_te]

    # Extract rules using training-set rollouts & prune strictly on training data (zero test leakage!)
    tr_preds_final = predict_sqrt(model, dataset, train_idx, batch_size=32, device=device, compute_rollout=True)
    max_l_tr = int(tr_preds_final["max_len"])
    tok_tr = dataset.token_ids[train_idx, :max_l_tr]
    ent_tr = dataset.entity_ids[train_idx, :max_l_tr]
    msk_tr = dataset.attention_mask[train_idx, :max_l_tr]
    edg_tr = dataset.edge_matrix[train_idx, :max_l_tr, :max_l_tr]

    y_extract = y_resid_tr if (train_cfg.objective == "nuisance" and y_resid_tr is not None) else dataset.y[train_idx]
    sw_extract = sample_weights[train_idx] if sample_weights is not None else None
    # Compute baseline-centered additive logit contribution per token:
    #   delta_phi_{k, i}(x) = alpha_{k, i}(x) * (w_k^T v_i - v_bar_neg_k)
    # Invariant to slot_bias shifts and provably immune to zero-value attention sinks!
    tr_cross = tr_preds_final["cross_attn"]
    tr_vscores = tr_preds_final["token_val_scores"]
    tr_s = tr_preds_final["memberships"]
    delta_phi = np.zeros_like(tr_cross)
    for k_idx in range(tr_s.shape[1]):
        inact = tr_s[:, k_idx] < 0.5
        if np.any(inact):
            pooled_neg = (tr_cross[inact, k_idx, :] * tr_vscores[inact, k_idx, :]).sum(axis=-1)
            v_bar_neg = float(pooled_neg.mean())
        else:
            v_bar_neg = 0.0
        delta_phi[:, k_idx, :] = tr_cross[:, k_idx, :] * (tr_vscores[:, k_idx, :] - v_bar_neg)

    rules: List[ExtractedRule] = extract_subgroup_rules(
        vocab=dataset.vocab,
        token_ids=tok_tr,
        attention_mask=msk_tr,
        memberships=tr_s,
        rollout_attn=tr_preds_final["rollout_attn"],
        edge_matrix=edg_tr,
        entity_ids=ent_tr,
        cross_attn=delta_phi,
        y_train=y_extract if train_cfg.objective not in ("emm", "corr_emm") else None,
        sample_weights=sw_extract,
    )

    if prune_rules and train_cfg.objective in ("wracc", "set_wracc", "nuisance"):
        y_prune = y_resid_tr if (train_cfg.objective == "nuisance" and y_resid_tr is not None) else dataset.y[train_idx]
        sw_prune = sample_weights[train_idx] if sample_weights is not None else None
        for r_obj in rules:
            if r_obj.clause is not None and len(r_obj.clause.atom_literals) > 1:
                pruned = prune_relational_clause(
                    r_obj.clause,
                    vocab=dataset.vocab,
                    token_ids=tok_tr,
                    entity_ids=ent_tr,
                    edge_matrix=edg_tr,
                    attention_mask=msk_tr,
                    y=y_prune,
                    sample_weights=sw_prune,
                )
                r_obj.clause = pruned
                r_obj.clause_string = pruned.format_clause()
                r_obj.witems = [lit[4] for lit in pruned.atom_literals]
                r_obj.rule_string = " AND ".join(r_obj.witems) if r_obj.witems else "<EMPTY>"

    best_rule = rules[best_slot]

    # Evaluate every extracted variable-bound relational clause as a hard logical query on test data
    all_subgroups: List[Dict[str, object]] = []
    soft_masks = test_preds["memberships"] >= 0.5  # (N_te, K)
    for r_obj in rules:
        k = r_obj.slot_index
        sm = soft_masks[:, k]
        hard_mask = (
            evaluate_relational_clause(r_obj.clause, dataset.vocab, tok_te, ent_te, edg_te, msk_te)
            if r_obj.clause is not None
            else np.zeros(len(test_idx), dtype=bool)
        )
        all_subgroups.append(
            {
                "slot": k,
                "soft_coverage": float(sm.mean()),
                "soft_count": int(sm.sum()),
                "soft_pos_count": int(y_test[sm].sum()) if train_cfg.objective not in ("emm", "corr_emm") else 0,
                "soft_wracc": wracc(y_test, sm.astype(np.float64)),
                "hard_coverage": float(hard_mask.mean()),
                "hard_count": int(hard_mask.sum()),
                "hard_pos_count": int(y_test[hard_mask].sum()) if train_cfg.objective not in ("emm", "corr_emm") else 0,
                "hard_wracc": wracc(y_test, hard_mask.astype(np.float64)),
                "soft_hard_fidelity": float(np.mean(sm == hard_mask)),
                "clause": r_obj.clause_string,
                "witems": r_obj.witems,
            }
        )

    best_sg = all_subgroups[best_slot]

    # Set-level overlap & union metrics across all K slots
    union_mask = np.any(soft_masks, axis=1)
    k_slots = model_cfg.num_subgroups
    pair_jacc: List[float] = []
    for k1 in range(k_slots):
        for k2 in range(k1 + 1, k_slots):
            pair_jacc.append(jaccard_index(soft_masks[:, k1], soft_masks[:, k2]))

    metrics: Dict[str, object] = {
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "num_subgroups": k_slots,
        "best_slot": best_slot,
        "test_coverage": float(s_test_bin.mean()),
        "test_wracc": wracc(y_test, s_test_bin.astype(np.float64)),
        "test_soft_wracc": wracc(y_test, s_test.astype(np.float64)),
        "test_hard_rule_wracc": best_sg["hard_wracc"],
        "test_hard_rule_coverage": best_sg["hard_coverage"],
        "test_soft_hard_fidelity": best_sg["soft_hard_fidelity"],
        "set_union_coverage": float(union_mask.mean()),
        "set_union_wracc": wracc(y_test, union_mask.astype(np.float64)),
        "set_mean_pairwise_jaccard": float(np.mean(pair_jacc)) if pair_jacc else 0.0,
        "extracted_rule": best_rule.rule_string,
        "extracted_clause": best_rule.clause_string,
        "extracted_witems": best_rule.witems,
        "extracted_rule_len": len(best_rule.witems),
        "extracted_witem_scores": best_rule.witem_scores,
        "all_subgroups": all_subgroups,
        "mean_rollout_cost": float(
            (test_preds["rollout_attn"][:, best_slot, :] * dataset.token_costs[test_idx, :max_l_te])
            .sum(axis=-1)
            .mean()
        ),
    }

    if train_cfg.objective not in ("emm", "corr_emm"):
        metrics["test_auroc"] = auroc(y_test, s_test)

    if model.agg_mix_logits is not None:
        with torch.no_grad():
            aw = torch.softmax(model.agg_mix_logits[best_slot], dim=-1).cpu().numpy()
        metrics["agg_weights"] = {
            "existential": round(float(aw[0]), 3),
            "mean": round(float(aw[1]), 3),
            "sum": round(float(aw[2]), 3),
        }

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

    if train_cfg.objective == "corr_emm" and dataset.treatment is not None:
        y2_te = dataset.treatment[test_idx]
        if s_test_bin.sum() >= 5 and (~s_test_bin).sum() >= 5:
            r_in = float(np.corrcoef(y_test[s_test_bin], y2_te[s_test_bin])[0, 1])
            r_out = float(np.corrcoef(y_test[~s_test_bin], y2_te[~s_test_bin])[0, 1])
            r_all = float(np.corrcoef(y_test, y2_te)[0, 1])
            metrics["test_corr_in"] = round(r_in, 4)
            metrics["test_corr_out"] = round(r_out, 4)
            metrics["test_corr_global"] = round(r_all, 4)
            metrics["test_corr_diff"] = round(r_in - r_out, 4)
            metrics["test_corr_emm_score"] = round(
                float(s_test_bin.mean() * (1.0 - s_test_bin.mean()) * abs(r_in - r_out)), 4
            )
        else:
            metrics["test_corr_in"] = 0.0
            metrics["test_corr_out"] = 0.0
            metrics["test_corr_global"] = 0.0
            metrics["test_corr_diff"] = 0.0
            metrics["test_corr_emm_score"] = 0.0

    if true_witems is not None:
        rf1 = rule_recovery_f1(best_rule.witems, true_witems)
        metrics["rule_precision"] = rf1["precision"]
        metrics["rule_recall"] = rf1["recall"]
        metrics["rule_f1"] = rf1["f1"]

    return {"model": model, "metrics": metrics, "rules": rules, "best_val_score": float(best_val_score)}


def train_dssd_subgroup_set(
    dataset: SerializedDataset,
    base_model_cfg: SQRTConfig,
    base_train_cfg: TrainConfig,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    num_subgroups: int = 3,
    overlap_gamma: float = 0.5,
    desc_div_weight: float = 0.05,
    prune_rules: bool = True,
    cover_by: str = "hard_rule",  # "hard_rule" | "soft"
    use_mdl_stopping: bool = False,
    mdl_min_gain_bits: float = 0.0,
    mdl_restarts: int = 2,
) -> Dict[str, object]:
    """Diverse Subgroup Set Discovery (DSSD / CN2-SD multiplicative covering) with optional MDL stopping.

    Discovers up to `num_subgroups` relational subgroups with overlap controlled by
    `overlap_gamma` in [0, 1] (van Leeuwen & Knobbe, 2012; Lavrač et al., 2004):
      - When `use_mdl_stopping=True` (Proença et al., 2021 SSD++), each round's candidate
        pruned relational clause is accepted ONLY if it strictly compresses the subgroup list
        under exact Bayesian/MDL code length (on train and, when disjoint, validation),
        automatically choosing K_hat in 0..num_subgroups and returning 0 rules on pure noise.
    """
    n_total = len(dataset.y)
    weights = np.ones(n_total, dtype=np.float32)
    prev_profiles: List[np.ndarray] = []

    models: List[SQRTModel] = []
    subgroups: List[Dict[str, object]] = []
    accepted_clauses: List[RelationalClause] = []
    accepted_train_masks: List[np.ndarray] = []
    accepted_val_masks: List[np.ndarray] = []
    soft_test_masks: List[np.ndarray] = []
    hard_test_masks: List[np.ndarray] = []

    y_tr = dataset.y[train_idx]
    y_va = dataset.y[val_idx]
    y_te = dataset.y[test_idx]
    all_idx = np.arange(n_total, dtype=np.int64)
    vocab_size = len(dataset.vocab) - 1  # exclude <PAD>
    val_is_disjoint = len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0

    max_l_tr = max(1, int(dataset.lengths[train_idx].max()))
    tok_tr = dataset.token_ids[train_idx, :max_l_tr]
    ent_tr = dataset.entity_ids[train_idx, :max_l_tr]
    msk_tr = dataset.attention_mask[train_idx, :max_l_tr]
    edg_tr = dataset.edge_matrix[train_idx, :max_l_tr, :max_l_tr]

    max_l_va = max(1, int(dataset.lengths[val_idx].max()))
    tok_va = dataset.token_ids[val_idx, :max_l_va]
    ent_va = dataset.entity_ids[val_idx, :max_l_va]
    msk_va = dataset.attention_mask[val_idx, :max_l_va]
    edg_va = dataset.edge_matrix[val_idx, :max_l_va, :max_l_va]

    max_l_te = max(1, int(dataset.lengths[test_idx].max()))
    tok_te = dataset.token_ids[test_idx, :max_l_te]
    ent_te = dataset.entity_ids[test_idx, :max_l_te]
    msk_te = dataset.attention_mask[test_idx, :max_l_te]
    edg_te = dataset.edge_matrix[test_idx, :max_l_te, :max_l_te]

    stopped_early = False
    stop_reason = "reached_max_subgroups"
    t_loop_start = time.perf_counter()
    round_history: List[Dict[str, object]] = []

    for k in range(num_subgroups):
        m_cfg = copy.deepcopy(base_model_cfg)
        m_cfg.num_subgroups = 1
        prev_arr = np.stack(prev_profiles, axis=0) if prev_profiles else None

        n_attempts = max(1, mdl_restarts) if use_mdl_stopping else 1
        accepted_round = False
        chosen_res = None
        chosen_hm_tr = None
        chosen_hm_va = None
        mdl_gain_tr = 0.0
        mdl_gain_va = 0.0
        last_reason = ""

        for attempt in range(n_attempts):
            t_cfg = copy.deepcopy(base_train_cfg)
            t_cfg.objective = "wracc"
            t_cfg.seed = base_train_cfg.seed + 101 * k + 503 * attempt
            t_cfg.desc_div_weight = desc_div_weight if k > 0 else 0.0

            res = train_and_evaluate_sqrt(
                dataset=dataset,
                model_cfg=m_cfg,
                train_cfg=t_cfg,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                sample_weights=weights,
                prev_vocab_profiles=prev_arr,
                prune_rules=prune_rules,
            )
            rule_k: ExtractedRule = res["rules"][0]

            hm_tr = (
                evaluate_relational_clause(rule_k.clause, dataset.vocab, tok_tr, ent_tr, edg_tr, msk_tr)
                if rule_k.clause is not None
                else np.zeros(len(train_idx), dtype=bool)
            )
            hm_va = (
                evaluate_relational_clause(rule_k.clause, dataset.vocab, tok_va, ent_va, edg_va, msk_va)
                if rule_k.clause is not None
                else np.zeros(len(val_idx), dtype=bool)
            )

            if not use_mdl_stopping:
                accepted_round = True
                chosen_res, chosen_hm_tr, chosen_hm_va = res, hm_tr, hm_va
                break

            if rule_k.clause is None or len(rule_k.clause.atom_literals) == 0:
                last_reason = "empty_candidate_clause"
                continue

            acc_tr, gain_tr, _ = evaluate_mdl_addition(
                accepted_clauses,
                accepted_train_masks,
                rule_k.clause,
                hm_tr,
                y_tr,
                vocab_size=vocab_size,
                min_gain_bits=mdl_min_gain_bits,
            )
            acc_va = True
            gain_va = 0.0
            if val_is_disjoint:
                acc_va, gain_va, _ = evaluate_mdl_addition(
                    accepted_clauses,
                    accepted_val_masks,
                    rule_k.clause,
                    hm_va,
                    y_va,
                    vocab_size=vocab_size,
                    min_gain_bits=0.0,
                )
            mdl_gain_tr, mdl_gain_va = gain_tr, gain_va
            if acc_tr and acc_va:
                accepted_round = True
                chosen_res, chosen_hm_tr, chosen_hm_va = res, hm_tr, hm_va
                break
            last_reason = (
                f"mdl_rejected_round_{k+1} (train_gain={gain_tr:.2f}b, val_gain={gain_va:.2f}b)"
            )

        if not accepted_round:
            stopped_early = True
            stop_reason = last_reason or f"mdl_rejected_round_{k+1}"
            round_history.append(
                {
                    "round": k + 1,
                    "accepted": False,
                    "k_found_so_far": len(subgroups),
                    "cum_time_sec": round(time.perf_counter() - t_loop_start, 2),
                }
            )
            break

        assert chosen_res is not None and chosen_hm_tr is not None and chosen_hm_va is not None
        res = chosen_res
        hm_tr = chosen_hm_tr
        hm_va = chosen_hm_va
        model_k: SQRTModel = res["model"]
        rule_k = res["rules"][0]

        models.append(model_k)
        if rule_k.clause is not None:
            accepted_clauses.append(rule_k.clause)
            accepted_train_masks.append(hm_tr)
            accepted_val_masks.append(hm_va)

        # Compute full-dataset memberships & training rollout profile for multiplicative weight update
        full_preds = predict_sqrt(model_k, dataset, all_idx, batch_size=64, device=select_device(t_cfg.device))
        s_all = full_preds["memberships"][:, 0]
        s_te = s_all[test_idx]
        sm_te = s_te >= 0.5
        soft_test_masks.append(sm_te)

        hm_te = (
            evaluate_relational_clause(rule_k.clause, dataset.vocab, tok_te, ent_te, edg_te, msk_te)
            if rule_k.clause is not None
            else np.zeros(len(test_idx), dtype=bool)
        )
        hard_test_masks.append(hm_te)

        sg_info = dict(res["metrics"]["all_subgroups"][0])
        sg_info["slot"] = k
        sg_info["mdl_gain_train_bits"] = round(float(mdl_gain_tr), 2)
        sg_info["mdl_gain_val_bits"] = round(float(mdl_gain_va), 2)
        sg_info["test_memberships"] = sm_te.astype(int).tolist()
        subgroups.append(sg_info)

        union_h_now = np.any(np.stack(hard_test_masks, axis=1), axis=1)
        round_history.append(
            {
                "round": k + 1,
                "accepted": True,
                "k_found_so_far": len(subgroups),
                "cum_time_sec": round(time.perf_counter() - t_loop_start, 2),
                "hard_union_wracc": round(float(wracc(y_te, union_h_now.astype(np.float64))), 4),
            }
        )

        # Record normalized training witem profile for description diversity in subsequent rounds
        tr_max_l = int(full_preds["max_len"])
        prof = np.zeros(len(dataset.vocab), dtype=np.float64)
        for i in train_idx:
            valid = dataset.attention_mask[i, :tr_max_l]
            toks = dataset.token_ids[i, :tr_max_l][valid]
            w_r = full_preds["rollout_attn"][i, 0, :tr_max_l][valid] * max(float(s_all[i]), 0.05)
            np.add.at(prof, toks, w_r)
        prof_no_pad = prof[1:]
        norm = float(np.linalg.norm(prof_no_pad))
        if norm > 1e-8:
            prev_profiles.append((prof_no_pad / norm).astype(np.float32))

        # Multiplicative weight update on positive examples: w_i <- w_i * overlap_gamma^{cover_i}
        if cover_by == "hard_rule" and rule_k.clause is not None and len(rule_k.clause.atom_literals) > 0:
            max_l_all = int(full_preds["max_len"])
            hm_all = evaluate_relational_clause(
                rule_k.clause,
                dataset.vocab,
                dataset.token_ids[:, :max_l_all],
                dataset.entity_ids[:, :max_l_all],
                dataset.edge_matrix[:, :max_l_all, :max_l_all],
                dataset.attention_mask[:, :max_l_all],
            ).astype(np.float32)
            cov_frac = float(hm_all.mean())
            cover_signal = hm_all if (0.01 < cov_frac < 0.99) else s_all
        else:
            cover_signal = s_all

        is_pos_all = dataset.y > 0.5
        if overlap_gamma <= 1e-6:
            covered_pos = is_pos_all & (cover_signal >= 0.5)
            weights = np.where(covered_pos, 0.0, weights).astype(np.float32)
        elif overlap_gamma < 1.0 - 1e-6:
            disc = np.where(is_pos_all, np.power(overlap_gamma, cover_signal), 1.0)
            weights = (weights * disc).astype(np.float32)

    k_found = len(subgroups)
    if k_found > 0:
        soft_mat = np.stack(soft_test_masks, axis=1)  # (N_te, K_found)
        hard_mat = np.stack(hard_test_masks, axis=1)
        union_soft = np.any(soft_mat, axis=1)
        union_hard = np.any(hard_mat, axis=1)
    else:
        soft_mat = np.zeros((len(test_idx), 0), dtype=bool)
        hard_mat = np.zeros((len(test_idx), 0), dtype=bool)
        union_soft = np.zeros(len(test_idx), dtype=bool)
        union_hard = np.zeros(len(test_idx), dtype=bool)

    pair_jacc: List[float] = []
    pair_hard_jacc: List[float] = []
    for k1 in range(k_found):
        for k2 in range(k1 + 1, k_found):
            pair_jacc.append(jaccard_index(soft_mat[:, k1], soft_mat[:, k2]))
            pair_hard_jacc.append(jaccard_index(hard_mat[:, k1], hard_mat[:, k2]))

    final_mdl_test = compute_subgroup_list_mdl(
        accepted_clauses, hard_test_masks, y_te, vocab_size=vocab_size
    )

    return {
        "models": models,
        "subgroups": subgroups,
        "soft_masks": soft_mat,
        "hard_masks": hard_mat,
        "metrics": {
            "max_subgroups": num_subgroups,
            "num_subgroups_found": k_found,
            "overlap_gamma": overlap_gamma,
            "cover_by": cover_by,
            "use_mdl_stopping": use_mdl_stopping,
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
            "test_mdl_total_bits": round(final_mdl_test.total_bits, 2),
            "test_mdl_compression_gain_bits": round(final_mdl_test.compression_gain_bits, 2),
            "set_union_coverage": float(union_soft.mean()),
            "set_union_wracc": wracc(y_te, union_soft.astype(np.float64)),
            "set_hard_union_coverage": float(union_hard.mean()),
            "set_hard_union_wracc": wracc(y_te, union_hard.astype(np.float64)),
            "set_mean_pairwise_jaccard": float(np.mean(pair_jacc)) if pair_jacc else 0.0,
            "set_mean_hard_pairwise_jaccard": float(np.mean(pair_hard_jacc)) if pair_hard_jacc else 0.0,
            "round_history": round_history,
            "all_subgroups": [
                {k: v for k, v in sg.items() if k != "test_memberships"} for sg in subgroups
            ],
        },
    }
