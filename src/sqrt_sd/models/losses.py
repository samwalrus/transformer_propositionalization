"""Differentiable subgroup discovery, nuisance-invariant, EMM, and language-bias losses."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def wracc_loss(
    memberships: torch.Tensor,
    y: torch.Tensor,
    logits: torch.Tensor | None = None,
    bce_weight: float = 0.0,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Negative differentiable Weighted Relative Accuracy averaged across K subgroup slots.

    Supports optional per-instance multiplicative covering weights `sample_weights`
    (Lavrač et al., 2004 CN2-SD; van Leeuwen & Knobbe, 2012 DSSD):
        WRAcc_w(s_k) = sum_i [ w_i * s_k(x_i) * (y_i - y_bar_w) ] / sum_i w_i
    Wait: for positive-only multiplicative discounting (keeping negative penalty = 1.0),
    pass `sample_weights` directly where positives are discounted by gamma^{c_i} and negatives = 1.0.
    """
    y_f = y.to(memberships.dtype)
    if sample_weights is None:
        y_centered = (y_f - y_f.mean()).unsqueeze(-1)  # (B, 1)
        soft_wracc = (memberships * y_centered).mean(dim=0)  # (K,)
    else:
        # Exact CN2-SD / Lavrač et al. (2004) weighted relative accuracy:
        #   WRAcc_w(s) = sum_i [ w_i * s_i * (y_i - y_bar_w) ] / sum_i w_i
        # Using the weighted mean y_bar_w keeps E_w[y - y_bar_w] == 0 so slots never collapse at init.
        w = sample_weights.to(memberships.dtype)
        w_sum = w.sum().clamp(min=1e-6)
        y_bar_w = (w * y_f).sum() / w_sum
        weighted_diff = (w * (y_f - y_bar_w)).unsqueeze(-1) / w_sum  # (B, 1)
        soft_wracc = (memberships * weighted_diff).sum(dim=0)
    loss = -soft_wracc.mean()
    if bce_weight > 0.0 and logits is not None:
        # Prior-balanced ("WRAcc-aligned") auxiliary BCE weighted by |y_i - y_bar|:
        # positives get weight (1 - y_bar), negatives get weight y_bar.
        # Its Bayes-optimal threshold is P(y=1|x) > y_bar (matching WRAcc), rather than
        # classification accuracy's P(y=1|x) > 0.50, so probabilistic risk cohorts with
        # y_bar < P(y=1|S*) < 0.50 are amplified instead of suppressed.
        y_exp = y_f.unsqueeze(-1).expand_as(logits)
        if sample_weights is None:
            p0 = y_f.mean().clamp(1e-4, 1.0 - 1e-4)
            w_bal = torch.where(y_f > 0.5, 1.0 - p0, p0).unsqueeze(-1)
            bce = (F.binary_cross_entropy_with_logits(logits, y_exp, reduction="none") * w_bal).mean()
            loss = loss + bce_weight * (2.0 * bce)
        else:
            w = sample_weights.to(memberships.dtype)
            w_sum = w.sum().clamp(min=1e-6)
            p0 = ((w * y_f).sum() / w_sum).clamp(1e-4, 1.0 - 1e-4)
            w_bal = torch.where(y_f > 0.5, 1.0 - p0, p0)
            bce_per = F.binary_cross_entropy_with_logits(logits, y_exp, reduction="none").mean(dim=-1)
            loss = loss + bce_weight * (2.0 * (bce_per * w * w_bal).sum() / w_sum)
    return loss


def set_wracc_loss(
    memberships: torch.Tensor,
    y: torch.Tensor,
    overlap_gamma: float = 0.5,
) -> torch.Tensor:
    """Differentiable Diverse Subgroup Set Discovery (DSSD) joint set WRAcc loss.

    Adapts van Leeuwen & Knobbe (2012) multiplicative weighting into a single smooth
    joint objective over all K subgroup slots simultaneously, controlled by `overlap_gamma` in [0, 1]:

      - overlap_gamma = 0.0 (Standard CN2 — zero overlap reward):
            Phi_0(S_i) = 1 - prod_k (1 - s_{i,k})   [probabilistic union]
      - 0 < overlap_gamma < 1 (DSSD / CN2-SD — multiplicative discounting):
            Phi_gamma(S_i) = (1 - gamma^{sum_k s_{i,k}}) / (1 - gamma)
            First coverage earns +1, second +gamma, third +gamma^2, ...
      - overlap_gamma = 1.0 (Independent top-K — full overlap allowed):
            Phi_1(S_i) = sum_k s_{i,k}

    Positive excess (y_i - y_bar)_+ is discounted by Phi_gamma(S_i), while every subgroup
    pays its full individual false-positive cost sum_k s_{i,k} * (y_bar - y_i)_+.
    For K = 1, reduces identically to standard WRAcc for all overlap_gamma in [0, 1].
    """
    if not (0.0 <= overlap_gamma <= 1.0):
        raise ValueError(f"overlap_gamma must be in [0, 1], got {overlap_gamma}")

    y_f = y.to(memberships.dtype)
    diff = y_f - y_f.mean()  # (B,)
    pos_excess = torch.clamp(diff, min=0.0)
    neg_deficit = torch.clamp(-diff, min=0.0)

    count = memberships.sum(dim=-1)  # (B,)
    if memberships.shape[1] == 1 or overlap_gamma >= 1.0 - 1e-6:
        pos_credit = count
    elif overlap_gamma <= 1e-6:
        # Smooth union: 1 - prod_k (1 - s_{i,k})
        pos_credit = 1.0 - torch.prod(1.0 - memberships, dim=-1)
    else:
        pos_credit = (1.0 - torch.exp(count * math.log(overlap_gamma))) / (1.0 - overlap_gamma)

    set_wracc = (pos_credit * pos_excess - count * neg_deficit).mean()
    # Normalize by K so learning rate and regularizer scales stay comparable across K
    return -set_wracc / float(memberships.shape[1])


def description_diversity_loss(
    rollout_attn: torch.Tensor,
    token_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    vocab_size: int,
    memberships: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Description-based diversity penalty (van Leeuwen & Knobbe, 2012) over atomic witem profiles.

    Aggregates each slot's differentiable attention profile over the witem vocabulary
    (weighted by subgroup membership when provided) and penalizes pairwise squared cosine
    similarity so distinct slots characterize the target via different relational concepts.
    """
    bsz, k_slots, seq_len = rollout_attn.shape
    if k_slots <= 1:
        return rollout_attn.new_zeros(())

    weights = rollout_attn * attention_mask[:, None, :].to(rollout_attn.dtype)
    if memberships is not None:
        # Weight each instance by its soft membership so descriptions reflect activating instances
        w_inst = memberships.detach().clamp(min=0.05)  # (B, K)
        weights = weights * w_inst[:, :, None]

    # Scatter token attributions into vocabulary profiles: (K, V)
    profiles = rollout_attn.new_zeros((k_slots, vocab_size))
    flat_tok = token_ids.reshape(-1)  # (B * M,)
    for k in range(k_slots):
        flat_w = weights[:, k, :].reshape(-1)
        profiles[k].scatter_add_(0, flat_tok, flat_w)

    # Exclude <PAD> column 0
    profiles = profiles[:, 1:]
    norms = torch.norm(profiles, p=2, dim=-1, keepdim=True).clamp(min=eps)
    normed = profiles / norms  # (K, V-1)
    gram = torch.matmul(normed, normed.t())  # (K, K)
    eye = torch.eye(k_slots, device=rollout_attn.device, dtype=rollout_attn.dtype)
    off_diag = gram * (1.0 - eye)
    return (off_diag * off_diag).sum() / (k_slots * (k_slots - 1))


def nuisance_conditioned_loss(
    memberships: torch.Tensor,
    y_residual: torch.Tensor,
    nuisance: torch.Tensor,
    orth_weight: float = 0.25,
    logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cross-cutting subgroup discovery objective conditioned on known nuisance covariates Z.

    Maximizes residualized WRAcc using `y_residual = y - M_0(y | Z)` while penalizing
    squared Pearson correlation between the shift-invariant subgroup score (pre-sigmoid
    `logits` when provided) and every column of Z. Computing orthogonality on shift-invariant
    logits prevents the penalty from pushing `slot_bias -> ±inf` to collapse `s_k` to 0 or 1.
    Returns (total_loss, resid_wracc_term, orth_penalty_term).
    """
    r = y_residual.to(memberships.dtype).unsqueeze(-1)  # (B, 1)
    # Note: residuals have zero mean on training data; center per batch for stability
    r_centered = r - r.mean(dim=0, keepdim=True)
    resid_wracc = (memberships * r_centered).mean(dim=0).mean()

    # Squared Pearson correlation between shift-invariant subgroup score (B, K) and each Z_j (B, d_Z)
    z = nuisance.to(memberships.dtype)
    if z.ndim == 1:
        z = z.unsqueeze(-1)
    score_for_orth = logits if logits is not None else memberships
    s_c = score_for_orth - score_for_orth.mean(dim=0, keepdim=True)
    z_c = z - z.mean(dim=0, keepdim=True)
    s_std = torch.sqrt((s_c * s_c).mean(dim=0, keepdim=True) + 1e-6)  # (1, K)
    z_std = torch.sqrt((z_c * z_c).mean(dim=0, keepdim=True) + 1e-6)  # (1, d_Z)
    # Correlation matrix (K, d_Z)
    corr = torch.matmul(s_c.t(), z_c) / (memberships.shape[0] * s_std.t() * z_std)
    orth_penalty = (corr * corr).mean()

    total = -resid_wracc + orth_weight * orth_penalty
    return total, -resid_wracc, orth_penalty


def perturbation_emm_loss(
    memberships: torch.Tensor,
    y_residual: torch.Tensor,
    treatment: torch.Tensor,
    two_sided: bool = False,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Exceptional Model Mining (EMM) loss for heterogeneous causal slopes.

    For each soft subgroup s_k(x) in [0, 1], computes differentiable weighted least-squares
    treatment slopes beta_in (inside s_k) and beta_out (inside 1 - s_k), and maximizes:

        score_k = s_bar * (1 - s_bar) * (beta_in - beta_out)

    By algebraic identity, when Y = beta_0 * T + Delta_beta * I[S*] * T + eps with balanced T,
        s_bar * (1 - s_bar) * (beta_in - beta_out) == Delta_beta * WRAcc(s_k; S*),
    giving a unique global maximum at s_k == I[S*] with zero trivial empty/full collapse!
    """
    y = y_residual.to(memberships.dtype).unsqueeze(-1)  # (B, 1)
    t = treatment.to(memberships.dtype).unsqueeze(-1)   # (B, 1)

    def _weighted_slope(w: torch.Tensor) -> torch.Tensor:
        w_sum = w.sum(dim=0).clamp(min=eps)  # (K,)
        t_mean = (w * t).sum(dim=0) / w_sum
        y_mean = (w * y).sum(dim=0) / w_sum
        dt = t - t_mean.unsqueeze(0)
        dy = y - y_mean.unsqueeze(0)
        cov_ty = (w * dt * dy).sum(dim=0)
        var_t = (w * dt * dt).sum(dim=0).clamp(min=eps)
        return cov_ty / var_t  # (K,)

    s_in = memberships
    s_out = 1.0 - memberships
    beta_in = _weighted_slope(s_in)
    beta_out = _weighted_slope(s_out)
    slope_diff = beta_in - beta_out

    s_bar = s_in.mean(dim=0)
    weight = s_bar * (1.0 - s_bar)
    score = weight * (slope_diff.abs() if two_sided else slope_diff)
    return -score.mean(), slope_diff.mean()


def correlation_emm_loss(
    memberships: torch.Tensor,
    y1: torch.Tensor,
    y2: torch.Tensor,
    two_sided: bool = True,
    direction: str = "abs",  # "abs" | "higher" | "lower"
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Correlation Exceptional Model Mining (EMM) loss (Duivesteijn et al., 2016).

    For two continuous target variables (y1, y2), computes differentiable weighted Pearson
    correlations rho_in (inside soft subgroup s_k) and rho_out (outside 1 - s_k), and maximizes:
        score_k = s_bar * (1 - s_bar) * D(rho_in, rho_out)
    where D = |rho_in - rho_out| ("abs"), rho_in - rho_out ("higher"), or rho_out - rho_in ("lower").
    Returns (loss, mean_corr_diff).
    """
    a = y1.to(memberships.dtype).unsqueeze(-1)  # (B, 1)
    b = y2.to(memberships.dtype).unsqueeze(-1)  # (B, 1)

    def _weighted_corr(w: torch.Tensor) -> torch.Tensor:
        w_sum = w.sum(dim=0).clamp(min=eps)  # (K,)
        ma = (w * a).sum(dim=0) / w_sum
        mb = (w * b).sum(dim=0) / w_sum
        da = a - ma.unsqueeze(0)
        db = b - mb.unsqueeze(0)
        cov = (w * da * db).sum(dim=0) / w_sum
        va = ((w * da * da).sum(dim=0) / w_sum).clamp(min=eps)
        vb = ((w * db * db).sum(dim=0) / w_sum).clamp(min=eps)
        return cov / torch.sqrt(va * vb)

    s_in = memberships
    s_out = 1.0 - memberships
    rho_in = _weighted_corr(s_in)
    rho_out = _weighted_corr(s_out)
    diff = rho_in - rho_out

    s_bar = s_in.mean(dim=0)
    weight = s_bar * (1.0 - s_bar)
    if direction == "higher" or not two_sided:
        score = weight * diff
    elif direction == "lower":
        score = weight * (-diff)
    else:
        score = weight * diff.abs()
    return -score.mean(), diff.mean()


def cost_sparsity_loss(
    rollout_attn: torch.Tensor,
    token_costs: torch.Tensor,
) -> torch.Tensor:
    """Soft scientific language bias: penalize expected actionability cost c_i over rollout weights.

    Using end-to-end attention rollout prevents high-cost passenger tokens from laundering
    their signal through low-cost tokens during self-attention.
    """
    # rollout_attn: (B, K, M), token_costs: (B, M)
    expected_cost = (rollout_attn * token_costs[:, None, :]).sum(dim=-1)  # (B, K)
    return expected_cost.mean()


def attention_entropy_loss(
    attn: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean Shannon entropy of cross-attention distributions to encourage compact rules."""
    ent = -(attn * torch.log(attn.clamp(min=eps))).sum(dim=-1)  # (B, K)
    return ent.mean()


def slot_diversity_loss(
    memberships: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Orthogonality penalty across K > 1 subgroup slots (differentiable covering)."""
    k = memberships.shape[1]
    if k <= 1:
        return memberships.new_zeros(())
    norms = torch.norm(memberships, p=2, dim=0, keepdim=True).clamp(min=eps)
    normed = memberships / norms  # (B, K)
    gram = torch.matmul(normed.t(), normed)  # (K, K)
    eye = torch.eye(k, device=memberships.device, dtype=memberships.dtype)
    off_diag = gram * (1.0 - eye)
    return (off_diag * off_diag).sum() / (k * (k - 1))
