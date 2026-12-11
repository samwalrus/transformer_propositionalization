"""Differentiable subgroup discovery, nuisance-invariant, EMM, and language-bias losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def wracc_loss(
    memberships: torch.Tensor,
    y: torch.Tensor,
    logits: torch.Tensor | None = None,
    bce_weight: float = 0.0,
) -> torch.Tensor:
    """Negative differentiable Weighted Relative Accuracy averaged across K subgroup slots.

    WRAcc(s_k) = mean_i [ s_k(x_i) * (y_i - mean(y)) ].
    Optional mild BCE stabilization (`bce_weight > 0`) can assist early optimization
    on very small datasets without overriding WRAcc when kept small.
    """
    y_f = y.to(memberships.dtype)
    y_centered = (y_f - y_f.mean()).unsqueeze(-1)  # (B, 1)
    soft_wracc = (memberships * y_centered).mean(dim=0)  # (K,)
    loss = -soft_wracc.mean()
    if bce_weight > 0.0 and logits is not None:
        y_exp = y_f.unsqueeze(-1).expand_as(logits)
        loss = loss + bce_weight * F.binary_cross_entropy_with_logits(logits, y_exp)
    return loss


def nuisance_conditioned_loss(
    memberships: torch.Tensor,
    y_residual: torch.Tensor,
    nuisance: torch.Tensor,
    orth_weight: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cross-cutting subgroup discovery objective conditioned on known nuisance covariates Z.

    Maximizes residualized WRAcc using `y_residual = y - M_0(y | Z)` while penalizing
    squared Pearson correlation between soft subgroup membership s_k(x) and every column of Z.
    Returns (total_loss, resid_wracc_term, orth_penalty_term).
    """
    r = y_residual.to(memberships.dtype).unsqueeze(-1)  # (B, 1)
    # Note: residuals have zero mean on training data; center per batch for stability
    r_centered = r - r.mean(dim=0, keepdim=True)
    resid_wracc = (memberships * r_centered).mean(dim=0).mean()

    # Squared Pearson correlation between each slot s_k (B, K) and each nuisance Z_j (B, d_Z)
    z = nuisance.to(memberships.dtype)
    if z.ndim == 1:
        z = z.unsqueeze(-1)
    s_c = memberships - memberships.mean(dim=0, keepdim=True)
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
