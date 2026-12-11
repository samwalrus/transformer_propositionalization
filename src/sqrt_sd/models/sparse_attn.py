"""Exact differentiable Sparsemax (alpha=2.0) and alpha-Entmax (alpha=1.5) in pure PyTorch."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd import Function


def _make_ix_like(tensor: torch.Tensor, dim: int) -> torch.Tensor:
    shape = [1] * tensor.ndim
    shape[dim] = tensor.shape[dim]
    return torch.arange(1, tensor.shape[dim] + 1, device=tensor.device, dtype=tensor.dtype).view(shape)


class _SparsemaxFunction(Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
        ctx.dim = dim
        # Shift for numerical stability
        z = logits - logits.max(dim=dim, keepdim=True).values
        z_sorted, _ = torch.sort(z, dim=dim, descending=True)
        k = _make_ix_like(z, dim)
        cumsum = torch.cumsum(z_sorted, dim=dim)
        # Support condition: 1 + k * z_(k) > sum_{j<=k} z_(j)
        support = (1.0 + k * z_sorted) > cumsum
        k_z = support.sum(dim=dim, keepdim=True).clamp(min=1)
        tau_sum = cumsum.gather(dim, k_z - 1)
        tau = (tau_sum - 1.0) / k_z.to(z.dtype)
        output = torch.clamp(z - tau, min=0.0)
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (output,) = ctx.saved_tensors
        dim = ctx.dim
        supp = (output > 0).to(grad_output.dtype)
        v_hat = (grad_output * supp).sum(dim=dim, keepdim=True) / supp.sum(dim=dim, keepdim=True).clamp(min=1.0)
        grad_input = supp * (grad_output - v_hat)
        return grad_input, None


class _Entmax15Function(Function):
    """Exact closed-form alpha=1.5 Entmax (Peters, Niculae, & Martins, ACL 2019)."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
        ctx.dim = dim
        # Scale by (alpha - 1) = 0.5 and shift for numerical stability
        x = logits * 0.5
        x = x - x.max(dim=dim, keepdim=True).values
        x_sorted, _ = torch.sort(x, dim=dim, descending=True)

        k = _make_ix_like(x, dim)
        s1 = torch.cumsum(x_sorted, dim=dim)
        s2 = torch.cumsum(x_sorted * x_sorted, dim=dim)
        mean = s1 / k
        # Sum of squared deviations SS_k = sum_{j<=k} (x_(j) - mean_k)^2
        ss = (s2 - s1 * mean).clamp(min=0.0)
        delta = (1.0 - ss) / k
        valid = delta >= 0.0
        tau_all = mean - torch.sqrt(delta.clamp(min=0.0))

        # Support condition: x_(k) > tau(k) and 1 - SS_k >= 0
        support = valid & (x_sorted > tau_all)
        k_star = support.sum(dim=dim, keepdim=True).clamp(min=1)
        tau = tau_all.gather(dim, k_star - 1)

        output = torch.clamp(x - tau, min=0.0).pow(2)
        # Re-normalize tiny floating-point drift when inputs contain extreme -inf masks
        out_sum = output.sum(dim=dim, keepdim=True).clamp(min=1e-12)
        output = output / out_sum
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (output,) = ctx.saved_tensors
        dim = ctx.dim
        # Exact Jacobian for alpha=1.5: s_i = p_i^(2 - 1.5) = sqrt(p_i)
        s = torch.sqrt(output.clamp(min=0.0))
        s_sum = s.sum(dim=dim, keepdim=True).clamp(min=1e-12)
        v_hat = (grad_output * s).sum(dim=dim, keepdim=True) / s_sum
        grad_input = s * (grad_output - v_hat)
        return grad_input, None


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Exact differentiable Sparsemax (alpha=2.0) along `dim`."""
    return _SparsemaxFunction.apply(logits, dim)


def entmax15(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Exact differentiable 1.5-Entmax along `dim`."""
    return _Entmax15Function.apply(logits, dim)


def masked_sparse_normalize(
    logits: torch.Tensor,
    mask: torch.Tensor,
    mode: str = "entmax15",
    dim: int = -1,
) -> torch.Tensor:
    """Apply softmax, entmax15, or sparsemax over valid (`mask == True`) positions.

    `mask` must be broadcastable to `logits.shape` with boolean dtype.
    """
    # Use a large finite negative fill value so sorting & arithmetic never produce NaNs
    fill_val = -1e4 if logits.dtype in (torch.float16, torch.bfloat16) else -1e9
    masked_logits = logits.masked_fill(~mask, fill_val)
    if mode == "softmax":
        probs = F.softmax(masked_logits, dim=dim)
    elif mode == "entmax15":
        probs = entmax15(masked_logits, dim=dim)
    elif mode == "sparsemax":
        probs = sparsemax(masked_logits, dim=dim)
    else:
        raise ValueError(f"Unknown normalization mode '{mode}'. Use 'softmax', 'entmax15', or 'sparsemax'.")
    # Strictly zero out padded positions
    return probs * mask.to(probs.dtype)
