"""Unit tests for Sparsemax, Entmax-1.5, SQRT permutation invariance, losses, and rule extraction."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sqrt_sd.models.losses import (
    cost_sparsity_loss,
    nuisance_conditioned_loss,
    perturbation_emm_loss,
    slot_diversity_loss,
    wracc_loss,
)
from sqrt_sd.models.sparse_attn import entmax15, masked_sparse_normalize, sparsemax
from sqrt_sd.models.sqrt import SQRTConfig, SQRTModel


def test_sparsemax_and_entmax15_properties_and_gradcheck() -> None:
    torch.manual_seed(0)
    z = torch.randn(4, 7, dtype=torch.float64, requires_grad=True)

    p_sm = sparsemax(z, dim=-1)
    p_em = entmax15(z, dim=-1)

    # Valid probability simplex with genuine zeros
    assert torch.all(p_sm >= 0.0)
    assert torch.all(p_em >= 0.0)
    assert torch.allclose(p_sm.sum(dim=-1), torch.ones(4, dtype=torch.float64), atol=1e-6)
    assert torch.allclose(p_em.sum(dim=-1), torch.ones(4, dtype=torch.float64), atol=1e-6)
    assert (p_sm == 0.0).any()
    assert (p_em == 0.0).any()

    # Exact Jacobian verification via finite differences
    assert torch.autograd.gradcheck(sparsemax, (z,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(entmax15, (z,), eps=1e-6, atol=1e-4)


def test_masked_sparse_normalize_respects_padding() -> None:
    logits = torch.tensor([[1.0, 2.0, 100.0, 50.0]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False, False]])
    for mode in ("softmax", "entmax15", "sparsemax"):
        probs = masked_sparse_normalize(logits, mask, mode=mode)
        assert torch.allclose(probs[:, 2:], torch.zeros(1, 2))
        assert torch.allclose(probs.sum(dim=-1), torch.ones(1), atol=1e-5)


def test_sqrt_permutation_invariance() -> None:
    """SQRT must produce identical memberships under arbitrary permutations of input witems."""
    torch.manual_seed(42)
    cfg = SQRTConfig(
        vocab_size=32,
        num_tables=3,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        num_subgroups=2,
        dropout=0.0,
        pooling_attn="entmax15",
        use_edge_bias=True,
    )
    model = SQRTModel(cfg)
    model.eval()

    bsz, m = 3, 10
    tok = torch.randint(1, 32, (bsz, m))
    tbl = torch.randint(0, 3, (bsz, m))
    mask = torch.ones((bsz, m), dtype=torch.bool)
    mask[:, -2:] = False
    tok[:, -2:] = 0
    tbl[:, -2:] = -1

    # Symmetric random edge matrix with self-edges on diagonal
    edge = torch.randint(0, 6, (bsz, m, m))
    edge = torch.triu(edge, diagonal=1)
    edge = edge + edge.transpose(1, 2)
    for i in range(m):
        edge[:, i, i] = 1

    out1 = model(tok, mask, edge_matrix=edge, table_ids=tbl)

    # Permute the valid tokens randomly (keeping padded positions at the end)
    perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3, 8, 9])
    tok_p = tok[:, perm]
    tbl_p = tbl[:, perm]
    mask_p = mask[:, perm]
    edge_p = edge[:, perm][:, :, perm]

    out2 = model(tok_p, mask_p, edge_matrix=edge_p, table_ids=tbl_p)
    assert torch.allclose(out1.memberships, out2.memberships, atol=1e-5)
    assert torch.allclose(out1.rollout_attn.sum(dim=-1), torch.ones(bsz, 2), atol=1e-5)


def test_perturbation_emm_loss_unique_maximum_at_true_subgroup() -> None:
    """Verify s_bar*(1-s_bar)*(beta_in - beta_out) peaks strictly at true subgroup S*."""
    rng = np.random.default_rng(0)
    n = 4000
    s_true = np.zeros(n, dtype=bool)
    s_true[:1000] = True
    rng.shuffle(s_true)

    t = np.ones(n, dtype=np.float32)
    for grp in (True, False):
        idx = np.where(s_true == grp)[0]
        t[idx[: len(idx) // 2]] = -1.0
    y = (0.2 * t + 2.0 * s_true.astype(np.float32) * t).astype(np.float32)

    y_t = torch.tensor(y)
    t_t = torch.tensor(t)

    loss_true, diff_true = perturbation_emm_loss(torch.tensor(s_true.astype(np.float32))[:, None], y_t, t_t)
    loss_comp, _ = perturbation_emm_loss(torch.tensor((~s_true).astype(np.float32))[:, None], y_t, t_t)
    rand_s = torch.tensor(rng.random(n).astype(np.float32))[:, None]
    loss_rand, _ = perturbation_emm_loss(rand_s, y_t, t_t)

    assert diff_true.item() == pytest.approx(2.0, abs=1e-2)
    # True subgroup score = 0.25 * 0.75 * 2.0 = 0.375 -> loss = -0.375
    assert loss_true.item() == pytest.approx(-0.375, abs=1e-2)
    assert loss_true.item() < loss_rand.item()
    assert loss_true.item() < loss_comp.item()


def test_other_losses_finite_and_differentiable() -> None:
    logits = torch.randn(32, 3, requires_grad=True)
    s = torch.sigmoid(logits)
    y = torch.randint(0, 2, (32,)).float()
    z = torch.randn(32, 2)
    rollout = torch.softmax(torch.randn(32, 3, 10), dim=-1)
    costs = torch.rand(32, 10)

    l1 = wracc_loss(s, y, logits=logits, bce_weight=0.1)
    l2, _, _ = nuisance_conditioned_loss(s, y - y.mean(), z, orth_weight=0.25)
    l3 = cost_sparsity_loss(rollout, costs)
    l4 = slot_diversity_loss(s)

    total = l1 + l2 + l3 + l4
    total.backward()
    assert torch.isfinite(total)
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))
