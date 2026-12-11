"""Baseline relational subgroup discovery and propositionalization methods.

Includes:
  1. Wordification (n=1, 2) + Beam-Search Subgroup Discovery (CN2-SD-style WRAcc beam search)
  2. PropStar-style Continuous Bag-of-Witems Neural Embedding (orderless mean-pooled atomic witems)
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import SerializedDataset, wordification_feature_matrix
from sqrt_sd.metrics.subgroup import (
    auroc,
    jaccard_index,
    normalized_mutual_info,
    rule_recovery_f1,
    wracc,
)
from sqrt_sd.train import fit_nuisance_residuals


def _expand_compound_witems(witems: Sequence[str]) -> List[str]:
    """Split classic Wordification compound witems (`w1__AND__w2`) into atomic witems for Rule F1."""
    atomics: List[str] = []
    for w in witems:
        atomics.extend(w.split("__AND__"))
    return sorted(set(atomics))


def run_wordification_beam_sd(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    word_att_length: int = 1,
    max_hops: int = 3,
    beam_width: int = 10,
    max_rule_len: int = 3,
    use_nuisance_residual: bool = False,
    allowed_vocab_filter: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Classic Wordification (n=1 or n=2) + Beam-Search Subgroup Discovery maximizing WRAcc."""
    X_sparse, vocab = wordification_feature_matrix(
        dataset,
        word_att_length=word_att_length,
        max_hops=max_hops,
    )
    X_bin = (X_sparse.toarray() > 0).astype(bool)

    if allowed_vocab_filter is not None:
        allowed_set = set(allowed_vocab_filter)
        keep_cols = [
            j for j, feat in enumerate(vocab)
            if all(atom in allowed_set for atom in feat.split("__AND__"))
        ]
        X_bin = X_bin[:, keep_cols]
        vocab = [vocab[j] for j in keep_cols]

    target_df = dataset.tables[dataset.schema.target_table]
    y = target_df[dataset.schema.target_column].to_numpy(dtype=np.float64)
    y_tr = y[train_idx]
    y_te = y[test_idx]

    if use_nuisance_residual and dataset.schema.nuisance_columns:
        Z = target_df[dataset.schema.nuisance_columns].to_numpy(dtype=np.float64)
        score_y_tr, score_y_te = fit_nuisance_residuals(
            y_tr, Z[train_idx], y_te, Z[test_idx], is_binary_y=True
        )
    else:
        score_y_tr, score_y_te = y_tr, y_te

    X_tr = X_bin[train_idx]
    X_te = X_bin[test_idx]
    n_tr, n_feat = X_tr.shape

    # Pre-filter to top-64 candidate single features by absolute WRAcc for fast beam search
    y_c = score_y_tr - score_y_tr.mean()
    single_scores = (X_tr.astype(np.float64) * y_c[:, None]).mean(axis=0)
    top_cand = np.argsort(single_scores)[::-1][: min(64, n_feat)]

    # Beam holds tuples of (score, feature_tuple, train_mask)
    beam: List[Tuple[float, Tuple[int, ...], np.ndarray]] = [
        (0.0, (), np.ones(n_tr, dtype=bool))
    ]
    best_rule: Tuple[float, Tuple[int, ...]] = (-1e9, ())

    for _depth in range(max_rule_len):
        candidates: List[Tuple[float, Tuple[int, ...], np.ndarray]] = []
        seen = set()
        for _, feat_tuple, mask in beam:
            for fidx in top_cand:
                f_int = int(fidx)
                if f_int in feat_tuple:
                    continue
                new_tuple = tuple(sorted(feat_tuple + (f_int,)))
                if new_tuple in seen:
                    continue
                seen.add(new_tuple)
                new_mask = mask & X_tr[:, f_int]
                if new_mask.sum() < 5:
                    continue
                sc = wracc(score_y_tr, new_mask.astype(np.float64))
                candidates.append((sc, new_tuple, new_mask))
                if sc > best_rule[0]:
                    best_rule = (sc, new_tuple)
        if not candidates:
            break
        candidates.sort(key=lambda t: t[0], reverse=True)
        beam = candidates[:beam_width]

    chosen_cols = best_rule[1]
    if chosen_cols:
        pred_te = np.all(X_te[:, list(chosen_cols)], axis=1)
        raw_feats = [vocab[c] for c in chosen_cols]
    else:
        pred_te = np.zeros(len(test_idx), dtype=bool)
        raw_feats = []

    atomic_witems = _expand_compound_witems(raw_feats)
    metrics: Dict[str, object] = {
        "feature_dim": int(n_feat),
        "test_coverage": float(pred_te.mean()),
        "test_wracc": wracc(y_te, pred_te.astype(np.float64)),
        "test_auroc": auroc(y_te, pred_te.astype(np.float64)),
        "extracted_rule": " AND ".join(raw_feats) if raw_feats else "<EMPTY>",
        "extracted_witems": atomic_witems,
        "extracted_rule_len": len(atomic_witems),
    }
    if use_nuisance_residual:
        metrics["test_resid_wracc"] = wracc(score_y_te, pred_te.astype(np.float64))

    if dataset.schema.subgroup_column:
        s_true = target_df[dataset.schema.subgroup_column].to_numpy(dtype=bool)[test_idx]
        metrics["test_jaccard_S_star"] = jaccard_index(pred_te, s_true)

    if dataset.schema.nuisance_columns:
        Z_te = target_df[dataset.schema.nuisance_columns].to_numpy()[test_idx]
        nmis = {
            col: round(normalized_mutual_info(pred_te.astype(int), Z_te[:, j]), 5)
            for j, col in enumerate(dataset.schema.nuisance_columns)
        }
        metrics["test_nuisance_nmi"] = nmis
        metrics["test_max_nuisance_nmi"] = float(max(nmis.values()))

    true_witems = dataset.schema.ground_truth.get("true_witems")
    if true_witems:
        rf1 = rule_recovery_f1(atomic_witems, true_witems)
        metrics["rule_precision"] = rf1["precision"]
        metrics["rule_recall"] = rf1["recall"]
        metrics["rule_f1"] = rf1["f1"]

    return metrics


class PropStarBoWModel(nn.Module):
    """PropStar-style continuous Bag-of-Witems embedding baseline (orderless average of witems)."""

    def __init__(self, vocab_size: int, d_model: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, token_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        x = self.emb(token_ids)
        m = attention_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head(pooled).squeeze(-1)


def run_propstar_bow_baseline(
    dataset: SerializedDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    d_model: int = 64,
    epochs: int = 60,
    lr: float = 3e-3,
    seed: int = 42,
) -> Dict[str, object]:
    """Train and evaluate a shallow PropStar-style bag-of-witems neural baseline."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PropStarBoWModel(len(dataset.vocab), d_model=d_model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def _to_t(idx: np.ndarray):
        max_l = max(1, int(dataset.lengths[idx].max()))
        return (
            torch.as_tensor(dataset.token_ids[idx, :max_l], dtype=torch.long),
            torch.as_tensor(dataset.attention_mask[idx, :max_l], dtype=torch.bool),
            torch.as_tensor(dataset.y[idx], dtype=torch.float32),
        )

    tok_tr, msk_tr, y_tr = _to_t(train_idx)
    tok_va, msk_va, y_va = _to_t(val_idx)
    tok_te, msk_te, y_te = _to_t(test_idx)

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    rng = np.random.default_rng(seed)
    n_tr = len(train_idx)

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, 64):
            b = perm[s : s + 64]
            logits = model(tok_tr[b], msk_tr[b])
            loss = F.binary_cross_entropy_with_logits(logits, y_tr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(tok_va, msk_va)).numpy()
        val_auc = auroc(y_va.numpy(), val_probs)
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_probs = torch.sigmoid(model(tok_te, msk_te)).numpy()
    te_bin = te_probs >= 0.5
    metrics: Dict[str, object] = {
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "test_coverage": float(te_bin.mean()),
        "test_wracc": wracc(y_te.numpy(), te_bin.astype(np.float64)),
        "test_auroc": auroc(y_te.numpy(), te_probs),
    }
    if dataset.subgroup_mask is not None:
        metrics["test_jaccard_S_star"] = jaccard_index(te_bin, dataset.subgroup_mask[test_idx])
    return metrics
