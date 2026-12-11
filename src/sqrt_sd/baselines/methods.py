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
    """Split Wordification compound witems (`__AND__` and `__FK__`) into atomic witems for Rule F1."""
    atomics: List[str] = []
    for w in witems:
        for seg in w.split("__FK__"):
            atomics.extend(seg.split("__AND__"))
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
    cross_table: bool = False,
    max_features: Optional[int] = 100_000,
) -> Dict[str, object]:
    """Wordification (intra-row or cross-table) + Beam-Search Subgroup Discovery maximizing WRAcc."""
    X_sparse, vocab = wordification_feature_matrix(
        dataset,
        word_att_length=word_att_length,
        max_hops=max_hops,
        cross_table=cross_table,
        max_features=max_features,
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


def _beam_sd_from_binary_matrix(
    X_bin: np.ndarray,
    vocab: Sequence[str],
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    beam_width: int = 10,
    max_rule_len: int = 3,
    s_true_all: Optional[np.ndarray] = None,
    true_witems: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Shared Beam-Search Subgroup Discovery maximizing WRAcc on any binary feature matrix."""
    X_tr, y_tr = X_bin[train_idx], y[train_idx]
    X_te, y_te = X_bin[test_idx], y[test_idx]
    n_tr, n_feat = X_tr.shape

    if n_feat == 0:
        return {"feature_dim": 0, "test_coverage": 0.0, "test_wracc": 0.0, "test_auroc": 0.5, "extracted_rule": "<EMPTY>"}

    y_c = y_tr - y_tr.mean()
    single_scores = (X_tr.astype(np.float64) * y_c[:, None]).mean(axis=0)
    top_cand = np.argsort(single_scores)[::-1][: min(64, n_feat)]

    beam: List[Tuple[float, Tuple[int, ...], np.ndarray]] = [(0.0, (), np.ones(n_tr, dtype=bool))]
    best_rule: Tuple[float, Tuple[int, ...]] = (-1e9, ())
    for _ in range(max_rule_len):
        cands: List[Tuple[float, Tuple[int, ...], np.ndarray]] = []
        seen = set()
        for _, tup, mask in beam:
            for fidx in top_cand:
                fi = int(fidx)
                if fi in tup:
                    continue
                ntup = tuple(sorted(tup + (fi,)))
                if ntup in seen:
                    continue
                seen.add(ntup)
                nmask = mask & X_tr[:, fi]
                if nmask.sum() < 5:
                    continue
                sc = wracc(y_tr, nmask.astype(np.float64))
                cands.append((sc, ntup, nmask))
                if sc > best_rule[0]:
                    best_rule = (sc, ntup)
        if not cands:
            break
        cands.sort(key=lambda t: t[0], reverse=True)
        beam = cands[:beam_width]

    chosen = best_rule[1]
    if chosen:
        pred_te = np.all(X_te[:, list(chosen)], axis=1)
        raw_feats = [vocab[c] for c in chosen]
    else:
        pred_te = np.zeros(len(test_idx), dtype=bool)
        raw_feats = []

    out: Dict[str, object] = {
        "feature_dim": int(n_feat),
        "test_coverage": float(pred_te.mean()),
        "test_wracc": wracc(y_te, pred_te.astype(np.float64)),
        "test_auroc": auroc(y_te, pred_te.astype(np.float64)),
        "extracted_rule": " AND ".join(raw_feats) if raw_feats else "<EMPTY>",
    }
    if s_true_all is not None:
        out["test_jaccard_S_star"] = jaccard_index(pred_te, s_true_all[test_idx])
    if true_witems:
        atomics = _expand_compound_witems(raw_feats)
        out["rule_f1"] = rule_recovery_f1(atomics, true_witems)["f1"]
    return out


def run_relaggs_baseline(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    max_hops: int = 3,
    beam_width: int = 10,
    max_rule_len: int = 3,
) -> Dict[str, object]:
    """RELAGGS-style Aggregate Propositionalization (Krogel & Wrobel, 2001; Knobbe et al., 2001).

    Computes per-entity aggregate features across linked child tables:
      - COUNT(table) >= q and COUNT(witem) >= k (for k in {1, 2, 3})
      - FRAC(witem) >= threshold (train-fit quantiles over child-row frequencies)
      - MEAN / SUM / MAX / MIN over any numeric columns in linked child tables (train-fit quantiles)
    followed by Beam-Search Subgroup Discovery.
    """
    from sqrt_sd.data.witemizer import _build_indexes, _extract_neighborhood, format_atomic_witem

    dataset.validate()
    schema = dataset.schema
    row_by_pk, adj = _build_indexes(dataset)
    target_df = dataset.tables[schema.target_table]
    t_pks = target_df[schema.tables[schema.target_table].primary_key].tolist()
    n_ent = len(t_pks)

    # Identify numeric columns in non-target tables for MEAN/SUM/MAX/MIN aggregation
    numeric_cols: Dict[str, List[str]] = {}
    for tname, tdf in dataset.tables.items():
        if tname == schema.target_table:
            continue
        spec = schema.tables[tname]
        excluded = {spec.primary_key} | {fk.child_col for fk in schema.foreign_keys if fk.child_table == tname}
        import pandas as pd

        ncols = [
            c for c in tdf.columns
            if c not in excluded and pd.api.types.is_numeric_dtype(tdf[c])
        ]
        if ncols:
            numeric_cols[tname] = ncols

    # Collect per-entity raw aggregate dictionaries
    count_feats: Dict[str, np.ndarray] = {}
    num_aggs: Dict[str, np.ndarray] = {}
    tbl_counts: Dict[str, np.ndarray] = {t: np.zeros(n_ent, dtype=np.float64) for t in dataset.tables if t != schema.target_table}

    for i, t_pk in enumerate(t_pks):
        entities, _ = _extract_neighborhood(schema.target_table, t_pk, adj, max_hops=max_hops)
        per_tbl_vals: Dict[Tuple[str, str], List[float]] = {}
        for tbl_name, pk_val, _ in entities:
            spec = schema.tables[tbl_name]
            row = row_by_pk[tbl_name][pk_val]
            if tbl_name != schema.target_table:
                tbl_counts[tbl_name][i] += 1.0
                for nc in numeric_cols.get(tbl_name, ()):
                    val = row[nc]
                    if val is not None and not (isinstance(val, float) and np.isnan(val)):
                        per_tbl_vals.setdefault((tbl_name, nc), []).append(float(val))
            for col in spec.feature_columns:
                val = row[col]
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                w = format_atomic_witem(tbl_name, col, val)
                if w not in count_feats:
                    count_feats[w] = np.zeros(n_ent, dtype=np.float64)
                count_feats[w][i] += 1.0
        for (tbl_name, nc), vals in per_tbl_vals.items():
            arr = np.asarray(vals, dtype=np.float64)
            for op_name, op_val in (
                ("AVG", float(arr.mean())),
                ("SUM", float(arr.sum())),
                ("MAX", float(arr.max())),
                ("MIN", float(arr.min())),
            ):
                k = f"{op_name}({tbl_name}.{nc})"
                if k not in num_aggs:
                    num_aggs[k] = np.full(n_ent, np.nan, dtype=np.float64)
                num_aggs[k][i] = op_val

    # Binarize all aggregate features strictly using training-split thresholds (zero test leakage!)
    bin_cols: List[np.ndarray] = []
    bin_names: List[str] = []

    for w, cnt in sorted(count_feats.items()):
        max_tr = int(cnt[train_idx].max())
        for thr in (1, 2, 3):
            if thr <= max_tr:
                col_m = cnt >= thr
                if 0 < col_m[train_idx].sum() < len(train_idx):
                    bin_cols.append(col_m)
                    bin_names.append(f"COUNT({w})>={thr}")

    for tname, cnt in sorted(tbl_counts.items()):
        qs = np.unique(np.quantile(cnt[train_idx], [0.25, 0.5, 0.75]))
        for q in qs:
            col_m = cnt >= q
            if 0 < col_m[train_idx].sum() < len(train_idx):
                bin_cols.append(col_m)
                bin_names.append(f"COUNT({tname})>={q:.1f}")

    for k, vals in sorted(num_aggs.items()):
        tr_valid = vals[train_idx]
        tr_valid = tr_valid[~np.isnan(tr_valid)]
        if len(tr_valid) < 5:
            continue
        for q in np.unique(np.quantile(tr_valid, [0.25, 0.5, 0.75])):
            col_m = (~np.isnan(vals)) & (vals >= q)
            if 0 < col_m[train_idx].sum() < len(train_idx):
                bin_cols.append(col_m)
                bin_names.append(f"{k}>={q:.2f}")

    X_bin = np.stack(bin_cols, axis=1) if bin_cols else np.zeros((n_ent, 0), dtype=bool)
    y = target_df[schema.target_column].to_numpy(dtype=np.float64)
    s_true = target_df[schema.subgroup_column].to_numpy(dtype=bool) if schema.subgroup_column else None
    return _beam_sd_from_binary_matrix(
        X_bin,
        bin_names,
        y,
        train_idx,
        test_idx,
        beam_width=beam_width,
        max_rule_len=max_rule_len,
        s_true_all=s_true,
        true_witems=schema.ground_truth.get("true_witems"),
    )


def run_rsd_treeliker_baseline(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    max_hops: int = 2,
    min_support: float = 0.03,
    max_features: int = 50_000,
) -> Dict[str, object]:
    """RSD / TreeLiker-style non-redundant existential tree-clause construction + BeamSD.

    Enumerates connected tree-shaped existential conjunctive clauses up to `max_hops`
    (1-row attribute conjunctions and 2-table FK-linked existential joins), prunes clauses
    below `min_support` or identical in training coverage (TreeLiker/HiFi redundancy pruning),
    and scores the resulting relational feature matrix with BeamSD.
    """
    X_sparse, vocab = wordification_feature_matrix(
        dataset,
        word_att_length=min(2, max_hops),
        max_hops=max_hops,
        cross_table=(max_hops >= 2),
        max_features=max_features,
    )
    X_bin = (X_sparse.toarray() > 0).astype(bool)
    n_tr = len(train_idx)
    min_cnt = max(3, int(round(min_support * n_tr)))

    # TreeLiker / HiFi-style support + exact training-extension redundancy pruning
    keep_cols: List[int] = []
    seen_ext: set[bytes] = set()
    for j in range(X_bin.shape[1]):
        tr_col = X_bin[train_idx, j]
        c = int(tr_col.sum())
        if c < min_cnt or c >= n_tr:
            continue
        sig = np.packbits(tr_col).tobytes()
        if sig in seen_ext:
            continue
        seen_ext.add(sig)
        keep_cols.append(j)

    X_pruned = X_bin[:, keep_cols] if keep_cols else np.zeros((X_bin.shape[0], 0), dtype=bool)
    vocab_pruned = [vocab[j] for j in keep_cols]
    target_df = dataset.tables[dataset.schema.target_table]
    y = target_df[dataset.schema.target_column].to_numpy(dtype=np.float64)
    s_true = (
        target_df[dataset.schema.subgroup_column].to_numpy(dtype=bool)
        if dataset.schema.subgroup_column
        else None
    )
    res = _beam_sd_from_binary_matrix(
        X_pruned,
        vocab_pruned,
        y,
        train_idx,
        test_idx,
        s_true_all=s_true,
        true_witems=dataset.schema.ground_truth.get("true_witems"),
    )
    res["raw_feature_dim"] = int(X_bin.shape[1])
    res["pruned_feature_dim"] = int(X_pruned.shape[1])
    return res


def run_wordification_corr_emm_baseline(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    word_att_length: int = 1,
    cross_table: bool = False,
    beam_width: int = 10,
    max_rule_len: int = 3,
    direction: str = "abs",
) -> Dict[str, object]:
    """Wordification + Beam-Search Correlation EMM (Duivesteijn et al., 2016)."""
    X_sparse, vocab = wordification_feature_matrix(
        dataset,
        word_att_length=word_att_length,
        max_hops=3,
        cross_table=cross_table,
        max_features=50_000,
    )
    X_bin = (X_sparse.toarray() > 0).astype(bool)
    target_df = dataset.tables[dataset.schema.target_table]
    y1 = target_df[dataset.schema.target_column].to_numpy(dtype=np.float64)
    assert dataset.schema.treatment_column is not None
    y2 = target_df[dataset.schema.treatment_column].to_numpy(dtype=np.float64)

    X_tr, y1_tr, y2_tr = X_bin[train_idx], y1[train_idx], y2[train_idx]
    X_te, y1_te, y2_te = X_bin[test_idx], y1[test_idx], y2[test_idx]
    n_tr, n_feat = X_tr.shape

    def _corr_score(mask: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float]:
        n_in = int(mask.sum())
        n_out = int((~mask).sum())
        if n_in < 10 or n_out < 10:
            return -1e9, 0.0, 0.0
        r_in = float(np.corrcoef(a[mask], b[mask])[0, 1])
        r_out = float(np.corrcoef(a[~mask], b[~mask])[0, 1])
        if np.isnan(r_in) or np.isnan(r_out):
            return -1e9, 0.0, 0.0
        p = n_in / float(len(mask))
        diff = r_in - r_out
        val = diff if direction == "higher" else (-diff if direction == "lower" else abs(diff))
        return float(p * (1.0 - p) * val), r_in, r_out

    single_sc = np.array([_corr_score(X_tr[:, j], y1_tr, y2_tr)[0] for j in range(n_feat)])
    top_cand = np.argsort(single_sc)[::-1][: min(48, n_feat)]

    beam: List[Tuple[float, Tuple[int, ...], np.ndarray]] = [(0.0, (), np.ones(n_tr, dtype=bool))]
    best_rule: Tuple[float, Tuple[int, ...]] = (-1e9, ())
    for _ in range(max_rule_len):
        cands: List[Tuple[float, Tuple[int, ...], np.ndarray]] = []
        seen = set()
        for _, tup, mask in beam:
            for fidx in top_cand:
                fi = int(fidx)
                if fi in tup:
                    continue
                ntup = tuple(sorted(tup + (fi,)))
                if ntup in seen:
                    continue
                seen.add(ntup)
                nmask = mask & X_tr[:, fi]
                sc, _, _ = _corr_score(nmask, y1_tr, y2_tr)
                if sc <= -1e8:
                    continue
                cands.append((sc, ntup, nmask))
                if sc > best_rule[0]:
                    best_rule = (sc, ntup)
        if not cands:
            break
        cands.sort(key=lambda t: t[0], reverse=True)
        beam = cands[:beam_width]

    chosen = best_rule[1]
    if chosen:
        pred_te = np.all(X_te[:, list(chosen)], axis=1)
        raw_feats = [vocab[c] for c in chosen]
    else:
        pred_te = np.zeros(len(test_idx), dtype=bool)
        raw_feats = []

    te_sc, r_in, r_out = _corr_score(pred_te, y1_te, y2_te)
    r_glob = float(np.corrcoef(y1_te, y2_te)[0, 1])
    out: Dict[str, object] = {
        "feature_dim": int(n_feat),
        "test_coverage": float(pred_te.mean()),
        "test_corr_in": round(r_in, 4),
        "test_corr_out": round(r_out, 4),
        "test_corr_global": round(r_glob, 4),
        "test_corr_diff": round(r_in - r_out, 4),
        "test_corr_emm_score": round(max(0.0, te_sc), 4),
        "extracted_rule": " AND ".join(raw_feats) if raw_feats else "<EMPTY>",
    }
    if dataset.schema.subgroup_column:
        s_true = target_df[dataset.schema.subgroup_column].to_numpy(dtype=bool)[test_idx]
        out["test_jaccard_S_star"] = jaccard_index(pred_te, s_true)
    if dataset.schema.ground_truth.get("true_witems"):
        atomics = _expand_compound_witems(raw_feats)
        out["rule_f1"] = rule_recovery_f1(atomics, dataset.schema.ground_truth["true_witems"])["f1"]
    return out
