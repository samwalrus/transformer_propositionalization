"""Wrappers around official upstream baseline implementations + fair black-box GNN reference.

Official upstream tools integrated here:
  1. Official Popper 5.0 (third_party/Popper; Clingo + SWI-Prolog + Janus + MaxSynth --noisy)
  2. Official Metagol (third_party/metagol.pl + SWI-Prolog)
  3. Official SSD++ (third_party/RuleList; Hugo Proença's SubgroupListCategorical with MDL)
  4. Official pysubgroup 2.0 (Lemmerich & Becker; BeamSearch with WRAccQF / DSSD weighted covering)
  5. Official Featuretools 1.31 (Kanter & Veeramachaneni; Deep Feature Synthesis + pysubgroup/SSD++)
  6. Official PyTorch Geometric 2.8 (RGCNConv black-box relational GNN reference)
  7. Count/TF-aware Wordification (Perovšek et al., 2015) & Conditional-Aggregate Tree (Vens/Blockeel style)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sqrt_sd.baselines.sd_and_ilp import _expand_compound_witems, _sanitize_prolog_atom, run_metagol_ilp
from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import SerializedDataset, wordification_feature_matrix
from sqrt_sd.metrics.subgroup import auroc, jaccard_index, wracc

REPO_ROOT = Path(__file__).resolve().parents[3]
POPPER_DIR = REPO_ROOT / "third_party" / "Popper"
RULELIST_DIR = REPO_ROOT / "third_party" / "RuleList"
SWIPL_BIN = "/Applications/SWI-Prolog.app/Contents/MacOS/swipl"


# ============================================================================
# Stage 1 Propositionalizers (including Count/TF-aware Wordification & Official Featuretools DFS)
# ============================================================================


def build_stage1_dataframe(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    prop_method: str = "word_cross_n2_tf",
    max_hops: int = 3,
    max_features: Optional[int] = 8000,
    wracc_prefilter_top: Optional[int] = None,
) -> Tuple[pd.DataFrame, float]:
    """Convert a RelationalDataset into a propositional binary/categorical DataFrame for Stage-2 SD.

    Supported `prop_method`:
      - `direct`: one-hot target table attributes (for single-table datasets)
      - `word_n1_tf`: atomic Wordification preserving term-frequency count thresholds (>=1, >=2, >=3, >=5)
      - `word_n2_tf`: intra-row Wordification (n=2) preserving term-frequency count thresholds
      - `word_cross_n2`: cross-table Wordification (n=2) with count thresholds
      - `word_cross_n3`: cross-table Wordification (n=3) with count thresholds
      - `word_cross_n4`: cross-table Wordification (n=4) with count thresholds
      - `featuretools_dfs`: official Featuretools Deep Feature Synthesis (COUNT, MEAN, SUM, MAX, MIN)
      - `cond_agg`: conditional relational aggregates (COUNT(cond), AVG(num | cond) — Vens/Blockeel style)
    """
    t0 = time.perf_counter()
    target_df = dataset.tables[dataset.schema.target_table]
    n_total = len(target_df)

    if prop_method == "direct":
        tspec = dataset.schema.tables[dataset.schema.target_table]
        cols: Dict[str, np.ndarray] = {}
        for col in tspec.feature_columns:
            if col in target_df.columns:
                vals = target_df[col].astype(str)
                for v in sorted(vals.unique()):
                    cols[f"{tspec.name}__{col}__{v}"] = (vals == v).to_numpy(dtype=np.int8)
        df = pd.DataFrame(cols)
        return df, float(time.perf_counter() - t0)

    if prop_method in ("word_n1_tf", "word_n2_tf", "word_cross_n2", "word_cross_n3", "word_cross_n4"):
        n_map = {
            "word_n1_tf": 1,
            "word_n2_tf": 2,
            "word_cross_n2": 2,
            "word_cross_n3": 3,
            "word_cross_n4": 4,
        }
        n_len = n_map[prop_method]
        cross = prop_method in ("word_cross_n2", "word_cross_n3", "word_cross_n4")
        X_sp, vocab = wordification_feature_matrix(
            dataset,
            word_att_length=n_len,
            max_hops=max_hops,
            cross_table=cross,
            max_features=max_features,
        )
        raw_total_feats = len(vocab)
        # When uncapped (or very wide), compute exact sparse training WRAcc across ALL features
        # in O(nnz) before constructing a dense DataFrame, preventing artificial cap bias AND OOM.
        if wracc_prefilter_top is not None and raw_total_feats > wracc_prefilter_top:
            y_all = target_df[dataset.schema.target_column].to_numpy(dtype=np.float64)
            y_tr = y_all[train_idx]
            yc = y_tr - y_tr.mean()
            X_tr_bin = (X_sp[train_idx] > 0).astype(np.float64)
            scores = np.asarray(X_tr_bin.T.dot(yc)).ravel() / max(1, len(train_idx))
            top_j = np.argsort(-scores)[:wracc_prefilter_top]
            X_csc = X_sp[:, top_j].tocsc()
            sel_vocab = [vocab[int(j)] for j in top_j]
        else:
            X_csc = X_sp.tocsc()
            sel_vocab = vocab

        # Preserve term frequencies (TF) via count thresholds >=1, >=2, >=3, >=5 when a witem repeats!
        cols_dict: Dict[str, np.ndarray] = {}
        for j, name in enumerate(sel_vocab):
            col_arr = X_csc[:, j].toarray().ravel()
            tr_col = col_arr[train_idx]
            mx = int(tr_col.max()) if len(tr_col) > 0 else 0
            if mx == 0:
                continue
            cols_dict[name] = (col_arr >= 1).astype(np.int8)
            if mx >= 2:
                for thr in (2, 3, 5):
                    if mx >= thr:
                        mask_tr = tr_col >= thr
                        if 5 <= mask_tr.sum() <= len(train_idx) - 5:
                            cols_dict[f"{name}__cnt_ge_{thr}"] = (col_arr >= thr).astype(np.int8)
        df = pd.DataFrame(cols_dict) if cols_dict else pd.DataFrame({"_dummy": np.zeros(n_total, dtype=np.int8)})
        df.attrs["raw_feature_dim"] = raw_total_feats
        return df, float(time.perf_counter() - t0)

    if prop_method == "featuretools_dfs":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import featuretools as ft

            es = ft.EntitySet(id=dataset.schema.name)
            for tname, tspec in dataset.schema.tables.items():
                tdf = dataset.tables[tname].copy()
                keep = [tspec.primary_key]
                for fk in dataset.schema.foreign_keys:
                    if fk.child_table == tname and fk.child_col not in keep:
                        keep.append(fk.child_col)
                    if fk.parent_table == tname and fk.parent_col not in keep:
                        keep.append(fk.parent_col)
                for c in tspec.feature_columns:
                    if c in tdf.columns and c not in keep:
                        keep.append(c)
                sub = tdf[keep].copy()
                # Ensure unique PK and pandas-3 -> woodwork compatible logical_types
                sub = sub.drop_duplicates(subset=[tspec.primary_key]).reset_index(drop=True)
                ltypes = {}
                for col in sub.columns:
                    if not pd.api.types.is_numeric_dtype(sub[col]):
                        sub[col] = sub[col].astype("category")
                        ltypes[col] = "Categorical"
                sub.ww.init(name=tname, index=tspec.primary_key, logical_types=ltypes if ltypes else None)
                es = es.add_dataframe(dataframe_name=tname, dataframe=sub)

            # Add parent -> child relationships for Featuretools (parent must have unique key)
            added_rels = set()
            for fk in dataset.schema.foreign_keys:
                p_df = es[fk.parent_table]
                c_df = es[fk.child_table]
                if fk.parent_col == dataset.schema.tables[fk.parent_table].primary_key:
                    key = (fk.parent_table, fk.parent_col, fk.child_table, fk.child_col)
                    if key not in added_rels:
                        try:
                            es = es.add_relationship(fk.parent_table, fk.parent_col, fk.child_table, fk.child_col)
                            added_rels.add(key)
                        except Exception:
                            pass
                elif fk.child_col == dataset.schema.tables[fk.child_table].primary_key:
                    key = (fk.child_table, fk.child_col, fk.parent_table, fk.parent_col)
                    if key not in added_rels:
                        try:
                            es = es.add_relationship(fk.child_table, fk.child_col, fk.parent_table, fk.parent_col)
                            added_rels.add(key)
                        except Exception:
                            pass

            fm, _ = ft.dfs(
                entityset=es,
                target_dataframe_name=dataset.schema.target_table,
                agg_primitives=["count", "mean", "sum", "max", "min", "mode"],
                trans_primitives=[],
                max_depth=min(2, max_hops),
                verbose=False,
            )
            # Align rows back to target_df order
            pk_col = dataset.schema.tables[dataset.schema.target_table].primary_key
            fm = fm.reindex(target_df[pk_col].values)

        # Discretize numeric DFS features on train_idx quantiles & one-hot categoricals for Stage-2 SD
        cols_dict = {}
        for col in fm.columns:
            s = fm[col]
            if pd.api.types.is_numeric_dtype(s):
                arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
                tr_v = arr[train_idx]
                valid = tr_v[np.isfinite(tr_v)]
                if len(valid) < 5 or np.nanstd(valid) < 1e-9:
                    continue
                qs = np.unique(np.quantile(valid, [0.25, 0.5, 0.75, 0.9]))
                for thr in qs:
                    cols_dict[f"dfs__{col}__ge_{thr:.2f}"] = (arr >= thr).astype(np.int8)
                    cols_dict[f"dfs__{col}__le_{thr:.2f}"] = (arr <= thr).astype(np.int8)
            else:
                vals = s.astype(str).to_numpy()
                for v in sorted(set(vals[train_idx]))[:12]:
                    cols_dict[f"dfs__{col}__{v}"] = (vals == v).astype(np.int8)
        df = pd.DataFrame(cols_dict) if cols_dict else pd.DataFrame({"_dummy": np.zeros(n_total, dtype=np.int8)})
        return df, float(time.perf_counter() - t0)

    if prop_method == "cond_agg":
        # Conditional relational aggregates (Vens, Van Assche & Blockeel 2006 style):
        # For each child table linked to target, compute COUNT(cond) and AVG(num | cond)
        # for single and pairwise categorical conditions on child rows.
        target_pk = dataset.schema.tables[dataset.schema.target_table].primary_key
        t_ids = target_df[target_pk].values
        id_to_row = {v: i for i, v in enumerate(t_ids)}
        cols_dict = {}
        # Include target table direct features
        tspec = dataset.schema.tables[dataset.schema.target_table]
        for col in tspec.feature_columns:
            if col in target_df.columns and not pd.api.types.is_numeric_dtype(target_df[col]):
                vals = target_df[col].astype(str)
                for v in sorted(vals.unique())[:15]:
                    cols_dict[f"{tspec.name}__{col}__{v}"] = (vals == v).to_numpy(dtype=np.int8)

        for fk in dataset.schema.foreign_keys:
            if fk.parent_table == dataset.schema.target_table:
                cname, cfk = fk.child_table, fk.child_col
            elif fk.child_table == dataset.schema.target_table:
                cname, cfk = fk.parent_table, fk.parent_col
            else:
                continue
            cdf = dataset.tables[cname]
            cspec = dataset.schema.tables[cname]
            cat_cols = [c for c in cspec.feature_columns if c in cdf.columns and not pd.api.types.is_numeric_dtype(cdf[c])]
            num_cols = [c for c in cspec.feature_columns if c in cdf.columns and pd.api.types.is_numeric_dtype(cdf[c])]

            # Map child rows to target row indices
            parent_idx = cdf[cfk].map(id_to_row).to_numpy()
            valid_fk = pd.notna(parent_idx)
            cdf_v = cdf.loc[valid_fk].reset_index(drop=True)
            pidx = parent_idx[valid_fk].astype(np.int64)

            # Build single and pairwise categorical condition masks on child table
            conds: List[Tuple[str, np.ndarray]] = []
            single_conds: List[Tuple[str, np.ndarray]] = []
            for col in cat_cols:
                vals = cdf_v[col].astype(str).to_numpy()
                for v in sorted(set(vals))[:10]:
                    m = vals == v
                    if m.sum() >= 5:
                        single_conds.append((f"{cname}__{col}__{v}", m))
                        conds.append((f"{cname}__{col}__{v}", m))
            # Pairwise intra-row conditions (capped for speed)
            for i in range(min(len(single_conds), 18)):
                for j in range(i + 1, min(len(single_conds), 18)):
                    n1, m1 = single_conds[i]
                    n2, m2 = single_conds[j]
                    if n1.split("__")[1] == n2.split("__")[1]:
                        continue
                    m12 = m1 & m2
                    if m12.sum() >= 5:
                        conds.append((f"{n1}__AND__{n2}", m12))

            for cname_cond, cmask in conds:
                cnt = np.bincount(pidx[cmask], minlength=n_total).astype(np.float64)
                tr_c = cnt[train_idx]
                if tr_c.max() >= 1:
                    for thr in sorted(set([1, 2, 3, 4, int(np.quantile(tr_c, 0.75))])):
                        if thr >= 1 and (tr_c >= thr).sum() >= 5 and (tr_c >= thr).sum() <= len(train_idx) - 5:
                            cols_dict[f"COUNT({cname_cond})>={thr}"] = (cnt >= thr).astype(np.int8)
                for ncol in num_cols:
                    nvals = pd.to_numeric(cdf_v[ncol], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                    sums = np.bincount(pidx[cmask], weights=nvals[cmask], minlength=n_total)
                    avg = np.where(cnt > 0, sums / np.maximum(cnt, 1.0), np.nan)
                    tr_a = avg[train_idx]
                    fin = tr_a[np.isfinite(tr_a)]
                    if len(fin) < 5 or np.std(fin) < 1e-6:
                        continue
                    for qv in np.unique(np.quantile(fin, [0.25, 0.5, 0.75, 0.85])):
                        cols_dict[f"AVG({ncol}|{cname_cond})>={qv:.1f}"] = (
                            np.isfinite(avg) & (avg >= qv)
                        ).astype(np.int8)
        df = pd.DataFrame(cols_dict) if cols_dict else pd.DataFrame({"_dummy": np.zeros(n_total, dtype=np.int8)})
        return df, float(time.perf_counter() - t0)

    raise ValueError(f"Unknown prop_method: {prop_method}")


# ============================================================================
# Official Baseline 1: Official pysubgroup 2.0 (BeamSearch + Weighted Covering)
# ============================================================================


def run_official_pysubgroup(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    prop_method: str = "word_cross_n2",
    depth: int = 2,
    beam_width: int = 12,
    num_subgroups: int = 5,
    overlap_gamma: float = 0.5,
    max_hops: int = 3,
    use_dssd: bool = True,
    max_features: Optional[int] = 8000,
    wracc_prefilter_top: Optional[int] = None,
) -> Dict[str, Any]:
    """Explicit two-stage `Stage 1 (Prop) -> Stage 2 (Official pysubgroup 2.0 DSSD / BeamSearch)`."""
    import pysubgroup as ps

    df_all, dt_prop = build_stage1_dataframe(
        dataset,
        train_idx,
        prop_method=prop_method,
        max_hops=max_hops,
        max_features=max_features,
        wracc_prefilter_top=wracc_prefilter_top,
    )
    t_sd0 = time.perf_counter()

    target_df = dataset.tables[dataset.schema.target_table]
    y = target_df[dataset.schema.target_column].to_numpy(dtype=np.int64)
    y_tr, y_te = y[train_idx], y[test_idx]
    n_feat = int(df_all.attrs.get("raw_feature_dim", df_all.shape[1]))
    n_df_cols = df_all.shape[1]

    # Pre-filter top-128 features by single-feature training WRAcc if feature matrix is wide
    X_tr_mat = df_all.iloc[train_idx].to_numpy(dtype=np.float64)
    yc = y_tr.astype(np.float64) - y_tr.mean()
    sc = (X_tr_mat * yc[:, None]).mean(axis=0)
    keep_idx = np.argsort(sc)[::-1][: min(128, n_df_cols)]
    keep_cols = [df_all.columns[i] for i in keep_idx]

    df_tr = df_all.iloc[train_idx][keep_cols].copy().reset_index(drop=True)
    df_tr["__y__"] = y_tr
    df_te = df_all.iloc[test_idx][keep_cols].copy().reset_index(drop=True)

    conditions = [ps.Condition(c, "eq", 1) for c in keep_cols]
    target = ps.BinaryTarget().fit(df_tr, "__y__", 1)
    task = ps.SubgroupDiscoveryTask(
        df_tr,
        target,
        conditions,
        qf=ps.WRAccQF(),
        result_set_size=num_subgroups,
        depth=depth,
    )
    if use_dssd:
        alpha = float(np.clip(overlap_gamma if overlap_gamma > 0 else 0.1, 0.05, 0.99))
        algo = ps.DSSD(selection="cover", beam_width=beam_width, alpha=alpha)
    else:
        algo = ps.BeamSearch(beam_width=beam_width)
    res_list = algo.execute(task)

    selected_rules: List[str] = []
    selected_atomics: List[List[str]] = []
    test_masks: List[np.ndarray] = []
    for _score, rule in res_list:
        conds = getattr(rule, "conditions", None) or getattr(rule, "selectors", None) or []
        if not conds:
            continue
        te_m = np.ones(len(df_te), dtype=bool)
        raw_cols: List[str] = []
        for cond in conds:
            feat = getattr(cond, "feature", getattr(cond, "attribute_name", None))
            val = getattr(cond, "value", getattr(cond, "attribute_value", 1))
            if feat in df_te.columns:
                te_m &= (df_te[feat].to_numpy() == val)
                raw_cols.append(str(feat))
        selected_rules.append(str(rule))
        selected_atomics.append(_expand_compound_witems(raw_cols))
        test_masks.append(te_m)

    dt_sd = float(time.perf_counter() - t_sd0)
    if test_masks:
        top1_te = test_masks[0]
        union_te = np.any(np.stack(test_masks, axis=1), axis=1)
    else:
        top1_te = np.zeros(len(test_idx), dtype=bool)
        union_te = np.zeros(len(test_idx), dtype=bool)

    pair_jacc = [
        jaccard_index(test_masks[i], test_masks[j])
        for i in range(len(test_masks))
        for j in range(i + 1, len(test_masks))
    ]
    return {
        "backend": "official_pysubgroup_2.0_dssd" if use_dssd else "official_pysubgroup_2.0_beam",
        "prop_method": prop_method,
        "prop_feature_dim": int(n_feat),
        "prop_time_sec": round(dt_prop, 3),
        "sd_time_sec": round(dt_sd, 3),
        "total_time_sec": round(dt_prop + dt_sd, 3),
        "num_subgroups_found": len(selected_rules),
        "top1_test_wracc": wracc(y_te.astype(np.float64), top1_te.astype(np.float64)),
        "top1_test_coverage": float(top1_te.mean()),
        "top1_test_mask": top1_te.astype(int).tolist(),
        "set_union_wracc": wracc(y_te.astype(np.float64), union_te.astype(np.float64)),
        "set_union_coverage": float(union_te.mean()),
        "mean_pairwise_jaccard": float(np.mean(pair_jacc)) if pair_jacc else 0.0,
        "rules": selected_rules,
        "rule_atomics": selected_atomics,
    }


# ============================================================================
# Official Baseline 2: Official Hugo Proença RuleList (SSD++ with Bayesian MDL)
# ============================================================================


def run_official_ssdpp(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    prop_method: str = "word_cross_n2",
    max_depth: int = 3,
    beam_width: int = 10,
    max_rules: int = 5,
    max_hops: int = 3,
    positive_only: bool = True,
    alpha_gain: float = 1.0,
    min_support: Optional[int] = None,
) -> Dict[str, Any]:
    """Explicit two-stage `Stage 1 (Prop) -> Stage 2 (Official Hugo Proença RuleList SSD++)`."""
    if str(RULELIST_DIR) not in sys.path:
        sys.path.insert(0, str(RULELIST_DIR))
    from rulelist import SubgroupListCategorical

    df_all, dt_prop = build_stage1_dataframe(dataset, train_idx, prop_method=prop_method, max_hops=max_hops)
    t_sd0 = time.perf_counter()

    target_df = dataset.tables[dataset.schema.target_table]
    y = target_df[dataset.schema.target_column].to_numpy(dtype=np.int64)
    y_tr, y_te = y[train_idx], y[test_idx]
    n_feat = df_all.shape[1]

    # Pre-filter top-100 features by |WRAcc| if matrix is wide so RuleList beam search stays tractable
    X_tr_mat = df_all.iloc[train_idx].to_numpy(dtype=np.float64)
    yc = y_tr.astype(np.float64) - y_tr.mean()
    sc = (X_tr_mat * yc[:, None]).mean(axis=0)
    keep_idx = np.argsort(sc if positive_only else np.abs(sc))[::-1][: min(100, n_feat)]
    keep_cols = [df_all.columns[i] for i in keep_idx]

    X_tr_df = df_all.iloc[train_idx][keep_cols].astype(str).reset_index(drop=True)
    y_tr_s = pd.Series(y_tr.astype(str))
    X_te_df = df_all.iloc[test_idx][keep_cols].astype(str).reset_index(drop=True)

    # Suppress verbose iteration prints from RuleList
    import io
    from contextlib import redirect_stdout

    eff_min_sup = min_support if min_support is not None else max(3, int(0.01 * len(y_tr)))
    model = SubgroupListCategorical(
        max_depth=max_depth,
        beam_width=beam_width,
        min_support=eff_min_sup,
        max_rules=max_rules,
        alpha_gain=alpha_gain,
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        model.fit(X_tr_df, y_tr_s)

    dt_sd = float(time.perf_counter() - t_sd0)

    # Evaluate each discovered subgroup rule on train & test directly (disjoint list order)
    base_pos = float(y_tr.mean())
    covered_tr = np.zeros(len(y_tr), dtype=bool)
    covered_te = np.zeros(len(y_te), dtype=bool)
    pos_rules_str: List[str] = []
    pos_atomics: List[List[str]] = []
    pos_te_masks: List[np.ndarray] = []
    all_rules_count = int(getattr(model, "number_rules", 0))

    subgroups = getattr(model._rulelist, "subgroups", [])
    for sg in subgroups:
        tr_m = np.ones(len(y_tr), dtype=bool)
        te_m = np.ones(len(y_te), dtype=bool)
        parts: List[str] = []
        raw_cols: List[str] = []
        for item in sg.pattern:
            col = item.parent_variable
            val = str(item.activation_function.keywords["category"])
            tr_m &= (X_tr_df[col].to_numpy() == val)
            te_m &= (X_te_df[col].to_numpy() == val)
            parts.append(item.description)
            if val == "1":
                raw_cols.append(col)
        eff_tr = tr_m & (~covered_tr)
        eff_te = te_m & (~covered_te)
        covered_tr |= eff_tr
        covered_te |= eff_te
        if eff_tr.sum() == 0:
            continue
        p_in = float(y_tr[eff_tr].mean())
        if (not positive_only) or (p_in > base_pos):
            pos_rules_str.append(" AND ".join(parts))
            pos_atomics.append(_expand_compound_witems(raw_cols))
            pos_te_masks.append(eff_te)

    if pos_te_masks:
        top1_te = pos_te_masks[0]
        union_te = np.any(np.stack(pos_te_masks, axis=1), axis=1)
    else:
        top1_te = np.zeros(len(y_te), dtype=bool)
        union_te = np.zeros(len(y_te), dtype=bool)

    return {
        "backend": "official_rulelist_ssdpp",
        "prop_method": prop_method,
        "prop_feature_dim": int(n_feat),
        "prop_time_sec": round(dt_prop, 3),
        "sd_time_sec": round(dt_sd, 3),
        "total_time_sec": round(dt_prop + dt_sd, 3),
        "num_total_rules_found": all_rules_count,
        "num_subgroups_found": len(pos_rules_str),
        "top1_test_wracc": wracc(y_te.astype(np.float64), top1_te.astype(np.float64)),
        "top1_test_coverage": float(top1_te.mean()),
        "top1_test_mask": top1_te.astype(int).tolist(),
        "set_union_wracc": wracc(y_te.astype(np.float64), union_te.astype(np.float64)),
        "set_union_coverage": float(union_te.mean()),
        "rules": pos_rules_str,
        "rule_atomics": pos_atomics,
    }


# ============================================================================
# Official Baseline 3: Official Popper 5.0 (Exact & --noisy MaxSynth Mode)
# ============================================================================


def _export_popper_problem(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    work_dir: Path,
    max_train_examples: int = 300,
    max_body: int = 5,
    max_vars: int = 4,
    max_clauses: int = 2,
    seed: int = 42,
) -> Tuple[List[str], np.ndarray]:
    """Export a RelationalDataset into Popper 5.0's `exs.pl`, `bk.pl`, `bias.pl`."""
    schema = dataset.schema
    target_df = dataset.tables[schema.target_table]
    target_pk = schema.tables[schema.target_table].primary_key
    y = target_df[schema.target_column].to_numpy(dtype=np.int64)

    def _eid(tname: str, raw: Any) -> str:
        return f"e_{_sanitize_prolog_atom(tname)}_{_sanitize_prolog_atom(str(raw))}"

    # Build background knowledge facts
    bk_lines: List[str] = [":- style_check(-discontiguous)."]
    unary_preds: set[str] = set()
    binary_preds: set[str] = set()

    # Keep only rows reachable from train_idx U test_idx
    use_idx = np.unique(np.concatenate([train_idx, test_idx]))
    if len(train_idx) > max_train_examples:
        rng = np.random.default_rng(seed)
        pos_tr = train_idx[y[train_idx] == 1]
        neg_tr = train_idx[y[train_idx] == 0]
        n_pos = min(len(pos_tr), max_train_examples // 2)
        n_neg = min(len(neg_tr), max_train_examples - n_pos)
        tr_sub = np.concatenate(
            [
                rng.choice(pos_tr, size=n_pos, replace=False) if n_pos > 0 else np.array([], dtype=np.int64),
                rng.choice(neg_tr, size=n_neg, replace=False) if n_neg > 0 else np.array([], dtype=np.int64),
            ]
        )
    else:
        tr_sub = train_idx

    # Export all tables' categorical attribute facts (cap high-cardinality to top-12 per column)
    for tname, tspec in schema.tables.items():
        tdf = dataset.tables[tname]
        pk = tspec.primary_key
        for col in tspec.feature_columns:
            if col not in tdf.columns or pd.api.types.is_numeric_dtype(tdf[col]):
                continue
            s = tdf[col].astype(str)
            top_vals = set(s.value_counts().head(12).index)
            for row_pk, val in zip(tdf[pk], s):
                if val not in top_vals:
                    continue
                pred = f"{_sanitize_prolog_atom(tname)}_{_sanitize_prolog_atom(col)}_{_sanitize_prolog_atom(val)}"
                unary_preds.add(pred)
                bk_lines.append(f"{pred}({_eid(tname, row_pk)}).")

    # Export binary FK link facts
    for fk in schema.foreign_keys:
        p_df = dataset.tables[fk.parent_table]
        c_df = dataset.tables[fk.child_table]
        p_pk = schema.tables[fk.parent_table].primary_key
        c_pk = schema.tables[fk.child_table].primary_key
        pred = f"has_{_sanitize_prolog_atom(fk.child_table)}"
        # Join parent.parent_col == child.child_col
        p_map: Dict[Any, List[Any]] = {}
        for pk_v, join_v in zip(p_df[p_pk], p_df[fk.parent_col]):
            p_map.setdefault(join_v, []).append(pk_v)
        emitted = 0
        for c_pk_v, c_join_v in zip(c_df[c_pk], c_df[fk.child_col]):
            for p_pk_v in p_map.get(c_join_v, ()):
                bk_lines.append(f"{pred}({_eid(fk.parent_table, p_pk_v)}, {_eid(fk.child_table, c_pk_v)}).")
                emitted += 1
        if emitted > 0:
            binary_preds.add(pred)

    (work_dir / "bk.pl").write_text("\n".join(bk_lines) + "\n", encoding="utf-8")

    # Write examples file (exs.pl)
    ex_lines: List[str] = []
    for idx in tr_sub:
        atom = _eid(schema.target_table, target_df[target_pk].iloc[int(idx)])
        if y[int(idx)] == 1:
            ex_lines.append(f"pos(target({atom})).")
        else:
            ex_lines.append(f"neg(target({atom})).")
    (work_dir / "exs.pl").write_text("\n".join(ex_lines) + "\n", encoding="utf-8")

    # Write Popper bias file (bias.pl)
    bias_lines = [
        f"max_vars({max_vars}).",
        f"max_body({max_body}).",
        f"max_clauses({max_clauses}).",
        "head_pred(target, 1).",
    ]
    for p in sorted(binary_preds):
        bias_lines.append(f"body_pred({p}, 2).")
    for p in sorted(unary_preds):
        bias_lines.append(f"body_pred({p}, 1).")
    (work_dir / "bias.pl").write_text("\n".join(bias_lines) + "\n", encoding="utf-8")

    test_atoms = [_eid(schema.target_table, target_df[target_pk].iloc[int(i)]) for i in test_idx]
    return test_atoms, y[test_idx]


def run_official_popper(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    noisy: bool = True,
    timeout_sec: int = 15,
    max_train_examples: int = 300,
    max_body: int = 5,
    max_vars: int = 4,
    max_clauses: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Official Popper 5.0 (third_party/Popper, Clingo + SWI-Prolog + MaxSynth `--noisy`)."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="popper_run_") as tmp:
        work_dir = Path(tmp)
        test_atoms, y_te = _export_popper_problem(
            dataset,
            train_idx,
            test_idx,
            work_dir,
            max_train_examples=max_train_examples,
            max_body=max_body,
            max_vars=max_vars,
            max_clauses=max_clauses,
            seed=seed,
        )
        cmd = [
            sys.executable,
            str(POPPER_DIR / "popper.py"),
            str(work_dir),
            "--timeout",
            str(timeout_sec),
        ]
        if noisy:
            cmd.append("--noisy")
        env = {**os.environ, "PYTHONPATH": str(POPPER_DIR)}
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec + 10,
                env=env,
            )
            stdout = proc.stdout + "\n" + proc.stderr
        except subprocess.TimeoutExpired:
            stdout = ""

        # Parse learned Prolog clauses from Popper's SOLUTION block
        clauses: List[str] = []
        in_sol = False
        for line in stdout.splitlines():
            if "SOLUTION" in line and "*" in line:
                in_sol = True
                continue
            if in_sol:
                if "****" in line:
                    break
                # Strip timestamp prefix like "14.8s target(V0):- ..."
                cleaned = re.sub(r"^\s*\d+\.\d+s\s+", "", line).strip()
                if cleaned.startswith("target(") and cleaned.endswith("."):
                    clauses.append(cleaned)

        elapsed = float(time.perf_counter() - t0)
        if not clauses:
            return {
                "backend": "official_popper_5.0_noisy" if noisy else "official_popper_5.0_exact",
                "status": "no_solution",
                "time_sec": round(elapsed, 3),
                "test_wracc": 0.0,
                "test_coverage": 0.0,
                "test_accuracy": float(np.mean(y_te == 0)),
                "program": "",
                "clauses": [],
            }

        # Evaluate learned Prolog program on test_idx using SWI-Prolog
        eval_pl = work_dir / "eval.pl"
        eval_lines = [
            ":- style_check(-singleton).",
            ":- style_check(-discontiguous).",
            f":- consult('{work_dir / 'bk.pl'}').",
            *clauses,
            "run_eval :-",
        ]
        for atom in test_atoms:
            eval_lines.append(f"    (target({atom}) -> writeln(1) ; writeln(0)),")
        eval_lines.append("    halt.")
        eval_pl.write_text("\n".join(eval_lines) + "\n", encoding="utf-8")

        ev = subprocess.run(
            [SWIPL_BIN, "-q", "-s", str(eval_pl), "-g", "run_eval"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        preds_str = [ln.strip() for ln in ev.stdout.splitlines() if ln.strip() in ("0", "1")]
        if len(preds_str) == len(y_te):
            pred = np.array([int(x) for x in preds_str], dtype=np.float64)
        else:
            pred = np.zeros(len(y_te), dtype=np.float64)

        return {
            "backend": "official_popper_5.0_noisy" if noisy else "official_popper_5.0_exact",
            "status": "ok",
            "time_sec": round(elapsed, 3),
            "test_wracc": wracc(y_te.astype(np.float64), pred),
            "test_coverage": float(pred.mean()),
            "test_accuracy": float(np.mean((pred > 0.5) == (y_te == 1))),
            "program": " ".join(clauses),
            "clauses": clauses,
        }


# ============================================================================
# Official Baseline 4: Official PyTorch Geometric Relational GNN (Black-Box Ref)
# ============================================================================


class _PyGRGCNClassifier(nn.Module):
    """Official PyTorch Geometric RGCNConv over our entity-indexed relational token graph."""

    def __init__(self, vocab_size: int, num_relations: int = 5, hidden_dim: int = 48, num_layers: int = 2):
        super().__init__()
        from torch_geometric.nn import RGCNConv, global_mean_pool, global_max_pool

        self.emb = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.convs = nn.ModuleList([RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations) for _ in range(num_layers)])
        self.head = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self._mean_pool = global_mean_pool
        self._max_pool = global_max_pool

    def forward(self, x_ids: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        h = self.emb(x_ids)
        for conv in self.convs:
            h = F.relu(conv(h, edge_index, edge_type)) + h
        g = torch.cat([self._mean_pool(h, batch), self._max_pool(h, batch)], dim=-1)
        return self.head(g).squeeze(-1)


def run_pyg_rgcn_baseline(
    serialized: SerializedDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    hidden_dim: int = 48,
    num_layers: int = 2,
    epochs: int = 35,
    lr: float = 3e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Official PyTorch Geometric R-GCN black-box relational classifier reference."""
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Convert SerializedDataset instances into PyG Data graphs (schema-valid edges: rel in {1,2,3})
    def _to_pyg_list(indices: np.ndarray) -> List[Data]:
        graphs: List[Data] = []
        for idx in indices:
            i = int(idx)
            mask = serialized.attention_mask[i]
            m = int(mask.sum())
            toks = torch.as_tensor(serialized.token_ids[i, :m], dtype=torch.long)
            rel = serialized.edge_matrix[i, :m, :m]
            # Schema-valid edges: self (1), same_entity (2), fk_p2c (3), fk_c2p (4)
            src, dst = np.where((rel >= 1) & (rel <= 4))
            et = rel[src, dst] - 1
            edge_index = torch.as_tensor(np.stack([src, dst], axis=0), dtype=torch.long)
            edge_type = torch.as_tensor(et, dtype=torch.long)
            y_val = torch.tensor([float(serialized.y[i])], dtype=torch.float32)
            graphs.append(Data(x=toks, edge_index=edge_index, edge_type=edge_type, y=y_val))
        return graphs

    tr_loader = DataLoader(_to_pyg_list(train_idx), batch_size=64, shuffle=True)
    va_loader = DataLoader(_to_pyg_list(val_idx), batch_size=128, shuffle=False)
    te_loader = DataLoader(_to_pyg_list(test_idx), batch_size=128, shuffle=False)

    model = _PyGRGCNClassifier(vocab_size=len(serialized.vocab), num_relations=4, hidden_dim=hidden_dim, num_layers=num_layers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    y_tr_all = serialized.y[train_idx].astype(np.float64)
    p0 = float(np.clip(y_tr_all.mean(), 1e-4, 1.0 - 1e-4))

    best_val = -1e9
    best_state = None
    for _ in range(epochs):
        model.train()
        for batch in tr_loader:
            opt.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            yb = batch.y.view(-1)
            # Prior-balanced BCE (aligns threshold to p0, matching WRAcc)
            w = torch.where(yb > 0.5, 1.0 - p0, p0)
            loss = (F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * w).mean()
            loss.backward()
            opt.step()

        model.eval()
        va_preds, va_ys = [], []
        with torch.no_grad():
            for batch in va_loader:
                logits = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
                va_preds.append(torch.sigmoid(logits).numpy())
                va_ys.append(batch.y.view(-1).numpy())
        vp = np.concatenate(va_preds)
        vy = np.concatenate(va_ys)
        v_score = wracc(vy, (vp >= 0.5).astype(np.float64)) + 0.05 * auroc(vy, vp)
        if v_score > best_val:
            best_val = v_score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    te_preds, te_ys = [], []
    with torch.no_grad():
        for batch in te_loader:
            logits = model(batch.x, batch.edge_index, batch.edge_type, batch.batch)
            te_preds.append(torch.sigmoid(logits).numpy())
            te_ys.append(batch.y.view(-1).numpy())
    tp = np.concatenate(te_preds)
    ty = np.concatenate(te_ys)

    return {
        "backend": "official_pyg_rgcn",
        "time_sec": round(float(time.perf_counter() - t0), 3),
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "test_wracc": wracc(ty, (tp >= 0.5).astype(np.float64)),
        "test_auroc": auroc(ty, tp),
        "test_coverage": float((tp >= 0.5).mean()),
    }


# ============================================================================
# Official Baseline 7: Official Java TreeLiker (HiFi / RelF; Kuželka & Železný)
# ============================================================================

TREELIKER_JAR = REPO_ROOT / "third_party" / "python-rdm" / "rdm" / "wrappers" / "treeliker" / "bin" / "TreeLiker.jar"
JAVA_BIN = "/opt/homebrew/opt/openjdk/bin/java" if Path("/opt/homebrew/opt/openjdk/bin/java").exists() else "java"


def _parse_arff_binary(arff_text: str) -> Tuple[List[str], np.ndarray]:
    """Parse TreeLiker binary ARFF output into feature names and binary matrix (N, F)."""
    attrs: List[str] = []
    rows: List[List[int]] = []
    in_data = False
    for raw_ln in arff_text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("%"):
            continue
        low = ln.lower()
        if low.startswith("@attribute"):
            parts = ln.split()
            if len(parts) >= 2:
                attrs.append(parts[1].strip("'\""))
        elif low.startswith("@data"):
            in_data = True
        elif in_data:
            vals = [v.strip() for v in ln.split(",")]
            if len(vals) == len(attrs):
                # Last attribute is the class label
                rows.append([1 if v in ("+", "1", "true", "True", "yes") else 0 for v in vals[:-1]])
    feat_names = attrs[:-1] if attrs else []
    mat = np.asarray(rows, dtype=np.int8) if rows else np.zeros((0, len(feat_names)), dtype=np.int8)
    return feat_names, mat


def run_official_treeliker(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    algorithm: str = "hifi",
    max_hops: int = 4,
    max_degree: int = 5,
    min_frequency: float = 0.05,
    timeout_sec: int = 60,
    java_mem: str = "3G",
) -> Dict[str, Any]:
    """Run Official Java TreeLiker.jar (HiFi 2008 or RelF 2011) -> Official pysubgroup 2.0 DSSD."""
    import pysubgroup as ps
    from sqrt_sd.data.witemizer import _build_indexes, _extract_neighborhood

    t0 = time.perf_counter()
    schema = dataset.schema
    row_by_pk, adj = _build_indexes(dataset)
    target_df = dataset.tables[schema.target_table]
    target_pk_col = schema.tables[schema.target_table].primary_key
    target_pks = target_df[target_pk_col].tolist()
    y = target_df[schema.target_column].to_numpy(dtype=np.int64)

    template_items: List[str] = []
    seen_tmpl: set[str] = set()
    output_types: set[str] = set()

    def _add_tmpl(item: str, out_t: Optional[str] = None) -> None:
        if out_t is not None and out_t in output_types:
            return
        if item not in seen_tmpl:
            seen_tmpl.add(item)
            template_items.append(item)
            if out_t is not None:
                output_types.add(out_t)

    def _example_line(idx: int) -> str:
        t_pk = target_pks[int(idx)]
        entities, entity_edges = _extract_neighborhood(
            schema.target_table, t_pk, adj, max_hops=max_hops
        )
        # Map local_eid -> (table_name, symbolic_id)
        eid_info: Dict[int, Tuple[str, str]] = {}
        for local_eid, (tbl, pk_v, _) in enumerate(entities):
            eid_info[local_eid] = (tbl, f"{_sanitize_prolog_atom(tbl)}_{_sanitize_prolog_atom(str(pk_v))}")

        facts: List[str] = []
        # FK links
        for (u, v), etype in entity_edges.items():
            if etype != 3:  # EDGE_FK_PARENT_TO_CHILD == 3
                continue
            tu, su = eid_info[u]
            tv, sv = eid_info[v]
            t_v_clean = _sanitize_prolog_atom(tv)
            if tu == schema.target_table:
                pred = f"has_{t_v_clean}"
                facts.append(f"{pred}({sv})")
                _add_tmpl(f"{pred}(-{t_v_clean})", out_t=f"-{t_v_clean}")
            else:
                t_u_clean = _sanitize_prolog_atom(tu)
                pred = f"{t_u_clean}_has_{t_v_clean}"
                facts.append(f"{pred}({su}, {sv})")
                _add_tmpl(f"{pred}(+{t_u_clean}, -{t_v_clean})", out_t=f"-{t_v_clean}")

        # Row attributes
        for local_eid, (tbl, pk_v, _) in enumerate(entities):
            if tbl == schema.target_table:
                continue
            t_clean = _sanitize_prolog_atom(tbl)
            s_id = eid_info[local_eid][1]
            spec = schema.tables[tbl]
            row = row_by_pk[tbl][pk_v]
            for col in spec.feature_columns:
                val = row[col]
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                c_clean = _sanitize_prolog_atom(col)
                v_clean = _sanitize_prolog_atom(str(val))
                pred = f"{t_clean}_{c_clean}"
                facts.append(f"{pred}({s_id}, {v_clean})")
                _add_tmpl(f"{pred}(+{t_clean}, #{t_clean}_{c_clean})")

        lbl = "pos" if int(y[int(idx)]) == 1 else "neg"
        return f"{lbl} " + ", ".join(facts) if facts else lbl

    tr_lines = [_example_line(i) for i in train_idx]
    te_lines = [_example_line(i) for i in test_idx]
    tmpl_str = "[" + ", ".join(template_items) + "]"

    with tempfile.TemporaryDirectory(prefix="treeliker_run_") as tmp:
        td = Path(tmp)
        (td / "train.txt").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")
        (td / "test.txt").write_text("\n".join(te_lines) + "\n", encoding="utf-8")
        batch_lines = [
            "set(output_type, train_test)",
            "set(train_set, 'train.txt')",
            "set(test_set, 'test.txt')",
            f"set(algorithm, {algorithm})",
            f"set(template, {tmpl_str})",
            f"set(max_degree, {max_degree})",
            f"set(min_frequency, {min_frequency})",
            "set(output, conversion)",
            "work(yes)",
        ]
        (td / "run.treeliker").write_text("\n".join(batch_lines) + "\n", encoding="utf-8")
        try:
            cp = subprocess.run(
                [JAVA_BIN, f"-Xmx{java_mem}", "-cp", str(TREELIKER_JAR),
                 "ida.ilp.treeLiker.TreeLikerMain", "-batch", "run.treeliker"],
                cwd=str(td),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            tr_arff_p = td / "conversion" / "train.arff"
            te_arff_p = td / "conversion" / "test.arff"
            if not tr_arff_p.exists() or not te_arff_p.exists():
                return {
                    "backend": f"official_treeliker_{algorithm}",
                    "status": "error",
                    "stderr": (cp.stderr or cp.stdout)[-300:],
                    "prop_feature_dim": 0,
                    "top1_test_wracc": 0.0,
                    "total_time_sec": round(time.perf_counter() - t0, 3),
                }
            feat_names, X_tr = _parse_arff_binary(tr_arff_p.read_text(encoding="utf-8"))
            _, X_te = _parse_arff_binary(te_arff_p.read_text(encoding="utf-8"))
        except subprocess.TimeoutExpired:
            return {
                "backend": f"official_treeliker_{algorithm}",
                "status": "timeout",
                "prop_feature_dim": 0,
                "top1_test_wracc": 0.0,
                "total_time_sec": float(timeout_sec),
            }

    dt_prop = float(time.perf_counter() - t0)
    n_feat = X_tr.shape[1]
    if n_feat == 0 or len(X_tr) != len(train_idx) or len(X_te) != len(test_idx):
        return {
            "backend": f"official_treeliker_{algorithm}",
            "status": "empty",
            "prop_feature_dim": int(n_feat),
            "top1_test_wracc": 0.0,
            "total_time_sec": round(dt_prop, 3),
        }

    # Stage 2: Official pysubgroup 2.0 DSSD over TreeLiker features
    y_tr, y_te = y[train_idx], y[test_idx]
    yc = y_tr.astype(np.float64) - y_tr.mean()
    sc = (X_tr.astype(np.float64) * yc[:, None]).mean(axis=0)
    keep = np.argsort(-sc)[: min(128, n_feat)]
    cols = [f"tl_{j}" for j in keep]
    df_tr = pd.DataFrame(X_tr[:, keep], columns=cols)
    df_tr["__y__"] = y_tr
    df_te = pd.DataFrame(X_te[:, keep], columns=cols)

    conds = [ps.Condition(c, "eq", 1) for c in cols]
    target = ps.BinaryTarget().fit(df_tr, "__y__", 1)
    task = ps.SubgroupDiscoveryTask(df_tr, target, conds, qf=ps.WRAccQF(), result_set_size=3, depth=2)
    res_list = ps.DSSD(selection="cover", beam_width=12, alpha=0.5).execute(task)

    top1_te = np.zeros(len(test_idx), dtype=bool)
    rules_out: List[str] = []
    for _sc, rule in res_list:
        rc = getattr(rule, "conditions", None) or getattr(rule, "selectors", None) or []
        if not rc:
            continue
        m = np.ones(len(test_idx), dtype=bool)
        parts: List[str] = []
        for cond in rc:
            f = getattr(cond, "feature", getattr(cond, "attribute_name", None))
            v = getattr(cond, "value", getattr(cond, "attribute_value", 1))
            if f in df_te.columns:
                m &= (df_te[f].to_numpy() == v)
                orig_j = int(f.split("_")[1])
                parts.append(feat_names[orig_j] if orig_j < len(feat_names) else f)
        if not rules_out:
            top1_te = m
        rules_out.append(" AND ".join(parts))

    return {
        "backend": f"official_treeliker_{algorithm}",
        "status": "ok",
        "prop_feature_dim": int(n_feat),
        "prop_time_sec": round(dt_prop, 3),
        "total_time_sec": round(time.perf_counter() - t0, 3),
        "top1_test_wracc": wracc(y_te.astype(np.float64), top1_te.astype(np.float64)),
        "top1_test_coverage": float(top1_te.mean()),
        "rules": rules_out,
    }
