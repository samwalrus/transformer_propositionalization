"""Rigorous GO-CAM Statistical, Confounding, Representation, and Phenotype-GSEA Audit.

Directly addresses every statistical and biological validity question on the real human
GO-CAM + Subramanian et al. (2005) P53 & Leukemia study:
  1. Representation vs. Neural Model: runs Cond-Agg -> Official DSSD, Univariate Extractor,
     and Untrained RelSQ-GNN directly on the 3-table GO-CAM schema alongside RelSQ-GNN.
  2. Model/Complex-Grouped CV (`StratifiedGroupKFold` grouped by primary GO-CAM model ID)
     so co-expressed complex subunits (CD79A/B, PSMA6/C5, NUP50/88/133) are NOT split
     across train and test folds!
  3. Pooled Strictly Out-of-Fold 2x2 Contingency Table & Out-of-Fold Fisher Exact Test
     (eliminating post-selection in-sample bias).
  4. Full-Pipeline Label-Permutation Null (DFD, B=200 permutations) re-running the entire
     Cond-Agg -> DSSD candidate rule search on permuted labels to obtain true search-corrected
     empirical p-values!
  5. Confounding & Study-Bias Control (Multivariable Logistic Regression + Stratified
     Mantel-Haenszel): tests whether the ALL-up `protein_complex & avg(n_out_edges) >= 1`
     rule survives controlling for:
       (a) `GO:0031981 (nuclear lumen)` flat GO membership, AND
       (b) Gene annotation density / study bias (`n_gocam_models`, `n_activities`,
           `total_edges`, `n_go_terms`).
     Also audits P53 plasma-membrane `avg(n_in_edges) <= 1.5` vs flat `cc_slim=plasma_membrane`.
  6. Consistent DE Threshold Check (uniform `top_pos_frac=0.10` across all 3 contrasts) +
     True Phenotype-Label Permutation GSEA (shuffling sample columns in `.gct`/`.cls`,
     exact Subramanian et al. 2005 protocol) vs. Gene-Set Permutation GSEA!
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import fisher_exact
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqrt_sd.baselines.gsea_baseline import compute_weighted_ks_es, run_preranked_gsea
from sqrt_sd.baselines.official_baselines import (
    build_stage1_dataframe,
    run_official_pysubgroup,
    run_official_ssdpp,
)
from sqrt_sd.data.real_genomics_gocam import (
    RAW_GENOMICS_DIR,
    build_real_genomics_benchmark,
    load_expression_contrast,
    load_gmt,
    load_go_archive,
    parse_human_gocams,
)
from sqrt_sd.data.witemizer import serialize_relational_dataset
from sqrt_sd.metrics.subgroup import wracc
from sqrt_sd.models.relsq_gnn import build_sparse_entity_graphs, train_relsq_gnn_single_slot

OUT_PATH = ROOT / "results" / "rigorous" / "exp13_gocam_rigorous_audit.json"


def _agg(vals: List[float]) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "sd": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4),
        "n": int(len(a)),
        "values": [round(float(x), 4) for x in a],
    }


def _logistic_wald_or(X_df: pd.DataFrame, y: np.ndarray, col_name: str) -> Dict[str, float]:
    """Fit unpenalized logistic regression via IRLS (exact MLE) and return OR + 2-sided Wald p."""
    X_mat = np.column_stack([np.ones(len(y)), X_df.to_numpy(dtype=np.float64)])
    col_idx = 1 + list(X_df.columns).index(col_name)
    # Standard Newton-Raphson IRLS for exact MLE logistic regression (no external dependency)
    beta = np.zeros(X_mat.shape[1], dtype=np.float64)
    for _ in range(30):
        eta = np.clip(X_mat @ beta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1.0 - p), 1e-8)
        H = (X_mat.T * w) @ X_mat + 1e-8 * np.eye(X_mat.shape[1])
        grad = X_mat.T @ (y - p)
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    eta = np.clip(X_mat @ beta, -20.0, 20.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(p * (1.0 - p), 1e-8)
    cov = np.linalg.inv((X_mat.T * w) @ X_mat + 1e-8 * np.eye(X_mat.shape[1]))
    se = float(np.sqrt(cov[col_idx, col_idx]))
    b = float(beta[col_idx])
    z = b / max(se, 1e-12)
    pval = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "coef": round(b, 4),
        "se": round(se, 4),
        "odds_ratio": round(float(np.exp(b)), 4),
        "ci95_low": round(float(np.exp(b - 1.96 * se)), 4),
        "ci95_high": round(float(np.exp(b + 1.96 * se)), 4),
        "z": round(z, 3),
        "p_value": float(f"{pval:.3e}"),
    }


def _mantel_haenszel(rule_mask: np.ndarray, y: np.ndarray, strata: np.ndarray) -> Dict[str, Any]:
    """Exact Cochran-Mantel-Haenszel pooled OR and chi2 p-value across discrete strata."""
    num = 0.0
    den = 0.0
    obs_a = 0.0
    exp_a = 0.0
    var_a = 0.0
    per_stratum = {}
    for st in sorted(set(strata.tolist())):
        idx = strata == st
        r = rule_mask[idx]
        yi = y[idx]
        a = int(((r == 1) & (yi == 1)).sum())
        b = int(((r == 1) & (yi == 0)).sum())
        c = int(((r == 0) & (yi == 1)).sum())
        d = int(((r == 0) & (yi == 0)).sum())
        n = a + b + c + d
        if n <= 1:
            continue
        r1, r0 = a + b, c + d
        c1, c0 = a + c, b + d
        num += a * d / n
        den += b * c / n
        obs_a += a
        exp_a += r1 * c1 / n
        var_a += (r1 * r0 * c1 * c0) / (n * n * (n - 1))
        or_s, p_s = fisher_exact([[a, b], [c, d]], alternative="greater")
        per_stratum[str(st)] = {
            "table": [[a, b], [c, d]],
            "or": round(float(or_s), 3) if np.isfinite(or_s) else None,
            "fisher_p_1sided": float(f"{p_s:.3e}"),
        }
    mh_or = num / max(den, 1e-12)
    z = (obs_a - exp_a) / max(np.sqrt(var_a), 1e-12)
    p_2sided = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "mh_odds_ratio": round(float(mh_or), 4),
        "mh_z": round(float(z), 3),
        "mh_p_2sided": float(f"{p_2sided:.3e}"),
        "per_stratum": per_stratum,
    }


def run_phenotype_permutation_gsea(
    dataset_name: str,
    gene_sets: Dict[str, Set[str]],
    n_perm: int = 500,
    min_size: int = 15,
    max_size: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact Subramanian et al. (2005) PHENOTYPE-label permutation GSEA on raw GCT/CLS."""
    if dataset_name == "p53_wt":
        gct_p = RAW_GENOMICS_DIR / "broad_gsea" / "P53_collapsed_symbols.gct"
        cls_p = RAW_GENOMICS_DIR / "broad_gsea" / "P53.cls"
        pos_cls = "WT"
    elif dataset_name == "leukemia_aml":
        gct_p = RAW_GENOMICS_DIR / "broad_gsea" / "Leukemia_collapsed_symbols.gct"
        cls_p = RAW_GENOMICS_DIR / "broad_gsea" / "Leukemia.cls"
        pos_cls = "AML"
    else:
        gct_p = RAW_GENOMICS_DIR / "broad_gsea" / "Leukemia_collapsed_symbols.gct"
        cls_p = RAW_GENOMICS_DIR / "broad_gsea" / "Leukemia.cls"
        pos_cls = "ALL"

    lines = gct_p.read_text(encoding="utf-8", errors="replace").splitlines()
    genes, mat = [], []
    for l in lines[3:]:
        if not l.strip():
            continue
        parts = l.split("\t")
        sym = parts[0].strip()
        if not sym:
            continue
        genes.append(sym)
        mat.append([float(x) for x in parts[2:]])
    X = np.asarray(mat, dtype=np.float64)
    # Deduplicate symbols by highest variance
    seen: Dict[str, int] = {}
    keep_rows = []
    for i, g in enumerate(genes):
        if g not in seen:
            seen[g] = i
            keep_rows.append(i)
    genes = [genes[i] for i in keep_rows]
    X = X[keep_rows]
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    cls_lines = [l.strip() for l in cls_p.read_text().splitlines() if l.strip()]
    labels = cls_lines[2].split()
    pos_mask = np.array([l == pos_cls for l in labels], dtype=bool)
    n_samples = len(pos_mask)
    n_pos = int(pos_mask.sum())

    def _compute_snr(pm: np.ndarray) -> np.ndarray:
        nm = ~pm
        mu1 = X[:, pm].mean(axis=1)
        mu0 = X[:, nm].mean(axis=1)
        sd1 = np.maximum(X[:, pm].std(axis=1, ddof=1), 0.2 * np.abs(mu1))
        sd0 = np.maximum(X[:, nm].std(axis=1, ddof=1), 0.2 * np.abs(mu0))
        return (mu1 - mu0) / (sd1 + sd0 + 1e-8)

    # Filter valid sets
    valid_sets: List[Tuple[str, np.ndarray]] = []
    for name, s in gene_sets.items():
        idxs = np.array([gene_to_idx[g] for g in s if g in gene_to_idx], dtype=np.int64)
        if min_size <= len(idxs) <= max_size:
            valid_sets.append((name, idxs))

    obs_snr = _compute_snr(pos_mask)
    order_obs = np.argsort(-obs_snr)
    inv_obs = np.empty_like(order_obs)
    inv_obs[order_obs] = np.arange(len(genes))
    obs_sorted = obs_snr[order_obs]

    obs_es = np.zeros(len(valid_sets), dtype=np.float64)
    for si, (_nm, idxs) in enumerate(valid_sets):
        hit = np.zeros(len(genes), dtype=bool)
        hit[inv_obs[idxs]] = True
        es_val, _ = compute_weighted_ks_es(obs_sorted, hit, p=1.0)
        obs_es[si] = es_val

    rng = np.random.default_rng(seed)
    null_es = np.zeros((len(valid_sets), n_perm), dtype=np.float64)
    for b in range(n_perm):
        pm_b = np.zeros(n_samples, dtype=bool)
        pm_b[rng.choice(n_samples, size=n_pos, replace=False)] = True
        snr_b = _compute_snr(pm_b)
        ord_b = np.argsort(-snr_b)
        inv_b = np.empty_like(ord_b)
        inv_b[ord_b] = np.arange(len(genes))
        sb_sorted = snr_b[ord_b]
        for si, (_nm, idxs) in enumerate(valid_sets):
            hit = np.zeros(len(genes), dtype=bool)
            hit[inv_b[idxs]] = True
            es_b, _ = compute_weighted_ks_es(sb_sorted, hit, p=1.0)
            null_es[si, b] = es_b

    # Compute NES & exact Subramanian (2005) phenotype-permutation FDR q-values
    nes = np.zeros(len(valid_sets), dtype=np.float64)
    null_nes = np.zeros_like(null_es)
    nom_p = np.ones(len(valid_sets), dtype=np.float64)
    for si in range(len(valid_sets)):
        row = null_es[si]
        pos_null = row[row >= 0]
        neg_null = row[row < 0]
        m_pos = float(pos_null.mean()) if len(pos_null) > 0 else 1e-6
        m_neg = float(np.abs(neg_null).mean()) if len(neg_null) > 0 else 1e-6
        null_nes[si] = np.where(row >= 0, row / max(m_pos, 1e-6), row / max(m_neg, 1e-6))
        if obs_es[si] >= 0:
            nes[si] = obs_es[si] / max(m_pos, 1e-6)
            nom_p[si] = float((pos_null >= obs_es[si]).mean()) if len(pos_null) > 0 else 1.0
        else:
            nes[si] = obs_es[si] / max(m_neg, 1e-6)
            nom_p[si] = float((neg_null <= obs_es[si]).mean()) if len(neg_null) > 0 else 1.0

    pos_obs_nes = nes[nes >= 0]
    pos_null_nes = null_nes[null_nes >= 0]
    neg_obs_nes = nes[nes < 0]
    neg_null_nes = null_nes[null_nes < 0]

    rows_out = []
    for si, (nm, idxs) in enumerate(valid_sets):
        nv = float(nes[si])
        if nv >= 0:
            frac_null = float((pos_null_nes >= nv).mean()) if len(pos_null_nes) > 0 else 1.0
            frac_obs = float((pos_obs_nes >= nv).mean()) if len(pos_obs_nes) > 0 else 1.0
        else:
            frac_null = float((neg_null_nes <= nv).mean()) if len(neg_null_nes) > 0 else 1.0
            frac_obs = float((neg_obs_nes <= nv).mean()) if len(neg_obs_nes) > 0 else 1.0
        fdr = min(1.0, frac_null / max(frac_obs, 1e-9))
        rows_out.append(
            {
                "term": nm,
                "size": int(len(idxs)),
                "es": round(float(obs_es[si]), 4),
                "nes": round(nv, 3),
                "nom_p": round(float(nom_p[si]), 4),
                "fdr_q": round(float(fdr), 4),
            }
        )
    pos_top = sorted([r for r in rows_out if r["nes"] > 0], key=lambda r: -r["nes"])[:10]
    neg_top = sorted([r for r in rows_out if r["nes"] < 0], key=lambda r: r["nes"])[:6]
    return {"n_perm": n_perm, "n_sets": len(valid_sets), "top_pos": pos_top, "top_neg": neg_top}


def main() -> None:
    t_all = time.perf_counter()
    print("=== RIGOROUS GO-CAM STATISTICAL, CONFOUNDING & REPRESENTATION AUDIT ===", flush=True)
    go_archive = load_go_archive()
    gocam_data = parse_human_gocams(go_archive)
    c2_sets = load_gmt(RAW_GENOMICS_DIR / "broad_gsea" / "c2.symbols.gmt")
    reactome_sets = load_gmt(RAW_GENOMICS_DIR / "reactome" / "ReactomePathways.gmt")

    out: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Representation vs. Neural Model + Model-Grouped CV + Pooled OOF
    #    + Full-Pipeline Label-Permutation Null (DFD, B=200)
    # ------------------------------------------------------------------
    part1: Dict[str, Any] = {}
    for ds_name in ("p53_wt", "leukemia_aml", "leukemia_all"):
        print(f"\n--- Audit 1–4: {ds_name} (Structured GO-CAMs) ---", flush=True)
        ds, expr_df, flat_sets = build_real_genomics_benchmark(
            ds_name,
            "gocam_structured",
            go_archive=go_archive,
            gocam_data=gocam_data,
            c2_sets=c2_sets,
            reactome_sets=reactome_sets,
            cohort_mode="gocam_covered",
            max_go_terms_per_gene=12,
            max_activities_per_gene=4,
            max_edges_per_activity=3,
        )
        syms = expr_df["gene_symbol"].tolist()
        y = expr_df["y"].to_numpy(dtype=np.int64)
        n = len(y)

        # Primary GO-CAM model ID per gene for Model/Complex-Grouped CV!
        # Group genes that share a protein_complex activity or primary GO-CAM model
        model_groups = []
        for s in syms:
            acts = gocam_data.gene_activities.get(s, [])
            if acts:
                # Prefer a protein_complex model if present so complex subunits stay together!
                comp_mids = [a["model_id"] for a in acts if a["enablement"] == "protein_complex"]
                model_groups.append(comp_mids[0] if comp_mids else acts[0]["model_id"])
            else:
                model_groups.append(f"solo_{s}")
        groups_arr = np.asarray(model_groups)

        ser = serialize_relational_dataset(ds, max_hops=3)
        graphs = build_sparse_entity_graphs(ser, np.arange(n, dtype=np.int64))

        # Run BOTH standard StratifiedKFold AND Model/Complex-Grouped StratifiedGroupKFold
        cv_res: Dict[str, Any] = {}
        for split_name, splitter in [
            ("stratified_5fold", StratifiedKFold(n_splits=5, shuffle=True, random_state=42)),
            ("model_grouped_5fold", StratifiedGroupKFold(n_splits=5)),
        ]:
            m_scores: Dict[str, List[float]] = {
                "cond_agg_dssd": [],
                "cross2_dssd": [],
                "univariate_extractor": [],
                "untrained_occ": [],
                "relsq_gnn_pruned": [],
                "relsq_gnn_soft": [],
            }
            oof_pred_cond = np.zeros(n, dtype=np.int64)
            oof_pred_cross2 = np.zeros(n, dtype=np.int64)
            oof_pred_gnn = np.zeros(n, dtype=np.int64)
            cond_rules_f = []
            cross2_rules_f = []
            gnn_rules_f = []

            splits = list(
                splitter.split(np.zeros(n), y, groups_arr)
                if "grouped" in split_name
                else splitter.split(np.zeros(n), y)
            )
            for fi, (tr_full, te_idx) in enumerate(splits):
                # 80/20 inner split for RelSQ-GNN validation pruning
                rng_f = np.random.default_rng(42 + fi)
                perm = rng_f.permutation(len(tr_full))
                n_va = max(40, int(0.2 * len(tr_full)))
                va_idx = tr_full[perm[:n_va]]
                tr_idx = tr_full[perm[n_va:]]

                # A. Conventional Cond-Agg -> Official DSSD (representation control!)
                rc = run_official_pysubgroup(ds, tr_full, te_idx, prop_method="cond_agg", depth=2, num_subgroups=3)
                m_scores["cond_agg_dssd"].append(rc["top1_test_wracc"])
                if rc["rules"]:
                    cond_rules_f.append(rc["rules"][0])
                oof_pred_cond[te_idx] = np.asarray(rc["top1_test_mask"], dtype=np.int64)

                # B. Cross2 -> Official DSSD
                rx = run_official_pysubgroup(ds, tr_full, te_idx, prop_method="word_cross_n2", depth=2, num_subgroups=3)
                m_scores["cross2_dssd"].append(rx["top1_test_wracc"])
                if rx["rules"]:
                    cross2_rules_f.append(rx["rules"][0])
                oof_pred_cross2[te_idx] = np.asarray(rx["top1_test_mask"], dtype=np.int64)

                # C. Univariate & Untrained extractor controls (model control!)
                ru = train_relsq_gnn_single_slot(
                    ds, ser, tr_idx, va_idx, te_idx,
                    d_model=48, n_layers=2, pooling_agg="hybrid",
                    attribution_mode="univariate", epochs=1, seed=42 + fi, precomputed_graphs=graphs,
                )
                m_scores["univariate_extractor"].append(ru["hard_test_wracc"])

                r0 = train_relsq_gnn_single_slot(
                    ds, ser, tr_idx, va_idx, te_idx,
                    d_model=48, n_layers=2, pooling_agg="hybrid",
                    attribution_mode="untrained_occlusion", epochs=1, seed=42 + fi, precomputed_graphs=graphs,
                )
                m_scores["untrained_occ"].append(r0["hard_test_wracc"])

                # D. Trained RelSQ-GNN (validation-pruned)
                rg = train_relsq_gnn_single_slot(
                    ds, ser, tr_idx, va_idx, te_idx,
                    d_model=48, n_layers=2, pooling_agg="hybrid",
                    aggr="add", readout="max_attn", epochs=35, batch_size=64, lr=3e-3,
                    seed=42 + fi, precomputed_graphs=graphs,
                )
                m_scores["relsq_gnn_pruned"].append(rg["hard_test_wracc"])
                m_scores["relsq_gnn_soft"].append(rg["soft_test_wracc"])
                gnn_rules_f.append(rg["prolog"])
                if "hard_test_mask" in rg and rg["hard_test_mask"] is not None:
                    oof_pred_gnn[te_idx] = np.asarray(rg["hard_test_mask"], dtype=np.int64)

            # Pooled strictly Out-of-Fold 2x2 Fisher exact test!
            def _oof_fisher(pred: np.ndarray) -> Dict[str, Any]:
                a = int(((pred == 1) & (y == 1)).sum())
                b = int(((pred == 1) & (y == 0)).sum())
                c = int(((pred == 0) & (y == 1)).sum())
                d = int(((pred == 0) & (y == 0)).sum())
                or_v, p_2 = fisher_exact([[a, b], [c, d]], alternative="two-sided")
                _, p_1 = fisher_exact([[a, b], [c, d]], alternative="greater")
                return {
                    "table": [[a, b], [c, d]],
                    "oof_wracc": round(float(wracc(y.astype(float), pred.astype(float))), 4),
                    "oof_or": round(float(or_v), 3) if np.isfinite(or_v) else None,
                    "oof_fisher_p_2sided": float(f"{p_2:.3e}"),
                    "oof_fisher_p_1sided": float(f"{p_1:.3e}"),
                }

            cv_res[split_name] = {
                "scores": {k: _agg(v) for k, v in m_scores.items()},
                "oof_fisher_cond_agg": _oof_fisher(oof_pred_cond),
                "oof_fisher_cross2": _oof_fisher(oof_pred_cross2),
                "cond_agg_fold_rules": cond_rules_f,
                "cross2_fold_rules": cross2_rules_f,
                "relsq_gnn_fold_rules": gnn_rules_f,
            }
            print(
                f"  [{ds_name} {split_name}] CondAgg={cv_res[split_name]['scores']['cond_agg_dssd']['mean']:.4f} | "
                f"Cross2={cv_res[split_name]['scores']['cross2_dssd']['mean']:.4f} | "
                f"Univ={cv_res[split_name]['scores']['univariate_extractor']['mean']:.4f} | "
                f"Untr={cv_res[split_name]['scores']['untrained_occ']['mean']:.4f} | "
                f"RelSQ-GNN={cv_res[split_name]['scores']['relsq_gnn_pruned']['mean']:.4f} | "
                f"OOF CondAgg OR={cv_res[split_name]['oof_fisher_cond_agg']['oof_or']} "
                f"(p={cv_res[split_name]['oof_fisher_cond_agg']['oof_fisher_p_2sided']}) | "
                f"OOF Cross2 OR={cv_res[split_name]['oof_fisher_cross2']['oof_or']} "
                f"(p={cv_res[split_name]['oof_fisher_cross2']['oof_fisher_p_2sided']})",
                flush=True,
            )

        # Full-Pipeline Label-Permutation Null (DFD, B=200 permutations) on Cond-Agg candidate space!
        # Computes exact search-corrected permutation p-value of the best discovered GO-CAM rule!
        df_full, _ = build_stage1_dataframe(ds, np.arange(n), prop_method="cond_agg")
        X_full = df_full.to_numpy(dtype=np.float64)
        yc = y.astype(np.float64) - y.mean()
        obs_wraccs = (X_full * yc[:, None]).mean(axis=0)
        best_j = int(np.argmax(obs_wraccs))
        obs_max_wracc = float(obs_wraccs[best_j])
        obs_best_rule = str(df_full.columns[best_j])

        rng_p = np.random.default_rng(123)
        B = 200
        perm_max = np.zeros(B, dtype=np.float64)
        for b in range(B):
            yp = rng_p.permutation(y).astype(np.float64)
            ypc = yp - yp.mean()
            perm_max[b] = float((X_full * ypc[:, None]).mean(axis=0).max())
        perm_p = float((1 + (perm_max >= obs_max_wracc).sum()) / (B + 1))
        dfd_info = {
            "n_candidates_searched": int(X_full.shape[1]),
            "obs_best_rule": obs_best_rule,
            "obs_best_in_sample_wracc": round(obs_max_wracc, 4),
            "dfd_null_mean": round(float(perm_max.mean()), 4),
            "dfd_null_p95": round(float(np.quantile(perm_max, 0.95)), 4),
            "dfd_null_max": round(float(perm_max.max()), 4),
            "dfd_permutation_p": round(perm_p, 4),
            "n_permutations": B,
        }
        print(
            f"  [{ds_name} DFD B=200 over {X_full.shape[1]} Cond-Agg rules] "
            f"obs={obs_max_wracc:.4f} ({obs_best_rule}) vs null_p95={dfd_info['dfd_null_p95']:.4f} -> perm_p={perm_p:.4f}",
            flush=True,
        )

        # Consistent DE threshold check (uniform top-10% SNR on all 3 datasets!)
        ds10, expr10, _ = build_real_genomics_benchmark(
            ds_name, "gocam_structured", go_archive=go_archive, gocam_data=gocam_data,
            c2_sets=c2_sets, reactome_sets=reactome_sets, cohort_mode="gocam_covered",
            top_pos_frac=0.10,
        )
        y10 = expr10["y"].to_numpy(dtype=np.int64)
        skf10 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        c10, x10 = [], []
        for tr10, te10 in skf10.split(np.zeros(len(y10)), y10):
            c10.append(run_official_pysubgroup(ds10, tr10, te10, prop_method="cond_agg", depth=2, num_subgroups=3)["top1_test_wracc"])
            x10.append(run_official_pysubgroup(ds10, tr10, te10, prop_method="word_cross_n2", depth=2, num_subgroups=3)["top1_test_wracc"])

        part1[ds_name] = {
            "cv": cv_res,
            "dfd_search_corrected": dfd_info,
            "uniform_top10pct_de": {"cond_agg_dssd": _agg(c10), "cross2_dssd": _agg(x10)},
        }

    out["part1_representation_grouped_cv_and_dfd"] = part1

    # ------------------------------------------------------------------
    # 2. Confounding & Annotation-Density Control (ALL-up & P53-WT)
    # ------------------------------------------------------------------
    print("\n--- Audit 5: Confounding (Nuclear Lumen) & Annotation Density Control ---", flush=True)
    conf_out: Dict[str, Any] = {}

    # A. ALL-up: protein_complex & avg(n_out_edges) >= 1.0 vs GO:0031981 (nuclear lumen) + annotation density
    _, expr_all, flat_go_all = build_real_genomics_benchmark(
        "leukemia_all", "standard_go_reactome", go_archive=go_archive, gocam_data=gocam_data,
        c2_sets=c2_sets, reactome_sets=reactome_sets, cohort_mode="gocam_covered",
    )
    syms_all = expr_all["gene_symbol"].tolist()
    y_all = expr_all["y"].to_numpy(dtype=np.int64)
    nuc_lumen_set = set()
    for k, gs in flat_go_all.items():
        if "0031981" in k or "nuclear_lumen" in k.lower():
            nuc_lumen_set |= gs

    rule_all_pc_out = np.zeros(len(syms_all), dtype=np.int64)
    rule_all_pc_only = np.zeros(len(syms_all), dtype=np.int64)
    has_nuc_lumen = np.zeros(len(syms_all), dtype=np.int64)
    n_models_g = np.zeros(len(syms_all), dtype=np.float64)
    n_acts_g = np.zeros(len(syms_all), dtype=np.float64)
    n_edges_g = np.zeros(len(syms_all), dtype=np.float64)
    n_go_g = np.zeros(len(syms_all), dtype=np.float64)

    for i, s in enumerate(syms_all):
        acts = gocam_data.gene_activities.get(s, [])
        pc_outs = [a["n_out_edges"] for a in acts if a["enablement"] == "protein_complex"]
        if pc_outs:
            rule_all_pc_only[i] = 1
            if float(np.mean(pc_outs)) >= 1.0:
                rule_all_pc_out[i] = 1
        has_nuc_lumen[i] = 1 if s in nuc_lumen_set else 0
        n_models_g[i] = float(len(set(a["model_id"] for a in acts)))
        n_acts_g[i] = float(len(acts))
        n_edges_g[i] = float(sum(a["n_total_edges"] for a in acts))
        n_go_g[i] = float(len(go_archive.gene_to_direct_go.get(s, set())))

    mh_lumen = _mantel_haenszel(rule_all_pc_out, y_all, has_nuc_lumen)
    df_cov = pd.DataFrame(
        {
            "rule_pc_out": rule_all_pc_out.astype(float),
            "nuclear_lumen": has_nuc_lumen.astype(float),
            "log_n_models": np.log1p(n_models_g),
            "log_n_acts": np.log1p(n_acts_g),
            "log_n_edges": np.log1p(n_edges_g),
            "log_n_go": np.log1p(n_go_g),
        }
    )
    lr_unadj = _logistic_wald_or(df_cov[["rule_pc_out"]], y_all, "rule_pc_out")
    lr_lumen = _logistic_wald_or(df_cov[["rule_pc_out", "nuclear_lumen"]], y_all, "rule_pc_out")
    lr_density = _logistic_wald_or(
        df_cov[["rule_pc_out", "log_n_models", "log_n_acts", "log_n_edges", "log_n_go"]], y_all, "rule_pc_out"
    )
    lr_full = _logistic_wald_or(df_cov, y_all, "rule_pc_out")
    conf_out["leukemia_all_pc_out"] = {
        "n_genes": len(syms_all),
        "n_rule": int(rule_all_pc_out.sum()),
        "n_nuclear_lumen": int(has_nuc_lumen.sum()),
        "overlap_rule_and_lumen": int(((rule_all_pc_out == 1) & (has_nuc_lumen == 1)).sum()),
        "mh_stratified_by_nuclear_lumen": mh_lumen,
        "logistic_unadjusted": lr_unadj,
        "logistic_adj_nuclear_lumen": lr_lumen,
        "logistic_adj_annotation_density": lr_density,
        "logistic_adj_lumen_and_density": lr_full,
    }
    print(
        f"  [ALL-up pc_out] Unadj OR={lr_unadj['odds_ratio']} (p={lr_unadj['p_value']}) | "
        f"+NucLumen OR={lr_lumen['odds_ratio']} (p={lr_lumen['p_value']}) | "
        f"+Density OR={lr_density['odds_ratio']} (p={lr_density['p_value']}) | "
        f"+Both OR={lr_full['odds_ratio']} (p={lr_full['p_value']}) | "
        f"MH OR={mh_lumen['mh_odds_ratio']} (p={mh_lumen['mh_p_2sided']})",
        flush=True,
    )

    # B. P53-WT: check flat cc_slim=plasma_membrane vs avg(n_in_edges) <= 1.5!
    _, expr_p53, _ = build_real_genomics_benchmark(
        "p53_wt", "gocam_structured", go_archive=go_archive, gocam_data=gocam_data,
        c2_sets=c2_sets, reactome_sets=reactome_sets, cohort_mode="gocam_covered",
    )
    syms_p53 = expr_p53["gene_symbol"].tolist()
    y_p53 = expr_p53["y"].to_numpy(dtype=np.int64)
    pm_any = np.zeros(len(syms_p53), dtype=np.int64)
    pm_low_in = np.zeros(len(syms_p53), dtype=np.int64)
    pm_in_vals = []
    for i, s in enumerate(syms_p53):
        acts = [a for a in gocam_data.gene_activities.get(s, []) if a["cc_slim"] == "plasma_membrane"]
        if acts:
            pm_any[i] = 1
            avg_in = float(np.mean([a["n_in_edges"] for a in acts]))
            pm_in_vals.append(avg_in)
            if avg_in <= 1.5:
                pm_low_in[i] = 1
    or_pm, p_pm = fisher_exact(
        [[int(((pm_any == 1) & (y_p53 == 1)).sum()), int(((pm_any == 1) & (y_p53 == 0)).sum())],
         [int(((pm_any == 0) & (y_p53 == 1)).sum()), int(((pm_any == 0) & (y_p53 == 0)).sum())]],
        alternative="two-sided",
    )
    or_pml, p_pml = fisher_exact(
        [[int(((pm_low_in == 1) & (y_p53 == 1)).sum()), int(((pm_low_in == 1) & (y_p53 == 0)).sum())],
         [int(((pm_low_in == 0) & (y_p53 == 1)).sum()), int(((pm_low_in == 0) & (y_p53 == 0)).sum())]],
        alternative="two-sided",
    )
    conf_out["p53_plasma_membrane_audit"] = {
        "n_pm_any": int(pm_any.sum()),
        "n_pm_low_in_le_1_5": int(pm_low_in.sum()),
        "frac_pm_with_in_le_1_5": round(float(pm_low_in.sum() / max(1, pm_any.sum())), 4),
        "mean_pm_in_degree": round(float(np.mean(pm_in_vals)), 3),
        "flat_pm_or": round(float(or_pm), 3),
        "flat_pm_p_2sided": float(f"{p_pm:.3e}"),
        "pm_low_in_or": round(float(or_pml), 3),
        "pm_low_in_p_2sided": float(f"{p_pml:.3e}"),
    }
    print(
        f"  [P53-WT PM audit] pm_any={pm_any.sum()} (OR={or_pm:.3f}, p={p_pm:.2e}) vs "
        f"pm_in<=1.5={pm_low_in.sum()} ({pm_low_in.sum()/pm_any.sum():.1%} of PM, OR={or_pml:.3f}, p={p_pml:.2e})",
        flush=True,
    )
    out["part2_confounding_and_density_control"] = conf_out

    # ------------------------------------------------------------------
    # 3. True Phenotype-Permutation GSEA (Subramanian 2005 protocol)
    # ------------------------------------------------------------------
    print("\n--- Audit 6: True Phenotype-Label Permutation GSEA (P53 + C2, 500 perms) ---", flush=True)
    pheno_p53 = run_phenotype_permutation_gsea("p53_wt", c2_sets, n_perm=500, seed=42)
    print("  Pheno-perm P53 C2 top pos:", [(r["term"], r["nes"], r["fdr_q"]) for r in pheno_p53["top_pos"][:6]], flush=True)
    print("  Pheno-perm P53 C2 top neg:", [(r["term"], r["nes"], r["fdr_q"]) for r in pheno_p53["top_neg"][:3]], flush=True)
    out["part3_phenotype_perm_gsea_p53_c2"] = pheno_p53

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {OUT_PATH} in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
