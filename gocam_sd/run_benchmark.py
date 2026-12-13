"""Calibrated Multi-Cohort GO-CAM Relational SD Benchmark (Sample-Permuted + Donor Hold-Out).

Runs end-to-end across 23 donor-controlled human bulk, large-N, and single-cell contrasts:
  1. Full-genome GSEA (C2 + Reactome)
  2. Ontology-closed Flat-GO SEGS (Model-Grouped 5-Fold CV + nearest-flat-GO library)
  3. SEGS INTERACT baseline over high-confidence human STRING v12.0 PPI (combined_score >= 700)
  4. Calibrated 4-Stage GO-CAM Relational SD with:
       - Design-respecting SAMPLE/DONOR-LABEL permutation test (B=200)
       - Empirical null FPR calibration comparing gene-shuffling DFD, naive OOF Fisher, and sample-permuted OOF
       - Cross-contrast Benjamini-Hochberg FDR correction across all primary contrasts
       - Strictly out-of-fold Stage-4 multivariable adjustment (annotation density + mean/SD expression + top & nearest flat GO)
  5. Progressive 3-level GO-CAM schema ablation (Activity-only -> +Directed Edges -> +Cross2 & Cond-Agg)
  6. Stratified 50/50 Donor-Split Hold-Out Validation on large-N cohorts (N >= 80 donors)
  7. Zero-shot External Cohort Replication across 3 independent disease cohort pairs (Breast, Lung, Alzheimer's).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gocam_sd.baselines import (
    compute_flat_go_sample_perm_p,
    run_flat_go_segs,
    run_preranked_gsea,
    run_segs_interact_string,
)
from gocam_sd.datasets import (
    ExpressionContrast,
    bh_fdr,
    load_broad_contrast,
    load_geo_bulk_contrasts,
    load_kang2018_single_cell_contrasts,
    load_smajic2022_pd_midbrain_contrasts,
)
from gocam_sd.pruning import (
    _fisher_or_ci,
    run_donor_holdout_validation,
    run_four_stage_gocam_pipeline,
    run_schema_ablation,
    stage0_deduplicate_features,
    stage4_confounder_audit,
    wracc,
)
from gocam_sd.schema import (
    GOCAMKnowledgeBase,
    build_gocam_candidates,
    compute_annotation_density,
    compute_model_group_stats,
    compute_model_groups,
    compute_raw_connected_components,
    load_gocam_knowledge_base,
)

RESULTS_DIR = REPO_ROOT / "gocam_sd" / "results"


def evaluate_contrast(
    contrast: ExpressionContrast,
    kb: GOCAMKnowledgeBase,
    n_perm_sample: int = 200,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run all baselines, sample-permuted GO-CAM SD, schema ablation, and donor hold-out."""
    t0 = time.perf_counter()
    df_full = contrast.df
    all_genes = df_full["gene_symbol"].tolist()
    all_scores = df_full["score"].to_numpy(dtype=np.float64)

    # 1. Full-genome preranked GSEA (C2 + Reactome)
    gsea_c2 = run_preranked_gsea(all_genes, all_scores, kb.c2_sets, n_perm=300, top_k=3, seed=seed)
    gsea_react = run_preranked_gsea(all_genes, all_scores, kb.reactome_sets, n_perm=300, top_k=3, seed=seed)

    # 2. Restrict to GO-CAM-covered genes present on this platform
    covered = kb.covered_genes
    gc_row_mask = df_full["gene_symbol"].isin(covered).to_numpy()
    gocam_row_indices = np.where(gc_row_mask)[0]
    df_gc = df_full.iloc[gocam_row_indices].reset_index(drop=True)

    genes = df_gc["gene_symbol"].tolist()
    y = df_gc["y"].to_numpy(dtype=np.int64)
    scores = df_gc["score"].to_numpy(dtype=np.float64)
    mean_expr = df_gc["mean_expr"].to_numpy(dtype=np.float64)
    sd_expr = df_gc["sd_expr"].to_numpy(dtype=np.float64)
    n_genes = len(genes)
    n_pos = int(y.sum())

    if n_genes < 100 or n_pos < 15 or n_pos > n_genes - 15:
        return {"name": contrast.name, "status": f"skipped (n={n_genes}, n_pos={n_pos})"}, {}

    groups = compute_model_groups(genes, kb)
    raw_comps = compute_raw_connected_components(genes, kb)
    group_stats = {
        "louvain_communities": compute_model_group_stats(groups),
        "raw_connected_components": compute_model_group_stats(raw_comps),
    }
    density_df = compute_annotation_density(genes, kb)

    # 3. Ontology-closed Flat-GO SEGS + complete mask dictionary (for nearest-flat-GO adjustment!)
    flat_go_sets = kb.go_archive.gene_ontology_closed_terms(genes, min_size=15, max_frac=0.65)
    flat_go_res, top_flat_mask, all_flat_masks = run_flat_go_segs(genes, y, flat_go_sets, groups, n_splits=5, top_k=3)
    if contrast.X is not None and contrast.sample_labels is not None:
        flat_go_res["sample_perm_p_oof"] = compute_flat_go_sample_perm_p(
            all_flat_masks, groups, flat_go_res["oof_wracc"], contrast.X, contrast.sample_labels,
            contrast.direction, contrast.pair_ids, gocam_row_indices, top_pct=contrast.top_pct,
            n_perm=n_perm_sample, seed=seed,
        )

    # 4. SEGS INTERACT baseline over high-confidence human STRING v12.0 PPI (same genes & CV splits!)
    string_interact_res = run_segs_interact_string(genes, y, kb.string_ppi, kb.go_archive, groups, n_splits=5)
    # Also compute STRING coverage across ALL expressed genes on this platform
    string_genome_cov = round(
        100.0 * sum(1 for g in all_genes if g in kb.string_ppi) / max(1, len(all_genes)), 1
    )
    string_interact_res["genome_wide_ppi_coverage_pct"] = string_genome_cov

    # 5. Calibrated 4-Stage GO-CAM SD (with sample/donor-label permutation!)
    min_sup = max(15, int(0.015 * n_genes))
    candidates = build_gocam_candidates(genes, kb, min_support=min_sup, max_frac=0.85)
    gocam_res = run_four_stage_gocam_pipeline(
        genes=genes,
        y=y,
        all_candidates=candidates,
        groups=groups,
        density_df=density_df,
        top_flat_go_mask=top_flat_mask,
        all_flat_masks=all_flat_masks,
        gene_scores=scores,
        mean_expr=mean_expr,
        sd_expr=sd_expr,
        X_full=contrast.X,
        sample_labels=contrast.sample_labels,
        direction=contrast.direction,
        pair_ids=contrast.pair_ids,
        gocam_row_indices=gocam_row_indices,
        top_pct=contrast.top_pct,
        k_max=5,
        n_perm=n_perm_sample,
        seed=seed,
    )

    # 6. Progressive 3-level GO-CAM Schema Ablation (L1 Activity -> L2 +Directed Edges -> L3 +Joins/Aggs)
    ablation_res = run_schema_ablation(
        all_candidates=candidates,
        y=y,
        groups=groups,
        X_full=contrast.X,
        sample_labels=contrast.sample_labels,
        direction=contrast.direction,
        pair_ids=contrast.pair_ids,
        gocam_row_indices=gocam_row_indices,
        top_pct=contrast.top_pct,
        n_perm_ablation=100,
        seed=seed + 7,
    )

    # 7. Stratified 50/50 Donor-Split Hold-Out on Large-N cohorts (N_units >= 80 or >= 40 paired donors)
    n_units = contrast.n_pos_samples + contrast.n_neg_samples
    donor_holdout: Optional[Dict[str, Any]] = None
    if contrast.X is not None and contrast.sample_labels is not None and (
        n_units >= 80 and min(contrast.n_pos_samples, contrast.n_neg_samples) >= 16
    ):
        deduped, _ = stage0_deduplicate_features(candidates, jaccard_thresh=0.90)
        donor_holdout = run_donor_holdout_validation(
            X_full=contrast.X,
            sample_labels=contrast.sample_labels,
            direction=contrast.direction,
            pair_ids=contrast.pair_ids,
            gocam_row_indices=gocam_row_indices,
            top_pct=contrast.top_pct,
            deduped=deduped,
            all_candidates=candidates,
            density_df=density_df,
            mean_expr=mean_expr,
            sd_expr=sd_expr,
            all_flat_masks=all_flat_masks,
            n_splits=5,
            seed=seed,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    sp = gocam_res["sample_permutation"]
    mg = gocam_res["model_grouped_cv"]
    oof_adj = gocam_res["oof_confounder_audit"]
    de_s = contrast.de_summary
    print(
        f"  [{contrast.name:26s}] {de_s.get('n_pos_units',0):3d}v{de_s.get('n_neg_units',0):<3d} "
        f"FDR<0.05:{de_s.get('n_fdr05_dir',0):5d} | "
        f"MG-CV: GC={mg['mean_wracc']:+.4f} FG={flat_go_res['model_grouped_cv_wracc']:+.4f} "
        f"STR={string_interact_res.get('model_grouped_cv_wracc',0.0):+.4f} | "
        f"Sample-p_OOF={sp['sample_perm_p_oof']:.4f} | "
        f"OOF AdjOR={oof_adj['adj_full_or']:.2f} (p={oof_adj['adj_full_p']}) | "
        f"NullFPR(gDFD={sp['empirical_null_fpr_gene_dfd']}, Fish={sp['empirical_null_fpr_oof_fisher']}) ({elapsed}s)",
        flush=True,
    )

    rec = {
        "name": contrast.name,
        "domain": contrast.domain,
        "description": contrast.description,
        "de_method": contrast.de_method,
        "notes": contrast.notes,
        "de_summary": de_s,
        "n_gocam_genes": n_genes,
        "n_gocam_pos": n_pos,
        "base_rate": round(n_pos / n_genes, 4),
        "gocam_coverage_pct": round(100.0 * n_genes / max(1, len(all_genes)), 1),
        "model_group_stats": group_stats,
        "gsea_c2_top": gsea_c2["top_positive"],
        "gsea_reactome_top": gsea_react["top_positive"],
        "flat_go_segs": flat_go_res,
        "string_interact_segs": string_interact_res,
        "gocam_4stage": gocam_res,
        "schema_ablation": ablation_res,
        "donor_holdout_50_50": donor_holdout,
        "elapsed_sec": elapsed,
    }
    # Auxiliary handles for external cross-cohort replication (kept in memory only)
    ext_ctx = {
        "genes": genes,
        "y": y,
        "candidates": candidates,
        "density_df": density_df,
        "mean_expr": mean_expr,
        "sd_expr": sd_expr,
        "top_flat_mask": top_flat_mask,
        "all_flat_masks": all_flat_masks,
        "top_rules": gocam_res["dssd_audited_rules"][:3],
    }
    return rec, ext_ctx


def run_external_replications(
    pairs: List[Tuple[str, str, str]],
    ctx_by_name: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Zero-shot external replication: freeze top discovered rule from Cohort A, score on Cohort B."""
    out: List[Dict[str, Any]] = []
    for label, src_name, dst_name in pairs:
        if src_name not in ctx_by_name or dst_name not in ctx_by_name:
            continue
        src = ctx_by_name[src_name]
        dst = ctx_by_name[dst_name]
        if not src["top_rules"]:
            continue
        rule = src["top_rules"][0]
        rname = rule["name"]
        dst_cand = dst["candidates"].get(rname)
        if dst_cand is None:
            out.append({"pair": label, "source": src_name, "target": dst_name, "rule": rname, "status": "not_in_target"})
            continue
        m = dst_cand.mask
        y_dst = dst["y"]
        w_dst = wracc(m, y_dst)
        a = int(np.sum(m & (y_dst == 1)))
        b = int(np.sum(m & (y_dst == 0)))
        c = int(np.sum((~m) & (y_dst == 1)))
        d = int(np.sum((~m) & (y_dst == 0)))
        ext_or, ext_ci, ext_p = _fisher_or_ci(a, b, c, d)
        adj = stage4_confounder_audit(
            m, y_dst, dst["density_df"], dst["mean_expr"], dst["sd_expr"],
            dst["top_flat_mask"], dst["all_flat_masks"],
        )
        out.append(
            {
                "pair": label,
                "source": src_name,
                "target": dst_name,
                "rule_name": rname,
                "prolog": rule["prolog"],
                "source_wracc": rule["wracc"],
                "target_wracc": round(float(w_dst), 4),
                "target_or": ext_or,
                "target_ci95": ext_ci,
                "target_fisher_p": ext_p,
                "target_adj_or": adj["adj_full_or"],
                "target_adj_ci95": adj["adj_full_ci95"],
                "target_adj_p": adj["adj_full_p"],
                "target_jaccard_nearest_flat_go": adj["jaccard_vs_nearest_flat_go"],
                "target_nearest_flat_go": adj["nearest_flat_go_term"],
                "replicated_adj_p05": bool(adj["adj_full_or"] > 1.0 and adj["adj_full_p"] < 0.05),
            }
        )
    return out


def write_markdown_report(payload: Dict[str, Any], out_md: Path) -> None:
    lines: List[str] = [
        "# Calibrated Multi-Cohort GO-CAM Relational Subgroup Discovery Report",
        "",
        f"- **GO-CAM KB:** 1,520 models; `{payload['n_raw_activity_nodes']:,}` raw activity nodes & `{payload['n_raw_directed_edges']:,}` raw directed edges $\\to$ `{payload['n_gocam_activities']:,}` gene-indexed `(gene, activity)` rows & `{payload['n_gocam_edges']:,}` bidirectional edge-incidence rows covering `{payload['n_gocam_genes']:,}` unique human genes.",
        f"- **STRING v12.0 PPI (`score >= 700`):** `{payload['n_string_genes']:,}` human genes.",
        f"- **Uniform Target (`y`):** Top 15% directional $t$-statistic ($t > 0$) across all platform-tested genes (unbiased highest-mean-expression probe collapsing; biological donor/patient units).",
        "",
        "## 1. Primary Calibrated Benchmark Table (23 Donor-Controlled Contrasts)",
        "",
        "| Cohort | Units (Case vs Ctrl) | Tested / FDR<0.05 | GO-CAM MG-CV (±SD) | Flat-GO MG-CV (±SD) | STRING INTERACT (±SD) | Sample $p_{\\text{OOF}}$ (BH $q$) | OOF Adj OR (95% CI, $p$) | Null FPR (gDFD / Fisher) | **Supported?** |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in payload["cohorts"]:
        if "gocam_4stage" not in r:
            continue
        de = r["de_summary"]
        mg = r["gocam_4stage"]["model_grouped_cv"]
        fg = r["flat_go_segs"]
        st = r["string_interact_segs"]
        sp = r["gocam_4stage"]["sample_permutation"]
        oa = r["gocam_4stage"]["oof_confounder_audit"]
        sup = "**YES**" if r.get("supported_bh_oof") else "no"
        paired_tag = " (paired)" if de.get("is_paired") else ""
        lines.append(
            f"| `{r['name']}` | {de['n_pos_units']}v{de['n_neg_units']}{paired_tag} | "
            f"{de['n_genes_tested']:,} / {de['n_fdr05_dir']:,} | "
            f"{mg['mean_wracc']:+.4f} (±{mg['sd_wracc']:.4f}) | "
            f"{fg['model_grouped_cv_wracc']:+.4f} (±{fg['model_grouped_cv_sd']:.4f}) | "
            f"{st.get('model_grouped_cv_wracc', 0.0):+.4f} (±{st.get('model_grouped_cv_sd', 0.0):.4f}) | "
            f"{sp['sample_perm_p_oof']:.4f} ({r['bh_q_sample_oof']:.4f}) | "
            f"{oa['adj_full_or']:.2f} ({oa['adj_full_ci95'][0]:.2f}–{oa['adj_full_ci95'][1]:.2f}, $p={oa['adj_full_p']}$) | "
            f"{sp['empirical_null_fpr_gene_dfd']} / {sp['empirical_null_fpr_oof_fisher']} | {sup} |"
        )

    lines.extend(["", "## 2. Progressive GO-CAM Schema Ablation (MG-CV WRAcc & OOF OR)", "",
                  "| Cohort | L1 Activity-Only | L2 +Directed Edges | L3 +Joins & Cond-Agg | Winner |",
                  "|---|---:|---:|---:|---|"])
    for r in payload["cohorts"]:
        if "schema_ablation" not in r:
            continue
        ab = r["schema_ablation"]
        l1, l2, l3 = ab["L1_activity_only"], ab["L2_plus_directed_edges"], ab["L3_full_relational"]
        vals = [("L1", l1["oof_wracc"]), ("L2", l2["oof_wracc"]), ("L3", l3["oof_wracc"])]
        win = max(vals, key=lambda kv: kv[1])[0]
        lines.append(
            f"| `{r['name']}` | {l1['oof_wracc']:+.4f} (OR={l1['oof_or']:.2f}) | "
            f"{l2['oof_wracc']:+.4f} (OR={l2['oof_or']:.2f}) | "
            f"{l3['oof_wracc']:+.4f} (OR={l3['oof_or']:.2f}) | {win} |"
        )

    lines.extend(["", "## 3. 50/50 Stratified Donor-Split Hold-Out Validation (Large-N Cohorts)", "",
                  "| Cohort | Splits | Held-Out Donor WRAcc (±SD) | Median Test OR | Median Test Adj OR | Splits Adj $p<0.05$ | Split-0 Frozen Rule |",
                  "|---|---:|---:|---:|---:|---:|---|"])
    for r in payload["cohorts"]:
        dh = r.get("donor_holdout_50_50")
        if not dh or dh.get("n_splits", 0) == 0:
            continue
        ex = dh["example_split0"]
        lines.append(
            f"| `{r['name']}` | {dh['n_splits']} | {dh['mean_test_wracc']:+.4f} (±{dh['sd_test_wracc']:.4f}) | "
            f"{dh['median_test_or']:.2f} | {dh['median_test_adj_or']:.2f} | {dh['splits_adj_p05']}/{dh['n_splits']} | "
            f"`{ex['discovered_rule']}` (Test OR={ex['test_or']:.2f}, Adj OR={ex['test_adj_or']:.2f}, $p={ex['test_adj_p']}$) |"
        )

    lines.extend(["", "## 4. Zero-Shot External Cohort Replication", "",
                  "| Disease Pair | Source $\\to$ Target | Frozen Source Rule | Target OR (95% CI, $p$) | Target Adj OR ($p$) | Nearest Flat GO (Jaccard) | Replicated? |",
                  "|---|---|---|---|---|---|---|"])
    for rep in payload.get("external_replications", []):
        if "target_or" not in rep:
            continue
        lines.append(
            f"| {rep['pair']} | `{rep['source']}` $\\to$ `{rep['target']}` | `{rep['rule_name']}` | "
            f"{rep['target_or']:.2f} ({rep['target_ci95'][0]:.2f}–{rep['target_ci95'][1]:.2f}, $p={rep['target_fisher_p']}$) | "
            f"{rep['target_adj_or']:.2f} ($p={rep['target_adj_p']}$) | "
            f"`{rep['target_nearest_flat_go']}` ({rep['target_jaccard_nearest_flat_go']}) | "
            f"{'**YES**' if rep['replicated_adj_p05'] else 'no'} |"
        )

    lines.extend(["", "## 5. Donor & Multi-Region Pseudoreplication Audits", ""])
    if payload.get("geo_audits", {}).get("gse5281_multiregion_audit"):
        g5 = payload["geo_audits"]["gse5281_multiregion_audit"]
        lines.append(
            f"- **Bulk GSE5281 Alzheimer's Multi-Region Audit:** Treating 161 brain-region samples as independent yields "
            f"**{g5['n_fdr05_up_naive_161samples']:,}** FDR<0.05 up-genes vs. **{g5['n_fdr05_up_donor_43donors']:,}** after collapsing to "
            f"{g5['n_donors_collapsed']} unique donors ({g5['n_ad_donors']} AD vs. {g5['n_ctrl_donors']} Ctrl) — a **{g5['fdr05_inflation_factor']}×** inflation."
        )
    if payload.get("single_cell_donor_audit"):
        for ct, info in payload["single_cell_donor_audit"].get("per_cell_type_donor_audit", {}).items():
            lines.append(
                f"- **Kang 2018 scRNA-seq {ct}** ({info['n_donors']} paired donors): naive $p<0.05$ = {info['n_up_p05_naive']} vs. donor-paired = {info['n_up_p05_donor_pb']} (**{info['inflation_factor']}×**; top-15% $J={info['top15pct_jaccard']}$)."
            )
    if payload.get("pd_midbrain_donor_audit"):
        for ct, info in payload["pd_midbrain_donor_audit"].get("per_cell_type_donor_audit", {}).items():
            lines.append(
                f"- **Smajic 2022 snRNA-seq {ct}** (5 PD vs. 6 Ctrl donors): naive $p<0.05$ = {info['n_up_p05_naive']} (FDR<0.05: {info['n_up_fdr05_naive']}) vs. donor-PB $p<0.05$ = {info['n_up_p05_donor_pb']} (FDR<0.05: **{info['n_up_fdr05_donor_pb']}**) — **{info['inflation_factor']}×** inflation, $J={info['top15pct_jaccard']}$."
            )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    print("=== LOADING 1,520 HUMAN GO-CAMs + GO + REACTOME + C2 + STRING v12.0 PPI ===", flush=True)
    kb = load_gocam_knowledge_base()
    print(
        f"  GO-CAM: {kb.n_raw_activity_nodes:,} raw activity nodes, {kb.n_raw_directed_edges:,} raw directed edges -> "
        f"{len(kb.activities_df):,} gene-indexed rows, {len(kb.edges_df):,} incidence rows, {len(kb.covered_genes):,} genes\n"
        f"  STRING v12 (score>=700): {len(kb.string_ppi):,} human genes loaded in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    contrasts: List[ExpressionContrast] = []
    # 1. Large-N & Bulk GEO cohorts (donor-collapsed where repeated sections/regions exist!)
    geo_contrasts, geo_audits = load_geo_bulk_contrasts(top_pct=0.15)
    contrasts.extend(geo_contrasts)

    # 2. Classic Broad GSEA cohorts
    for bname in ("p53_wt", "leukemia_aml", "leukemia_all", "diabetes_dm2", "lung_boston"):
        try:
            contrasts.append(load_broad_contrast(bname, top_pct=0.15))
        except Exception as e:
            print(f"  [skip broad {bname}] {e}", flush=True)

    # 3. Multi-donor scRNA-seq (Kang 2018 paired) & snRNA-seq (Smajic 2022 5v6 PD Microglia)
    sc_contrasts, sc_audit = load_kang2018_single_cell_contrasts(top_pct=0.15)
    contrasts.extend(sc_contrasts)
    pd_sc_contrasts, pd_sc_audit = load_smajic2022_pd_midbrain_contrasts(top_pct=0.15)
    contrasts.extend(pd_sc_contrasts)

    print(f"\n=== RUNNING CALIBRATED BENCHMARK ON {len(contrasts)} DONOR-CONTROLLED CONTRASTS (B=200 SAMPLE PERMS) ===", flush=True)
    cohort_results: List[Dict[str, Any]] = []
    ctx_by_name: Dict[str, Dict[str, Any]] = {}
    for c in contrasts:
        rec, ctx = evaluate_contrast(c, kb, n_perm_sample=200, seed=42)
        cohort_results.append(rec)
        if ctx:
            ctx_by_name[c.name] = ctx

    # Cross-contrast Benjamini-Hochberg FDR across ALL evaluated primary contrasts!
    valid_idxs = [i for i, r in enumerate(cohort_results) if "gocam_4stage" in r]
    p_sample_oof = np.array([cohort_results[i]["gocam_4stage"]["sample_permutation"]["sample_perm_p_oof"] for i in valid_idxs])
    p_oof_fisher = np.array([cohort_results[i]["gocam_4stage"]["model_grouped_cv"]["oof_fisher_p"] for i in valid_idxs])
    q_sample_oof = bh_fdr(p_sample_oof)
    q_oof_fisher = bh_fdr(p_oof_fisher)

    n_supported = 0
    for k, i in enumerate(valid_idxs):
        r = cohort_results[i]
        r["bh_q_sample_oof"] = round(float(q_sample_oof[k]), 4)
        r["bh_q_oof_fisher"] = round(float(q_oof_fisher[k]), 4)
        mg = r["gocam_4stage"]["model_grouped_cv"]
        oa = r["gocam_4stage"]["oof_confounder_audit"]
        # STRICT UNIFIED GATE:
        #   1) Sample-permuted OOF WRAcc survives BH-FDR < 0.05 across ALL contrasts
        #   2) Positive out-of-fold WRAcc
        #   3) Out-of-fold predictions survive full Stage-4 adjustment (density + mean/SD expr + top & nearest flat GO)
        supported = bool(
            q_sample_oof[k] < 0.05
            and mg["oof_wracc"] > 0.0
            and oa["survives_confounders"]
        )
        r["supported_bh_oof"] = supported
        if supported:
            n_supported += 1

    # Zero-shot External Cohort Replications (bidirectional across 3 independent disease pairs)
    ext_pairs = [
        ("Breast Cancer", "breast_gse42568_up", "breast_gse10780_up"),
        ("Breast Cancer", "breast_gse10780_up", "breast_gse42568_up"),
        ("Lung Cancer", "lung_gse19188_up", "lung_gse19804_up"),
        ("Lung Cancer", "lung_gse19804_up", "lung_gse19188_up"),
        ("Alzheimer's (AD-up)", "ad_gse33000_up", "ad_gse5281_donor_up"),
        ("Alzheimer's (AD-down)", "ad_gse33000_down", "ad_gse5281_donor_down"),
    ]
    ext_reps = run_external_replications(ext_pairs, ctx_by_name)

    # Aggregate empirical null calibration statistics across all cohorts
    gdfd_fprs = [
        cohort_results[i]["gocam_4stage"]["sample_permutation"]["empirical_null_fpr_gene_dfd"]
        for i in valid_idxs
        if cohort_results[i]["gocam_4stage"]["sample_permutation"]["empirical_null_fpr_gene_dfd"] is not None
    ]
    fish_fprs = [
        cohort_results[i]["gocam_4stage"]["sample_permutation"]["empirical_null_fpr_oof_fisher"]
        for i in valid_idxs
        if cohort_results[i]["gocam_4stage"]["sample_permutation"]["empirical_null_fpr_oof_fisher"] is not None
    ]

    payload = {
        "n_raw_activity_nodes": int(kb.n_raw_activity_nodes),
        "n_raw_directed_edges": int(kb.n_raw_directed_edges),
        "n_gocam_activities": int(len(kb.activities_df)),
        "n_gocam_edges": int(len(kb.edges_df)),
        "n_gocam_genes": int(len(kb.covered_genes)),
        "n_string_genes": int(len(kb.string_ppi)),
        "n_primary_contrasts": len(valid_idxs),
        "n_supported_bh_oof": n_supported,
        "empirical_null_calibration_summary": {
            "mean_null_fpr_gene_dfd_at_005": round(float(np.mean(gdfd_fprs)), 3) if gdfd_fprs else 0.0,
            "median_null_fpr_gene_dfd_at_005": round(float(np.median(gdfd_fprs)), 3) if gdfd_fprs else 0.0,
            "mean_null_fpr_oof_fisher_at_005": round(float(np.mean(fish_fprs)), 3) if fish_fprs else 0.0,
            "median_null_fpr_oof_fisher_at_005": round(float(np.median(fish_fprs)), 3) if fish_fprs else 0.0,
            "nominal_target_alpha": 0.05,
        },
        "geo_audits": geo_audits,
        "single_cell_donor_audit": sc_audit,
        "pd_midbrain_donor_audit": pd_sc_audit,
        "cohorts": cohort_results,
        "external_replications": ext_reps,
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / "gocam_multicohort_benchmark.json"
    out_md = RESULTS_DIR / "REPORT.md"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    write_markdown_report(payload, out_md)
    print(
        f"\n[DONE] {n_supported}/{len(valid_idxs)} contrasts survived strict BH-corrected sample-permuted OOF + Stage-4 gate "
        f"| Null FPR: gene-DFD={payload['empirical_null_calibration_summary']['mean_null_fpr_gene_dfd_at_005']:.3f}, "
        f"OOF-Fisher={payload['empirical_null_calibration_summary']['mean_null_fpr_oof_fisher_at_005']:.3f} "
        f"| Total: {payload['total_elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
