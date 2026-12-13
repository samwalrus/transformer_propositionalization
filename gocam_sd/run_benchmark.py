"""End-to-end multi-cohort bulk + donor-aware single-cell GO-CAM Relational SD benchmark.

Evaluates the 4-stage rule-count control pipeline (NetSDM deduplication, anti-specialization
pruning, DSSD/MDL non-redundant selection, DFD permutation + model-grouped CV, and
study-bias + flat-GO confounder adjustment) alongside GSEA and Flat-GO SEGS across:
  - 7 public bulk expression cohorts (10 contrasts: P53, Leukemia AML/ALL, Diabetes,
    Lung Boston, Parkinson's GSE7621, Alzheimer's GSE5281, Breast Cancer GSE42568)
  - Real human single-cell RNA-seq with explicit donor + cell-type structure
    (Kang et al. 2018 GSE96583: 8 paired donors x IFN-beta across CD14+ Monocytes,
     CD4 T cells, B cells, NK cells, plus naive donor-ignored vs. donor-paired audit)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gocam_sd.baselines import run_flat_go_segs, run_preranked_gsea
from gocam_sd.datasets import (
    ExpressionContrast,
    build_celltype_csd_contrasts,
    load_broad_contrast,
    load_geo_bulk_contrasts,
    load_kang2018_single_cell_contrasts,
    load_smajic2022_pd_midbrain_contrasts,
)
from gocam_sd.pruning import run_four_stage_gocam_pipeline
from gocam_sd.schema import (
    GOCAMKnowledgeBase,
    build_gocam_candidates,
    compute_annotation_density,
    compute_model_groups,
    load_gocam_knowledge_base,
)

RESULTS_DIR = REPO_ROOT / "gocam_sd" / "results"


def evaluate_contrast(
    contrast: ExpressionContrast,
    kb: GOCAMKnowledgeBase,
    n_perm_dfd: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    df_full = contrast.df
    all_genes = df_full["gene_symbol"].tolist()
    all_scores = df_full["score"].to_numpy(dtype=np.float64)

    # 1. Full-genome GSEA (C2 + Reactome)
    gsea_c2 = run_preranked_gsea(all_genes, all_scores, kb.c2_sets, n_perm=300, top_k=3, seed=seed)
    gsea_react = run_preranked_gsea(all_genes, all_scores, kb.reactome_sets, n_perm=300, top_k=3, seed=seed)

    # 2. Restrict to GO-CAM-covered genes present on this platform
    covered = kb.covered_genes
    df_gc = df_full[df_full["gene_symbol"].isin(covered)].reset_index(drop=True)
    genes = df_gc["gene_symbol"].tolist()
    y = df_gc["y"].to_numpy(dtype=np.int64)
    scores = df_gc["score"].to_numpy(dtype=np.float64)
    n_genes = len(genes)
    n_pos = int(y.sum())

    if n_genes < 100 or n_pos < 15 or n_pos > n_genes - 15:
        return {
            "name": contrast.name,
            "status": f"skipped (n={n_genes}, n_pos={n_pos})",
        }

    groups = compute_model_groups(genes, kb)
    density_df = compute_annotation_density(genes, kb)

    # 3. Flat GO ontology-closed SEGS (model-grouped 5-fold CV + top flat GO mask)
    flat_go_sets = kb.go_archive.gene_ontology_closed_terms(genes, min_size=15, max_frac=0.65)
    flat_go_res, top_flat_mask = run_flat_go_segs(genes, y, flat_go_sets, groups, n_splits=5, top_k=3)

    # 4. 4-Stage Pruned GO-CAM Relational Subgroup Discovery
    min_sup = max(15, int(0.015 * n_genes))
    candidates = build_gocam_candidates(genes, kb, min_support=min_sup, max_frac=0.85)
    gocam_res = run_four_stage_gocam_pipeline(
        genes=genes,
        y=y,
        all_candidates=candidates,
        groups=groups,
        density_df=density_df,
        top_flat_go_mask=top_flat_mask,
        gene_scores=scores,
        k_max=5,
        n_perm=n_perm_dfd,
        seed=seed,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    sc = gocam_res["stage_counts"]
    dfd = gocam_res["dfd"]
    mg = gocam_res["model_grouped_cv"]
    print(
        f"  [{contrast.name:34s}] N={n_genes:4d} (pos={n_pos:3d}, {100*n_pos/n_genes:4.1f}%) | "
        f"Rules: {sc['raw_candidates']}->{sc['after_stage0_dedup']}->{sc['after_stage1_anti_spec']}"
        f"->DSSD:{sc['after_stage2_dssd_diverse']}/MDL:{sc['after_stage2_mdl_list']}->Val:{sc['after_stage4_validated']} | "
        f"DFD p={dfd['dfd_p_value']:.4f} | MG-CV: GO-CAM={mg['mean_wracc']:.4f} (OOF OR={mg['oof_or']:.2f}, p={mg['oof_fisher_p']}) "
        f"vs FlatGO={flat_go_res['model_grouped_cv_wracc']:.4f} ({elapsed}s)",
        flush=True,
    )

    return {
        "name": contrast.name,
        "domain": contrast.domain,
        "description": contrast.description,
        "de_method": contrast.de_method,
        "n_pos_samples": contrast.n_pos_samples,
        "n_neg_samples": contrast.n_neg_samples,
        "notes": contrast.notes,
        "n_full_genes": len(all_genes),
        "n_gocam_genes": n_genes,
        "n_gocam_pos": n_pos,
        "base_rate": round(n_pos / n_genes, 4),
        "gocam_coverage_pct": round(100.0 * n_genes / max(1, len(all_genes)), 1),
        "gsea_c2_top": gsea_c2["top_positive"],
        "gsea_reactome_top": gsea_react["top_positive"],
        "flat_go_segs": flat_go_res,
        "gocam_4stage": gocam_res,
        "elapsed_sec": elapsed,
    }


def write_markdown_report(results: Dict[str, Any], out_md: Path) -> None:
    lines: List[str] = [
        "# Multi-Cohort Bulk & Single-Cell GO-CAM Relational Subgroup Discovery Report",
        "",
        "## 1. Rule-Count Compression & Statistical Summary Across All Cohorts",
        "",
        "| Cohort | Domain | DE Method | $N_{\\text{GO-CAM}}$ (Pos%) | Raw $\\to$ S0 Dedup $\\to$ S1 Anti-Spec $\\to$ DSSD / MDL $\\to$ **Validated** | DFD $p$ | GO-CAM MG-CV WRAcc (OOF OR, $p$) | Flat-GO MG-CV WRAcc |",
        "|---|---|---|---:|---|---:|---|---:|",
    ]
    for r in results["cohorts"]:
        if "gocam_4stage" not in r:
            lines.append(f"| `{r['name']}` | — | — | {r.get('status', 'skipped')} | — | — | — | — |")
            continue
        sc = r["gocam_4stage"]["stage_counts"]
        dfd = r["gocam_4stage"]["dfd"]
        mg = r["gocam_4stage"]["model_grouped_cv"]
        fg = r["flat_go_segs"]
        funnel = (
            f"{sc['raw_candidates']} → {sc['after_stage0_dedup']} → {sc['after_stage1_anti_spec']} "
            f"→ {sc['after_stage2_dssd_diverse']} / {sc['after_stage2_mdl_list']} → **{sc['after_stage4_validated']}**"
        )
        lines.append(
            f"| `{r['name']}` | {r['domain']} | {r['de_method']} | {r['n_gocam_genes']} ({100*r['base_rate']:.1f}%) | "
            f"{funnel} | {dfd['dfd_p_value']:.4f} | {mg['mean_wracc']:.4f} ({mg['oof_or']:.2f}, $p={mg['oof_fisher_p']}$) | "
            f"{fg['model_grouped_cv_wracc']:.4f} |"
        )

    if results.get("single_cell_donor_audit") or results.get("pd_midbrain_donor_audit"):
        lines.extend(["", "## 2. Single-Cell Donor-Confounding & Pseudoreplication Audits", ""])
        if results.get("single_cell_donor_audit"):
            sc = results["single_cell_donor_audit"]
            lines.append(
                f"### Kang et al. (2018) GSE96583 — Lupus PBMC IFN-beta ({sc.get('n_total_singlets', 0):,} singlets, {len(sc.get('donors', []))} paired donors)"
            )
            for ct, info in sc.get("per_cell_type_donor_audit", {}).items():
                lines.append(
                    f"- **{ct}** ({info['n_stim_cells']} stim vs. {info['n_ctrl_cells']} ctrl cells, {info['n_donors']} paired donors): "
                    f"naive cell-level DE flags **{info['n_up_p05_naive_pseudoreplicated']}** up-genes ($p<0.05$) vs. "
                    f"**{info['n_up_p05_donor_paired_pseudobulk']}** under donor-paired pseudobulk "
                    f"(**{info['pseudoreplication_inflation_factor']}×** inflation; top-12% Jaccard = `{info['top12pct_jaccard_naive_vs_paired']}`)."
                )
        if results.get("pd_midbrain_donor_audit"):
            pd_sc = results["pd_midbrain_donor_audit"]
            lines.extend(
                [
                    "",
                    f"### Smajic et al. (Brain, 2022) GSE157783 — Human Midbrain Parkinson's ({pd_sc.get('n_total_nuclei', 0):,} nuclei, {pd_sc.get('n_pd_donors', 0)} PD vs. {pd_sc.get('n_ctrl_donors', 0)} Control donors)",
                ]
            )
            for ct, info in pd_sc.get("per_cell_type_donor_audit", {}).items():
                lines.append(
                    f"- **{ct}** ({info['n_pd_nuclei']} PD vs. {info['n_ctrl_nuclei']} Ctrl nuclei): "
                    f"naive cell-level DE flags **{info['n_up_p05_naive_pseudoreplicated']}** PD-up genes ($p<0.05$) vs. "
                    f"**{info['n_up_p05_donor_pseudobulk']}** under donor-level pseudobulk "
                    f"(**{info['pseudoreplication_inflation_factor']}×** pseudoreplication inflation; top-12% Jaccard = `{info['top12pct_jaccard_naive_vs_donor_pb']}`)."
                )

    lines.extend(["", "## 3. Per-Cohort Validated Mechanistic GO-CAM Rules vs. GSEA & Flat GO", ""])
    for r in results["cohorts"]:
        if "gocam_4stage" not in r:
            continue
        lines.append(f"### `{r['name']}` — {r['description']}")
        gsea_str = ", ".join(f"`{g['term']}` (NES {g['nes']})" for g in r["gsea_reactome_top"][:2]) or "none"
        fg_top = r["flat_go_segs"]["top_terms"]
        fg_str = (
            f"`{fg_top[0]['term']}` (WRAcc={fg_top[0]['wracc']:.4f}, OR={fg_top[0]['or']})"
            if fg_top
            else "none"
        )
        lines.append(f"- **Top GSEA (Reactome):** {gsea_str}")
        lines.append(f"- **Top Flat GO (SEGS):** {fg_str}")
        val = r["gocam_4stage"]["validated_mechanistic_rules"]
        mdl = r["gocam_4stage"]["mdl_rule_list"]
        lines.append(f"- **MDL Rule List (`SSD++` automatic stopping):** {len(mdl)} rules selected")
        if not val:
            dfd = r["gocam_4stage"]["dfd"]
            lines.append(
                f"- **Validated GO-CAM Rules (Stage 4):** **0 rules** "
                f"(DFD $p={dfd['dfd_p_value']:.4f}$, obs best={dfd['obs_best_wracc']:.4f} vs null p95={dfd['dfd_null_p95']:.4f})"
            )
            # Still show top unvalidated DSSD candidate for transparency
            aud = r["gocam_4stage"]["dssd_audited_rules"]
            if aud:
                a0 = aud[0]
                lines.append(
                    f"  - *Top unvalidated candidate (filtered out):* `{a0['prolog']}` "
                    f"(WRAcc={a0['wracc']:.4f}, unadj OR={a0['unadj_or']}, adj OR={a0['adj_both_or']}, adj $p={a0['adj_both_p']}$)"
                )
        else:
            lines.append(f"- **Validated GO-CAM Rules (Stage 4 — survived DFD + study-bias + flat-GO adjustment):** **{len(val)} rules**")
            for vr in val:
                lines.append(
                    f"  - `{vr['prolog']}`\n"
                    f"    - Cov={vr['n_covered']} ({100*vr['coverage']:.1f}%), Prec={100*vr['precision']:.1f}% vs {100*vr['base_rate']:.1f}%, "
                    f"WRAcc={vr['wracc']:.4f}, Unadj OR={vr['unadj_or']} ($p={vr['unadj_p']}$), "
                    f"**Adj OR={vr['adj_both_or']}** (95% CI {vr['adj_both_ci95']}, $p={vr['adj_both_p']}$), "
                    f"Jaccard vs Top Flat GO={vr['jaccard_vs_top_flat_go']}\n"
                    f"    - Top DE genes: {', '.join(f'`{g}`' for g in vr['top_de_genes'][:8])}"
                )
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    print("=== LOADING 1,520 HUMAN GO-CAMs + GO-BASIC.OBO + GOA + REACTOME + C2 ===", flush=True)
    kb = load_gocam_knowledge_base()
    print(
        f"  Loaded {len(kb.activities_df):,} GO-CAM activities, {len(kb.edges_df):,} causal edges, "
        f"{len(kb.covered_genes):,} unique GO-CAM genes in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    contrasts: List[ExpressionContrast] = []
    # 1. Broad GSEA classics
    for bname in ("p53_wt", "leukemia_aml", "leukemia_all", "diabetes_dm2", "lung_boston"):
        try:
            contrasts.append(load_broad_contrast(bname))
        except Exception as e:
            print(f"  [skip broad {bname}] {e}", flush=True)

    # 2. GEO bulk disease cohorts (PD, AD, Breast Cancer)
    try:
        contrasts.extend(load_geo_bulk_contrasts())
    except Exception as e:
        print(f"  [skip geo bulk] {e}", flush=True)

    # 3. Single-cell Kang 2018 GSE96583 (donor-paired pseudobulk + naive unadjusted audit)
    sc_audit: Dict[str, Any] = {}
    try:
        sc_contrasts, sc_audit = load_kang2018_single_cell_contrasts()
        contrasts.extend(sc_contrasts)
    except Exception as e:
        print(f"  [skip single-cell GSE96583] {e}", flush=True)

    # 4. Single-nucleus Smajic 2022 GSE157783 Human Midbrain PD (5 PD vs 6 Control donors)
    pd_sc_audit: Dict[str, Any] = {}
    try:
        pd_sc_contrasts, pd_sc_audit = load_smajic2022_pd_midbrain_contrasts()
        contrasts.extend(pd_sc_contrasts)
    except Exception as e:
        print(f"  [skip single-nucleus GSE157783] {e}", flush=True)

    # 5. Contrasting Subgroup Discovery (Langohr et al. 2013) across Single-Cell Types!
    try:
        csd_contrasts = build_celltype_csd_contrasts(contrasts)
        contrasts.extend(csd_contrasts)
    except Exception as e:
        print(f"  [skip cell-type CSD] {e}", flush=True)

    print(f"\n=== RUNNING 4-STAGE PRUNED GO-CAM BENCHMARK ON {len(contrasts)} CONTRASTS ===", flush=True)
    cohort_results: List[Dict[str, Any]] = []
    for c in contrasts:
        cohort_results.append(evaluate_contrast(c, kb, n_perm_dfd=200, seed=42))

    payload = {
        "n_gocam_activities": int(len(kb.activities_df)),
        "n_gocam_edges": int(len(kb.edges_df)),
        "n_gocam_genes": int(len(kb.covered_genes)),
        "single_cell_donor_audit": sc_audit,
        "pd_midbrain_donor_audit": pd_sc_audit,
        "cohorts": cohort_results,
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / "gocam_multicohort_benchmark.json"
    out_md = RESULTS_DIR / "REPORT.md"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    write_markdown_report(payload, out_md)
    print(f"\n[DONE] Saved {out_json} and {out_md} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
