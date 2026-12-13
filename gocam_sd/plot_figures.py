"""Generate three publication-grade figures for the calibrated 23-cohort GO-CAM SD audit.

Figures (all strictly single-unit axes, out-of-sample ORs only):
  1. fig1_null_calibration_and_comparison.pdf
       (a) Empirical Type-I error under sample-permuted real co-expression (Gene-DFD vs OOF-Fisher vs nominal 5%)
       (b) Head-to-head Balanced Community-Grouped 5-Fold CV WRAcc: Flat-GO SEGS vs STRING INTERACT vs GO-CAM
  2. fig2_holdout_replication_and_ablation.pdf
       (a) Strictly Out-of-Sample ORs (50/50 Donor Hold-Out & External Replication): Unadjusted vs Nearest-Flat-GO Adjusted
       (b) Progressive GO-CAM Schema Ablation (L1 Activity-Only -> L2 +Directed Edges -> L3 +Joins/Aggs)
  3. fig3_donor_pseudoreplication_audit.pdf
       (a) Donor Pseudoreplication Inflation (p < 0.05 ratio) & Top-15% Jaccard
       (b) Spurious Genome-Wide FDR < 0.05 Gene Counts (Naive Cell-Level vs Donor Pseudobulk)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = REPO_ROOT / "gocam_sd" / "results" / "gocam_multicohort_benchmark.json"
FIG_DIR = REPO_ROOT / "gocam_sd" / "paper" / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def plot_fig1_calibration_and_baselines(data: dict) -> None:
    cohorts = {c["name"]: c for c in data["cohorts"] if "gocam_4stage" in c}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel (a): Empirical Type-I error under sample-permuted real co-expression
    sel_cal = [
        ("breast_gse42568_up", "Breast GSE42568"),
        ("breast_gse10780_up", "Breast GSE10780"),
        ("ad_gse5281_donor_down", "AD GSE5281 (donor)"),
        ("ad_gse33000_up", "AD GSE33000 (310v157)"),
        ("colorectal_gse20916_up", "Colorectal GSE20916"),
        ("lung_gse19804_up", "Lung GSE19804 (paired)"),
        ("sc_ifnb_cd14_monocytes", "scRNA Monocytes (8v8)"),
        ("sc_pd_microglia_up", "snRNA PD Microglia (5v6)"),
        ("diabetes_dm2", "Diabetes DM2 (null)"),
    ]
    labels_a = [lbl for _, lbl in sel_cal] + ["23-Cohort Mean"]
    gdfd_vals = [100.0 * cohorts[k]["gocam_4stage"]["sample_permutation"]["empirical_null_fpr_gene_dfd"] for k, _ in sel_cal]
    fish_vals = [100.0 * cohorts[k]["gocam_4stage"]["sample_permutation"]["empirical_null_fpr_oof_fisher"] for k, _ in sel_cal]
    gdfd_vals.append(100.0 * data["empirical_null_calibration_summary"]["mean_null_fpr_gene_dfd_at_005"])
    fish_vals.append(100.0 * data["empirical_null_calibration_summary"]["mean_null_fpr_oof_fisher_at_005"])

    y = np.arange(len(labels_a))
    h = 0.36
    ax1.barh(y + h / 2, gdfd_vals, height=h, color="#d62728", alpha=0.88, label="Gene-Shuffling DFD (p<0.05)")
    ax1.barh(y - h / 2, fish_vals, height=h, color="#ff7f0e", alpha=0.88, label="Balanced OOF Fisher (p<0.05)")
    ax1.axvline(5.0, color="#1f77b4", ls="--", lw=1.3, label="Nominal alpha = 5%")
    ax1.axhline(len(labels_a) - 1.5, color="#888888", ls=":", lw=0.8)

    for yi, (gv, fv) in enumerate(zip(gdfd_vals, fish_vals)):
        ax1.text(gv + 1.2, yi + h / 2, f"{gv:.0f}%", va="center", fontsize=6.7, color="#9e1b1c", fontweight="bold" if yi == len(labels_a) - 1 else "normal")
        ax1.text(fv + 1.2, yi - h / 2, f"{fv:.0f}%", va="center", fontsize=6.7, color="#b35900", fontweight="bold" if yi == len(labels_a) - 1 else "normal")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 95)
    ax1.set_xlabel("Empirical False-Positive Rate on Sample-Permuted Nulls (%)")
    ax1.set_title("(a) Null Type-I Error Under Real Co-Expression", fontweight="bold")
    ax1.grid(axis="x", alpha=0.25, ls=":")
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2, fontsize=7.0)

    # Panel (b): Head-to-head Balanced Community-Grouped 5-Fold CV WRAcc
    sel_b = [
        ("sc_ifnb_cd14_monocytes", "scRNA Monocytes (8v8)"),
        ("sc_ifnb_cd4_t_cells", "scRNA CD4 T (8v8)"),
        ("leukemia_all", "Leukemia ALL (24v24)"),
        ("ad_gse33000_up", "AD GSE33000-up (310v157)"),
        ("breast_gse42568_up", "Breast GSE42568 (104v17)"),
        ("hd_gse33000_up", "HD GSE33000-up (157v157)"),
        ("ad_gse5281_donor_down", "AD GSE5281-dn (30v13)"),
        ("lung_gse19188_up", "Lung GSE19188 (91v65)"),
        ("lung_gse19804_up", "Lung GSE19804 (60v60)"),
        ("pd_gse7621_down", "PD GSE7621-dn (16v9)"),
        ("sc_pd_microglia_up", "snRNA PD Microglia (5v6)"),
        ("diabetes_dm2", "Diabetes DM2 (17v17)"),
    ]
    labels_b = [lbl for _, lbl in sel_b] + ["23-Cohort Mean"]
    fg_w = [cohorts[k]["flat_go_segs"]["model_grouped_cv_wracc"] for k, _ in sel_b]
    str_w = [cohorts[k]["string_interact_segs"]["model_grouped_cv_wracc"] for k, _ in sel_b]
    gc_w = [cohorts[k]["gocam_4stage"]["model_grouped_cv"]["mean_wracc"] for k, _ in sel_b]
    fg_p = [cohorts[k]["flat_go_segs"].get("sample_perm_p_oof", 1.0) for k, _ in sel_b]
    gc_p = [cohorts[k]["gocam_4stage"]["sample_permutation"]["sample_perm_p_oof"] for k, _ in sel_b]

    all_c = list(cohorts.values())
    fg_w.append(float(np.mean([c["flat_go_segs"]["model_grouped_cv_wracc"] for c in all_c])))
    str_w.append(float(np.mean([c["string_interact_segs"]["model_grouped_cv_wracc"] for c in all_c])))
    gc_w.append(float(np.mean([c["gocam_4stage"]["model_grouped_cv"]["mean_wracc"] for c in all_c])))
    fg_p.append(1.0)
    gc_p.append(1.0)

    y2 = np.arange(len(labels_b))
    h2 = 0.27
    ax2.barh(y2 - h2, fg_w, height=h2, color="#4c78a8", alpha=0.90, label="Flat-GO SEGS (10/23 perm p<0.05)")
    ax2.barh(y2, str_w, height=h2, color="#72b7b2", alpha=0.90, label="STRING v12 INTERACT (64-82% cov)")
    ax2.barh(y2 + h2, gc_w, height=h2, color="#e45756", alpha=0.90, label="GO-CAM 4-Stage (1/23 perm p<0.05)")
    ax2.axvline(0.0, color="#444444", lw=0.8)
    ax2.axhline(len(labels_b) - 1.5, color="#888888", ls=":", lw=0.8)

    for yi, (fw, fp, gw, gp) in enumerate(zip(fg_w, fg_p, gc_w, gc_p)):
        if fp < 0.05:
            ax2.text(max(fw, 0) + 0.0007, yi - h2, "*", va="center", fontsize=8.5, fontweight="bold", color="#264b73")
        if gp < 0.05:
            ax2.text(max(gw, 0) + 0.0007, yi + h2, "*", va="center", fontsize=8.5, fontweight="bold", color="#9e1b1c")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(labels_b)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.005, 0.041)
    ax2.set_xlabel("Balanced Community-Grouped 5-Fold CV Test WRAcc")
    ax2.set_title("(b) Out-of-Fold Generalization (* sample-perm p<0.05)", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25, ls=":")
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2, fontsize=7.0)

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig1_null_calibration_and_comparison.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig1_null_calibration_and_comparison.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_fig2_holdout_and_ablation(data: dict) -> None:
    cohorts = {c["name"]: c for c in data["cohorts"] if "gocam_4stage" in c}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.5), gridspec_kw={"width_ratios": [1.45, 0.95]})

    # Panel (a): Strictly Out-of-Sample ORs (50/50 Donor Hold-Out Split-0 + Zero-Shot External Replications)
    rows = []
    # External cohort replications (zero-shot)
    ext_map = {(r["source"], r["target"]): r for r in data.get("external_replications", [])}
    ext_specs = [
        ("ad_gse33000_up", "ad_gse5281_donor_up", "Ext. AD-up (33000->5281): direct_neg_reg"),
        ("ad_gse33000_down", "ad_gse5281_donor_down", "Ext. AD-dn (33000->5281): avg(n_out)<=0"),
        ("lung_gse19188_up", "lung_gse19804_up", "Ext. Lung (19188->19804): partner(chrom.)"),
        ("breast_gse42568_up", "breast_gse10780_up", "Ext. Breast (42568->10780): act(nucleus)"),
    ]
    for src, dst, lbl in ext_specs:
        r = ext_map.get((src, dst))
        if r and "target_or" in r:
            rows.append((lbl, r["target_or"], r["target_ci95"], r["target_adj_or"], r["target_adj_ci95"], r["target_adj_p"], "External"))

    # 50/50 Donor Hold-out Split-0 on Large-N cohorts
    dh_specs = [
        ("hd_gse33000_up", "50/50 HD-up (GSE33000): direct_neg_reg [5/5]"),
        ("ad_gse33000_up", "50/50 AD-up (GSE33000): avg(n_in)>=1 [3/5]"),
        ("lung_gse19188_up", "50/50 Lung (GSE19188): partner(chrom.) [2/5]"),
        ("breast_gse42568_up", "50/50 Breast (GSE42568): act(nucleus) [2/5]"),
        ("ad_gse33000_down", "50/50 AD-dn (GSE33000): avg(n_out)<=0 [0/5]"),
        ("lung_gse19804_up", "50/50 Lung (GSE19804): avg(n_out)<=0 [0/5]"),
    ]
    for k, lbl in dh_specs:
        dh = cohorts[k].get("donor_holdout_50_50")
        if dh and "example_split0" in dh:
            ex = dh["example_split0"]
            rows.append((lbl, ex["test_or"], ex["test_ci95"], ex["test_adj_or"], ex["test_adj_ci95"], ex["test_adj_p"], "50/50 Donor"))

    y = np.arange(len(rows))
    off = 0.16
    for i, (lbl, u_or, u_ci, a_or, a_ci, a_p, grp) in enumerate(rows):
        # Unadjusted held-out OR (open square)
        ax1.errorbar(
            u_or, i - off,
            xerr=[[max(0.01, u_or - u_ci[0])], [max(0.01, u_ci[1] - u_or)]],
            fmt="s", color="#7f7f7f", mfc="white", ms=4.8, lw=1.1, capsize=2.2,
            label="Unadjusted Held-Out OR (95% CI)" if i == 0 else None,
        )
        # Fully adjusted held-out OR (solid circle, red if p<0.05 else blue)
        col = "#d62728" if (a_p < 0.05 and a_or > 1.0) else "#1f77b4"
        ax1.errorbar(
            a_or, i + off,
            xerr=[[max(0.01, a_or - a_ci[0])], [max(0.01, a_ci[1] - a_or)]],
            fmt="o", color=col, ms=5.2, lw=1.4, capsize=2.5,
            label="Adjusted Held-Out OR (p<0.05 red)" if i == 4 else None,
        )
        p_txt = f"p={a_p:.3f}" if a_p >= 0.001 else f"p={a_p:.1e}"
        ax1.text(max(u_ci[1], a_ci[1]) + 0.08, i, f"Adj={a_or:.2f} ({p_txt})", va="center", fontsize=6.7, color=col)

    ax1.axvline(1.0, color="#333333", ls="--", lw=0.9)
    ax1.axhline(3.5, color="#888888", ls=":", lw=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0.4, 5.25)
    ax1.set_xlabel("Strictly Out-of-Sample Odds Ratio (95% CI)")
    ax1.set_title("(a) External Replication & 50/50 Donor Hold-Out", fontweight="bold")
    ax1.grid(axis="x", alpha=0.25, ls=":")
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2, fontsize=7.0)

    # Panel (b): Progressive GO-CAM Schema Ablation across 23 cohorts (grouped by domain + overall)
    all_c = list(cohorts.values())
    domains = [
        ("All 23\nCohorts", all_c),
        ("Cancer\n(n=9)", [c for c in all_c if "cancer" in c["domain"]]),
        ("Neuro\n(n=9)", [c for c in all_c if "neuro" in c["domain"] or c["domain"] == "single_cell_pd"]),
        ("scRNA\nImmune (n=4)", [c for c in all_c if c["domain"] == "single_cell_immune"]),
    ]
    x = np.arange(len(domains))
    w = 0.25
    l1_m = [float(np.mean([c["schema_ablation"]["L1_activity_only"]["oof_wracc"] for c in cs])) for _, cs in domains]
    l2_m = [float(np.mean([c["schema_ablation"]["L2_plus_directed_edges"]["oof_wracc"] for c in cs])) for _, cs in domains]
    l3_m = [float(np.mean([c["schema_ablation"]["L3_full_relational"]["oof_wracc"] for c in cs])) for _, cs in domains]

    b1 = ax2.bar(x - w, l1_m, width=w, color="#9ecae1", edgecolor="#3182bd", label="L1: Activity Annotations Only")
    b2 = ax2.bar(x, l2_m, width=w, color="#4292c6", edgecolor="#08519c", label="L2: + Directed Causal Edges")
    b3 = ax2.bar(x + w, l3_m, width=w, color="#084594", edgecolor="#042654", label="L3: + Cross2 Joins & Cond-Agg")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.0004, f"{val:.4f}", ha="center", va="bottom", fontsize=6.2, rotation=90)

    ax2.set_xticks(x)
    ax2.set_xticklabels([d[0] for d in domains], fontsize=7.4)
    ax2.set_ylim(0, 0.0195)
    ax2.set_ylabel("Mean Pooled OOF WRAcc")
    ax2.set_title("(b) Progressive GO-CAM Schema Ablation", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, ls=":")
    ax2.legend(frameon=False, loc="upper left", fontsize=6.9)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_holdout_replication_and_ablation.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig2_holdout_replication_and_ablation.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_fig3_donor_pseudoreplication(data: dict) -> None:
    kang = data["single_cell_donor_audit"]["per_cell_type_donor_audit"]["CD14+ Monocytes"]
    smaj = data["pd_midbrain_donor_audit"]["per_cell_type_donor_audit"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))

    # Panel (a): Nominal p < 0.05 inflation ratio & top-15% Jaccard
    cts = [
        ("Kang PBMC\nCD14+ Mono\n(8v8 paired)", kang["inflation_factor"], kang["top15pct_jaccard"]),
        ("PD Midbrain\nAstrocytes\n(5v6)", smaj["Astrocytes"]["inflation_factor"], smaj["Astrocytes"]["top15pct_jaccard"]),
        ("PD Midbrain\nOligodend.\n(5v6)", smaj["Oligodendrocytes"]["inflation_factor"], smaj["Oligodendrocytes"]["top15pct_jaccard"]),
        ("PD Midbrain\nInhibitory\n(5v6)", smaj["Inhibitory"]["inflation_factor"], smaj["Inhibitory"]["top15pct_jaccard"]),
        ("PD Midbrain\nExcitatory\n(5v6)", smaj["Excitatory"]["inflation_factor"], smaj["Excitatory"]["top15pct_jaccard"]),
        ("PD Midbrain\nMicroglia\n(5v6)", smaj["Microglia"]["inflation_factor"], smaj["Microglia"]["top15pct_jaccard"]),
    ]
    x = np.arange(len(cts))
    ratios = [c[1] for c in cts]
    jaccs = [c[2] for c in cts]
    cols = ["#4c78a8", "#f2cf5b", "#f58518", "#e45756", "#d62728", "#9e1b1c"]
    bars = ax1.bar(x, ratios, color=cols, width=0.58, edgecolor="#333333", lw=0.6)
    ax1.axhline(1.0, color="#555555", ls="--", lw=0.8)
    for bar, r, j in zip(bars, ratios, jaccs):
        ax1.text(bar.get_x() + bar.get_width() / 2, r + 0.25, f"{r:.1f}x\n(J={j:.2f})", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in cts], fontsize=7.0)
    ax1.set_ylim(0, 11.4)
    ax1.set_ylabel("Naive / Donor-Pseudobulk DE Ratio (p < 0.05)")
    ax1.set_title("(a) Donor Pseudoreplication Inflation", fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, ls=":")

    # Panel (b): Spurious genome-wide FDR < 0.05 DE genes in Smajic 2022 PD Midbrain (single unit: gene count!)
    pd_cts = ["Astrocytes", "Inhibitory", "Microglia", "Excitatory", "Oligodendrocytes"]
    naive_fdr = [smaj[c]["n_up_fdr05_naive"] for c in pd_cts]
    pb_fdr = [smaj[c]["n_up_fdr05_donor_pb"] for c in pd_cts]
    x2 = np.arange(len(pd_cts))
    w = 0.36
    b_nv = ax2.bar(x2 - w / 2, naive_fdr, width=w, color="#d62728", alpha=0.88, label="Naive Cell-Level (Donor Ignored)")
    b_pb = ax2.bar(x2 + w / 2, pb_fdr, width=w, color="#1f77b4", alpha=0.92, label="Donor-Level Pseudobulk (5 PD vs 6 Ctrl)")
    for bar, val in zip(b_nv, naive_fdr):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 150, f"{val:,}", ha="center", va="bottom", fontsize=7.0, color="#9e1b1c", fontweight="bold")
    for bar, val in zip(b_pb, pb_fdr):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 150, f"{val}", ha="center", va="bottom", fontsize=7.2, color="#1f77b4", fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(pd_cts, fontsize=7.4)
    ax2.set_ylim(0, 8200)
    ax2.set_ylabel("Number of Up-Regulated Genes at BH-FDR < 0.05")
    ax2.set_title("(b) PD Midbrain snRNA-seq: Spurious vs. Donor-Controlled FDR", fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, ls=":")
    ax2.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_donor_pseudoreplication_audit.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig3_donor_pseudoreplication_audit.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_fig4_full7table_and_refinement() -> None:
    ref_path = REPO_ROOT / "gocam_sd" / "results" / "full7table_and_causal_refinement.json"
    if not ref_path.exists():
        return
    d = json.loads(ref_path.read_text(encoding="utf-8"))
    by_n = {c["name"]: c for c in d["cohorts"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Coarse 3-Table Slim vs Full 7-Table GO-CAM vs Flat-GO SEGS vs STRING INTERACT
    sel = [
        ("ad_gse5281_donor_down", "AD GSE5281-dn (30v13)"),
        ("lung_gse19804_up", "Lung GSE19804 (60v60p)"),
        ("hd_gse33000_down", "HD GSE33000-dn (157v157)"),
        ("hd_gse33000_up", "HD GSE33000-up (157v157)"),
        ("ad_gse33000_down", "AD GSE33000-dn (310v157)"),
        ("sc_ifnb_nk_cells", "scRNA NK Cells (8v8p)"),
        ("sc_ifnb_cd4_t_cells", "scRNA CD4 T (8v8p)"),
        ("leukemia_aml", "Leukemia AML (24v24)"),
        ("breast_gse42568_up", "Breast GSE42568 (104v17)"),
        ("diabetes_dm2", "Diabetes DM2 (null)"),
    ]
    labels = [lbl for _, lbl in sel] + ["19-Cohort Mean"]
    slim_v = [by_n[k]["coarse_3table_slim"]["mg_cv_wracc"] for k, _ in sel] + [d["summary"]["mean_cv_coarse_3table"]]
    full_v = [by_n[k]["full_7table_gocam"]["mg_cv_wracc"] for k, _ in sel] + [d["summary"]["mean_cv_full_7table"]]
    fg_v = [by_n[k]["flat_go_segs"]["model_grouped_cv_wracc"] for k, _ in sel] + [d["summary"]["mean_cv_flat_go"]]
    full_p = [by_n[k]["full_7table_gocam"]["sample_perm_p_oof"] for k, _ in sel] + [1.0]

    y = np.arange(len(labels))
    h = 0.27
    ax1.barh(y - h, slim_v, height=h, color="#f4a582", alpha=0.92, label="Coarse 3-Table Slim GO-CAM (+0.0046)")
    ax1.barh(y, full_v, height=h, color="#b2182b", alpha=0.92, label="Full 7-Table GO-CAM (+0.0104, 2.3x)")
    ax1.barh(y + h, fg_v, height=h, color="#4c78a8", alpha=0.88, label="Flat-GO SEGS (+0.0181)")
    ax1.axvline(0.0, color="#444444", lw=0.8)
    ax1.axhline(len(labels) - 1.5, color="#888888", ls=":", lw=0.8)

    for yi, (fv, fp) in enumerate(zip(full_v, full_p)):
        if fp <= 0.05:
            ax1.text(max(fv, 0) + 0.0007, yi, "*", va="center", fontsize=9.0, fontweight="bold", color="#b2182b")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.007, 0.036)
    ax1.set_xlabel("Balanced Louvain Community-Grouped 5-Fold CV WRAcc")
    ax1.set_title("(a) Restoring Full 7-Table GO-CAM Expressivity (* p<=0.05)", fontweight="bold")
    ax1.grid(axis="x", alpha=0.25, ls=":")
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=6.9)

    # Panel (b): Within-Pathway Causal Refinement Precision Lift (strictly inside parent Flat-GO pathway T!)
    ext_map = {(r["source"], r["target"]): r for r in d["external_refinement_replications"]}
    ad52 = by_n["ad_gse5281_donor_down"]["causal_refinement_50_50"]["example_split"]
    hd33 = by_n["hd_gse33000_up"]["causal_refinement_50_50"]["example_split"]
    crc = by_n["colorectal_gse20916_up"]["causal_refinement_50_50"]["example_split"]
    l1 = ext_map[("lung_gse19188_up", "lung_gse19804_up")]
    l2 = ext_map[("lung_gse19804_up", "lung_gse19188_up")]

    ref_rows = [
        ("AD GSE5281-dn (5/5)\ncatalytic complex ^ complex>=2", 100 * ad52["other_in_pathway_precision"], 100 * ad52["refined_precision"], "Adj OR=6.67\n(p=8e-12; perm .005)"),
        ("Colorectal GSE20916 (3/4)\ncell cycle reg. ^ provides_input", 100 * crc["other_in_pathway_precision"], 100 * crc["refined_precision"], "Adj OR=3.73\n(p=0.022)"),
        ("HD GSE33000-up (5/5)\npos. reg. biosynth. ^ substrate", 100 * hd33["other_in_pathway_precision"], 100 * hd33["refined_precision"], "Adj OR=2.22\n(p=6e-4; perm .005)"),
        ("Ext. Lung 19804->19188\nnucleus ^ provides_input", 100 * l2["other_in_pathway_precision"], 100 * l2["refined_precision"], "Adj OR=1.65\n(p=0.024; perm .010)"),
        ("Ext. Lung 19188->19804\nmembr. lumen ^ provides_input", 100 * l1["other_in_pathway_precision"], 100 * l1["refined_precision"], "Adj OR=1.81\n(p=0.006; perm .035)"),
    ]
    y2 = np.arange(len(ref_rows))
    h2 = 0.34
    base_p = [r[1] for r in ref_rows]
    ref_p = [r[2] for r in ref_rows]
    ax2.barh(y2 - h2 / 2, base_p, height=h2, color="#aec7e8", edgecolor="#4c78a8", lw=0.6, label="Rest of Flat-GO Pathway (T \\ M)")
    ax2.barh(y2 + h2 / 2, ref_p, height=h2, color="#2ca02c", alpha=0.88, edgecolor="#1b6b1b", lw=0.6, label="GO-CAM Causal Refinement (T ^ M)")

    for yi, (bp, rp, ann) in enumerate(zip(base_p, ref_p, [r[3] for r in ref_rows])):
        ax2.text(rp + 1.5, yi + 0.05, ann, va="center", fontsize=6.4, color="#145214", fontweight="bold")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in ref_rows], fontsize=7.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 102)
    ax2.set_xlabel("Held-Out DE Precision Strictly Inside Parent Pathway T (%)")
    ax2.set_title("(b) Within-Pathway Causal Refinement (Unseen Donors)", fontweight="bold")
    ax2.grid(axis="x", alpha=0.25, ls=":")
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=6.9)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_full7table_and_causal_refinement.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig4_full7table_and_causal_refinement.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main() -> None:
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    plot_fig1_calibration_and_baselines(data)
    plot_fig2_holdout_and_ablation(data)
    plot_fig3_donor_pseudoreplication(data)
    plot_fig4_full7table_and_refinement()
    print(f"Saved 4 calibrated figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
