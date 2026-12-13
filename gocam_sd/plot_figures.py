"""Generate 3 publication-grade figures directly from gocam_multicohort_benchmark.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = REPO_ROOT / "gocam_sd" / "results" / "gocam_multicohort_benchmark.json"
FIG_DIR = REPO_ROOT / "gocam_sd" / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)


def load_data():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_fig1_funnel_and_cv(data: dict) -> None:
    cohorts = {c["name"]: c for c in data["cohorts"] if "gocam_4stage" in c}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left: 4-Stage Rule-Count Compression Funnel across representative cohorts
    rep = [
        ("breast_cancer_gse42568_up", "Breast Cancer (up)", "#1b6ca8"),
        ("leukemia_all", "Leukemia ALL-up", "#2b9348"),
        ("alzheimers_gse5281_up", "Alzheimer's AD-up", "#7b2cbf"),
        ("sc_ifnb_cd14_monocytes_donor_paired", "scRNA Monocytes (IFN-b)", "#e85d04"),
        ("sc_pd_microglia_up_donor_pb", "snRNA PD Microglia (PB)", "#d62828"),
        ("diabetes_dm2", "Diabetes DM2 (null)", "#6c757d"),
        ("csd_ifnb_myeloid_only", "CSD Myeloid-Only (null)", "#adb5bd"),
    ]
    stages = ["Raw\nCandidates", "Stage 0\nDedup", "Stage 1\nAnti-Spec", "Stage 2\nDSSD", "Stage 4\nValidated"]
    x = np.arange(len(stages))
    for key, lbl, col in rep:
        sc = cohorts[key]["gocam_4stage"]["stage_counts"]
        vals = [
            sc["raw_candidates"],
            sc["after_stage0_dedup"],
            sc["after_stage1_anti_spec"],
            sc["after_stage2_dssd_diverse"],
            sc["after_stage4_validated"],
        ]
        # Plot count + 0.5 on log scale so 0 rules renders cleanly at the bottom tick
        y_plot = [v if v > 0 else 0.5 for v in vals]
        ls = "--" if vals[-1] == 0 else "-"
        ax1.plot(x, y_plot, marker="o", linewidth=1.8, markersize=5.2, label=f"{lbl} (→{vals[-1]})", color=col, linestyle=ls)

    ax1.set_yscale("log")
    ax1.set_yticks([0.5, 1, 5, 10, 100, 1000])
    ax1.set_yticklabels(["0", "1", "5", "10", "100", "1,000"])
    ax1.set_ylim(0.35, 2200)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.3)
    ax1.set_ylabel("Number of Candidate / Surviving Rules (log scale)")
    ax1.set_title("(a) 4-Stage Rule-Count Compression Funnel", fontweight="bold", pad=8)
    ax1.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.92)

    # Right: Model-Grouped 5-Fold CV WRAcc (GO-CAM vs Flat-GO) on key bulk & sc cohorts
    comp = [
        ("sc_ifnb_cd14_monocytes_donor_paired", "sc Monocytes (IFN-b)"),
        ("sc_ifnb_nk_cells_donor_paired", "sc NK Cells (IFN-b)"),
        ("csd_ifnb_pan_immune_shared", "CSD Pan-Immune Core"),
        ("leukemia_aml", "Leukemia AML-up"),
        ("breast_cancer_gse42568_up", "Breast Cancer-up"),
        ("sc_pd_oligodendrocytes_up_donor_pb", "sn PD Oligodendrocytes"),
        ("sc_pd_microglia_up_donor_pb", "sn PD Microglia (PB)"),
        ("lung_boston", "Lung Boston (Dead)"),
        ("p53_wt", "P53 WT"),
        ("leukemia_all", "Leukemia ALL-up"),
        ("diabetes_dm2", "Diabetes DM2"),
    ]
    labels = [c[1] for c in comp]
    gc_w = [cohorts[c[0]]["gocam_4stage"]["model_grouped_cv"]["mean_wracc"] for c in comp]
    fg_w = [cohorts[c[0]]["flat_go_segs"]["model_grouped_cv_wracc"] for c in comp]
    gc_p = [cohorts[c[0]]["gocam_4stage"]["model_grouped_cv"]["oof_fisher_p"] for c in comp]

    y = np.arange(len(comp))
    h = 0.36
    ax2.barh(y - h / 2, fg_w, height=h, color="#90a4ae", edgecolor="#455a64", linewidth=0.6, label="Flat-GO SEGS (MG-CV)")
    ax2.barh(y + h / 2, gc_w, height=h, color="#1b6ca8", edgecolor="#0d3b66", linewidth=0.6, label="GO-CAM 4-Stage (MG-CV)")
    ax2.axvline(0.0, color="#333333", linewidth=0.8)
    for i, (val, pval) in enumerate(zip(gc_w, gc_p)):
        if pval < 0.05:
            star = "***" if pval < 1e-4 else ("**" if pval < 0.01 else "*")
            xpos = max(val, 0.0) + 0.0006
            ax2.text(xpos, y[i] + h / 2, star, va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0d3b66")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Model-Grouped 5-Fold Out-of-Sample Test WRAcc")
    ax2.set_title("(b) Model-Grouped CV: GO-CAM vs. Flat-GO (* OOF p<0.05)", fontweight="bold", pad=8)
    ax2.set_xlim(-0.007, 0.032)
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_rule_compression_funnel.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_rule_compression_funnel.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_donor_pseudoreplication(data: dict) -> None:
    cohorts = {c["name"]: c for c in data["cohorts"] if "gocam_4stage" in c}
    kang = data["single_cell_donor_audit"]["per_cell_type_donor_audit"]
    smaj = data["pd_midbrain_donor_audit"]["per_cell_type_donor_audit"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left: Pseudoreplication inflation factor + top-12% Jaccard
    items = [
        ("Kang PBMC\nCD14+ Mono\n(paired, n=8)", kang["CD14+ Monocytes"]["pseudoreplication_inflation_factor"], kang["CD14+ Monocytes"]["top12pct_jaccard_naive_vs_paired"], "#2a9d8f"),
        ("PD Midbrain\nAstrocytes\n(5 vs 6)", smaj["Astrocytes"]["pseudoreplication_inflation_factor"], smaj["Astrocytes"]["top12pct_jaccard_naive_vs_donor_pb"], "#e9c46a"),
        ("PD Midbrain\nOligodend.\n(5 vs 6)", smaj["Oligodendrocytes"]["pseudoreplication_inflation_factor"], smaj["Oligodendrocytes"]["top12pct_jaccard_naive_vs_donor_pb"], "#f4a261"),
        ("PD Midbrain\nInhibitory\n(5 vs 6)", smaj["Inhibitory"]["pseudoreplication_inflation_factor"], smaj["Inhibitory"]["top12pct_jaccard_naive_vs_donor_pb"], "#e76f51"),
        ("PD Midbrain\nExcitatory\n(5 vs 6)", smaj["Excitatory"]["pseudoreplication_inflation_factor"], smaj["Excitatory"]["top12pct_jaccard_naive_vs_donor_pb"], "#d62828"),
        ("PD Midbrain\nMicroglia\n(5 vs 6)", smaj["Microglia"]["pseudoreplication_inflation_factor"], smaj["Microglia"]["top12pct_jaccard_naive_vs_donor_pb"], "#9b2226"),
    ]
    x = np.arange(len(items))
    infl = [it[1] for it in items]
    jacc = [it[2] for it in items]
    cols = [it[3] for it in items]

    bars = ax1.bar(x, infl, color=cols, edgecolor="#222222", linewidth=0.7, width=0.62)
    ax1.axhline(1.0, color="#444444", linestyle=":", linewidth=1.0)
    for b, v, j in zip(bars, infl, jacc):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}×\n(J={j:.2f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([it[0] for it in items], fontsize=7.6)
    ax1.set_ylabel("Naive / Donor-Pseudobulk DE Gene Ratio (p < 0.05)")
    ax1.set_ylim(0, 10.9)
    ax1.set_title("(a) Donor Pseudoreplication Inflation & Top-12% Jaccard", fontweight="bold", pad=8)

    # Right: PD Microglia Donor Pseudobulk vs Naive Cell-Level GO-CAM Performance
    pb = cohorts["sc_pd_microglia_up_donor_pb"]["gocam_4stage"]
    nv = cohorts["sc_pd_microglia_up_naive_unadjusted"]["gocam_4stage"]
    metrics = ["Model-Grouped\nCV WRAcc (×100)", "Pooled OOF\nOdds Ratio − 1", "Stage-4 Validated\nRules Count"]
    pb_vals = [pb["model_grouped_cv"]["mean_wracc"] * 100.0, pb["model_grouped_cv"]["oof_or"] - 1.0, pb["stage_counts"]["after_stage4_validated"]]
    nv_vals = [nv["model_grouped_cv"]["mean_wracc"] * 100.0, nv["model_grouped_cv"]["oof_or"] - 1.0, nv["stage_counts"]["after_stage4_validated"]]

    xm = np.arange(len(metrics))
    w = 0.34
    b1 = ax2.bar(xm - w / 2 - 0.02, pb_vals, width=w, color="#1b6ca8", edgecolor="#0d3b66", label="Donor Pseudobulk (5 PD vs 6 Ctrl)")
    b2 = ax2.bar(xm + w / 2 + 0.02, nv_vals, width=w, color="#c1121f", edgecolor="#780000", alpha=0.82, label="Naive Cell-Level (Donor Ignored)")
    ax2.axhline(0.0, color="#333333", linewidth=0.9)

    ann_pb = [f"+{pb['model_grouped_cv']['mean_wracc']:.4f}", f"OR={pb['model_grouped_cv']['oof_or']:.2f}\n(p=0.015)", "2 rules"]
    ann_nv = [f"{nv['model_grouped_cv']['mean_wracc']:.4f}", f"OR={nv['model_grouped_cv']['oof_or']:.2f}\n(p=0.60)", "0 rules\n(pruned)"]
    for bar, txt in zip(b1, ann_pb):
        y_t = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2 - 0.02, y_t + 0.08, txt, ha="center", va="bottom", fontsize=7.2, color="#0d3b66", fontweight="bold")
    for bar, txt in zip(b2, ann_nv):
        y_t = bar.get_height()
        va = "bottom" if y_t >= 0 else "top"
        off = 0.08 if y_t >= 0 else -0.08
        ax2.text(bar.get_x() + bar.get_width() / 2 + 0.04, y_t + off, txt, ha="center", va=va, fontsize=7.2, color="#780000", fontweight="bold")

    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=8.0)
    ax2.set_ylim(-1.0, 2.65)
    ax2.set_ylabel("Metric Value (see bar labels)")
    ax2.set_title("(b) PD Microglia: Donor Pseudobulk vs. Naive DE", fontweight="bold", pad=8)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_donor_pseudoreplication_and_pd.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_donor_pseudoreplication_and_pd.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_orthogonal_forest(data: dict) -> None:
    cohorts = {c["name"]: c for c in data["cohorts"] if "gocam_4stage" in c}

    # Select representative orthogonal mechanistic rules (lowest Jaccard vs flat GO & clear biology)
    picks = [
        ("csd_ifnb_pan_immune_shared", "edge_pair:partner_bp=protein_metabolism__AND__partner_cc=cytoplasm", "CSD Pan-Immune: partner(prot. metab. & cytoplasm)", "Single-Cell / CSD"),
        ("sc_ifnb_nk_cells_donor_paired", "edge:partner_mf=peptidase", "sc NK Cells (IFN-b): partner(peptidase) [PRF1]", "Single-Cell / CSD"),
        ("sc_ifnb_cd4_t_cells_donor_paired", "edge_pair:partner_bp=protein_metabolism__AND__partner_cc=cytoplasm", "sc CD4 T (IFN-b): partner(prot. metab. & cyto.)", "Single-Cell / CSD"),
        ("sc_ifnb_cd14_monocytes_donor_paired", "count:act.cc_slim=plasma_membrane>=2", "sc Monocytes (IFN-b): COUNT(plasma_memb.) >= 2", "Single-Cell / CSD"),
        ("lung_boston", "edge:partner_bp=protein_metabolism", "Lung Boston (Dead): partner(protein_metabolism)", "Cancer Bulk"),
        ("leukemia_aml", "edge:partner_mf=hydrolase", "Leukemia AML-up: partner(hydrolase)", "Cancer Bulk"),
        ("leukemia_all", "edge:partner_cc=chromosome", "Leukemia ALL-up: partner(chromosome)", "Cancer Bulk"),
        ("p53_wt", "avg:n_in_edges|act.cc_slim=plasma_membrane_le_0", "P53 WT: AVG(n_in | plasma_membrane) =< 0", "Cancer Bulk"),
        ("breast_cancer_gse42568_up", "act:mf_slim=molecular_adaptor", "Breast Cancer-up: act(molecular_adaptor)", "Cancer Bulk"),
        ("parkinsons_gse7621_up", "act:cc_slim=chromosome", "PD Bulk SN-up: act(chromosome)", "Neurodegeneration"),
        ("alzheimers_gse5281_down", "edge:partner_mf=molecular_adaptor", "Alzheimer's AD-down: partner(molecular_adaptor)", "Neurodegeneration"),
        ("sc_pd_microglia_up_donor_pb", "fk_cross2:act.cc_slim=cytoplasm__FK__edge.direction=outgoing_to_target", "sn PD Microglia: cytoplasm -> outgoing_to_target", "Neurodegeneration"),
        ("alzheimers_gse5281_up", "edge:relation=direct_neg_reg", "Alzheimer's AD-up: edge(direct_neg_reg)", "Neurodegeneration"),
    ]

    rows = []
    for cname, rname, label, grp in picks:
        found = None
        for r in cohorts[cname]["gocam_4stage"]["validated_mechanistic_rules"]:
            if r["name"] == rname:
                found = r
                break
        if found is None:
            raise ValueError(f"Rule not found: {cname} / {rname}")
        rows.append((label, grp, found["adj_both_or"], found["adj_both_ci95"][0], found["adj_both_ci95"][1], found["adj_both_p"], found["jaccard_vs_top_flat_go"]))

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    palette = {
        "Single-Cell / CSD": "#e85d04",
        "Cancer Bulk": "#1b6ca8",
        "Neurodegeneration": "#7b2cbf",
    }
    y = np.arange(len(rows))
    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)

    seen_grp = set()
    for i, (lbl, grp, or_v, lo, hi, p_v, jacc) in enumerate(rows):
        col = palette[grp]
        lab = grp if grp not in seen_grp else None
        seen_grp.add(grp)
        ax.errorbar(
            or_v,
            y[i],
            xerr=[[or_v - lo], [hi - or_v]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.8,
            capsize=3.5,
            markersize=6.2,
            label=lab,
        )
        p_txt = f"p={p_v:.1e}" if p_v < 1e-3 else f"p={p_v:.3f}"
        ax.text(hi + 0.14, y[i], f"OR={or_v:.2f} ({p_txt}) | J={jacc:.2f}", va="center", ha="left", fontsize=7.8, color="#222222")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel("Confounder-Adjusted Odds Ratio (95% CI, adjusted for Annotation Density + Top Flat GO Term)")
    ax.set_xlim(0.75, 11.2)
    ax.set_title("Validated Orthogonal GO-CAM Causal Rules Across Cancer, Neurodegeneration & Single-Cell Immunity", fontweight="bold", pad=9)
    ax.legend(loc="lower right", fontsize=8.3, frameon=True, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_orthogonal_mechanisms_forest.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_orthogonal_mechanisms_forest.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    d = load_data()
    plot_fig1_funnel_and_cv(d)
    plot_fig2_donor_pseudoreplication(d)
    plot_fig3_orthogonal_forest(d)
    print("Generated all 3 figures in", FIG_DIR)
