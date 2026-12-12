"""Experiment 11: Real-World Functional Genomics Benchmark Comparing GSEA, SEGS,
Official Hedwig 0.3.1, DSSD, SSD++, and RelSQ-GNN Across Standard GO/Reactome/C2
and 1,520 Production Human GO-CAM Causal Activity Models.

Datasets (Subramanian et al., PNAS 2005):
  - P53 (NCI-60 cancer cell lines: 17 p53 WT vs. 33 p53 Mutant)
  - Leukemia (48 acute leukemias: 24 AML vs. 24 ALL; both AML-up and ALL-up contrasts)

Saves full results JSON (incrementally checkpointed) to:
  `results/rigorous/exp11_real_gocam_gsea_benchmark.json`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import fisher_exact
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqrt_sd.baselines.gsea_baseline import run_gsea_cv_fold, run_preranked_gsea
from sqrt_sd.baselines.official_baselines import run_official_pysubgroup, run_official_ssdpp
from sqrt_sd.baselines.segs_hedwig import (
    run_official_hedwig_on_gene_sets,
    run_segs_on_gene_sets,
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
from sqrt_sd.models.relsq_gnn import (
    build_sparse_entity_graphs,
    train_relsq_gnn_boosted_list,
    train_relsq_gnn_single_slot,
)

OUT_PATH = ROOT / "results" / "rigorous" / "exp11_real_gocam_gsea_benchmark.json"


def _agg(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "sd": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4),
        "values": [round(float(x), 4) for x in a],
    }


def _save(payload: Dict[str, Any]) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))


def run_part_a_subramanian_reproduction(go_archive, gocam_data, c2_sets, reactome_sets) -> Dict[str, Any]:
    """Part A: Reproduce Subramanian et al. (PNAS 2005) GSEA on full-genome P53 & Leukemia
    across C2 (2005), Reactome, and Human GO-CAMs.
    """
    print("\n" + "=" * 78)
    print("PART A: Direct Reproduction of Subramanian et al. (2005) Full-Genome GSEA")
    print("=" * 78)
    out: Dict[str, Any] = {}

    for ds_name in ("p53_wt", "leukemia_aml", "leukemia_all"):
        expr_df = load_expression_contrast(ds_name)
        syms = expr_df["gene_symbol"].tolist()
        snr = expr_df["snr"].to_numpy(dtype=np.float64)
        print(f"\n--- {ds_name} (full genome N={len(syms)}) ---")

        gsea_c2 = run_preranked_gsea(syms, snr, c2_sets, min_size=15, max_size=500, n_perm=1000, direction="both", seed=42)
        pos_c2 = [r for r in gsea_c2["results"] if r["es"] > 0][:8]
        neg_c2 = [r for r in gsea_c2["results"] if r["es"] < 0][:5]
        print("  Top C2 (pos):", [(r["term"], round(r["nes"], 2), round(r["fdr"], 3)) for r in pos_c2[:5]])
        print("  Top C2 (neg):", [(r["term"], round(r["nes"], 2), round(r["fdr"], 3)) for r in neg_c2[:3]])

        gsea_reac = run_preranked_gsea(syms, snr, reactome_sets, min_size=15, max_size=500, n_perm=600, direction="pos", seed=42)
        print("  Top Reactome:", [(r["term"][:42], round(r["nes"], 2), round(r["fdr"], 3)) for r in gsea_reac["results"][:5]])

        gocam_all_sets = {**gocam_data.gocam_feature_gene_sets, **gocam_data.model_gene_sets}
        gsea_gc = run_preranked_gsea(syms, snr, gocam_all_sets, min_size=8, max_size=500, n_perm=600, direction="pos", seed=42)
        print("  Top GO-CAM GSEA:", [(r["term"][:48], round(r["nes"], 2), round(r["fdr"], 3)) for r in gsea_gc["results"][:5]])

        out[ds_name] = {
            "n_genes": len(syms),
            "c2_top_pos": pos_c2,
            "c2_top_neg": neg_c2,
            "reactome_top_pos": gsea_reac["results"][:8],
            "gocam_top_pos": gsea_gc["results"][:8],
        }
    return out


def run_part_b_cv_comparison(
    go_archive, gocam_data, c2_sets, reactome_sets, payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Part B: Strictly out-of-sample 5-fold CV across identical GO-CAM-covered genes (~1,550)
    comparing Standard GO+Reactome/C2 vs. Structured GO-CAMs vs. Combined GO+GO-CAMs.
    """
    print("\n" + "=" * 78)
    print("PART B: 5-Fold Out-of-Sample CV (Standard GO vs. Structured GO-CAM vs. Combined)")
    print("=" * 78)
    results: Dict[str, Any] = {}
    payload["part_b_5fold_cv_gocam_vs_go"] = results

    datasets = ["p53_wt", "leukemia_aml", "leukemia_all"]
    reps = ["standard_go_reactome", "gocam_structured", "combined_go_gocam"]

    for ds_name in datasets:
        results[ds_name] = {}
        for rep in reps:
            t_blk = time.perf_counter()
            print(f"\n>>> Dataset={ds_name} | Representation={rep}")
            ds, expr_df, flat_sets = build_real_genomics_benchmark(
                ds_name,
                rep,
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
            snr = expr_df["snr"].to_numpy(dtype=np.float64)
            y = expr_df["y"].to_numpy(dtype=np.int64)
            go_dag = ds.schema.ground_truth.get("go_dag_edges", {})

            ser = serialize_relational_dataset(ds, max_hops=3)
            graphs = build_sparse_entity_graphs(ser, np.arange(len(y), dtype=np.int64))
            print(
                f"    N={len(y)}, pos={int(y.sum())} ({y.mean():.1%}), "
                f"flat_sets={len(flat_sets)}, vocab={len(ser.vocab)}, max_tokens={ser.token_ids.shape[1]}"
            )

            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            folds: Dict[str, List[Dict[str, Any]]] = {
                "gsea": [],
                "segs": [],
                "hedwig": [],
                "cross2_dssd": [],
                "cross2_ssdpp": [],
                "relsq_gnn_1rule": [],
            }

            for fold_i, (tr_full, te_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
                t_f = time.perf_counter()
                inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + fold_i)
                tr_rel, va_rel = next(inner_skf.split(np.zeros(len(tr_full)), y[tr_full]))
                tr_idx = tr_full[tr_rel]
                va_idx = tr_full[va_rel]

                # 1. Exact Subramanian 2005 GSEA
                r_gsea = run_gsea_cv_fold(syms, snr, y, flat_sets, tr_full, te_idx, min_size=10, max_size=500, n_perm=300, seed=42 + fold_i)
                folds["gsea"].append(r_gsea)

                # 2. SEGS (2008)
                r_segs = run_segs_on_gene_sets(syms, y, flat_sets, tr_full, te_idx, max_conjuncts=2, min_support=12, top_k_pair_pool=60, fdr_alpha=0.25)
                folds["segs"].append(r_segs)

                # 3. Official Hedwig 0.3.1
                r_hed = run_official_hedwig_on_gene_sets(
                    syms, y, flat_sets, tr_full, te_idx,
                    ontology_parents=go_dag if rep != "gocam_structured" else None,
                    max_terms=65, beam=8, depth=2, support=0.02, fdr=0.25, timeout_sec=20,
                )
                folds["hedwig"].append(r_hed)

                # 4. Cross2 -> Official DSSD
                r_dssd = run_official_pysubgroup(ds, tr_full, te_idx, prop_method="word_cross_n2", num_subgroups=3, depth=2)
                folds["cross2_dssd"].append(r_dssd)

                # 5. Cross2 -> Official SSD++
                r_ssdpp = run_official_ssdpp(ds, tr_full, te_idx, prop_method="word_cross_n2", max_depth=3, beam_width=10)
                folds["cross2_ssdpp"].append(r_ssdpp)

                # 6. RelSQ-GNN (Single Hard Prolog Rule + Soft BB Ref)
                n_layers = 3 if rep != "standard_go_reactome" else 2
                r_gnn = train_relsq_gnn_single_slot(
                    ds, ser, tr_idx, va_idx, te_idx,
                    d_model=48, n_layers=n_layers, pooling_agg="hybrid",
                    epochs=35, batch_size=64, lr=3e-3, dropout=0.10,
                    seed=42 + fold_i,
                    precomputed_graphs=graphs,
                )
                te_m = np.asarray(r_gnn["test_mask"], dtype=bool)
                y_te = y[te_idx]
                a = int((te_m & (y_te == 1)).sum())
                b = int((te_m & (y_te == 0)).sum())
                c = int(((~te_m) & (y_te == 1)).sum())
                d = int(((~te_m) & (y_te == 0)).sum())
                _, gnn_p = fisher_exact([[a, b], [c, d]], alternative="greater")
                folds["relsq_gnn_1rule"].append(
                    {
                        "hard_test_wracc": float(r_gnn["hard_test_wracc"]),
                        "soft_test_wracc": float(r_gnn["soft_test_wracc"]),
                        "soft_test_auroc": float(r_gnn["soft_test_auroc"]),
                        "hard_test_coverage": float(r_gnn["hard_test_coverage"]),
                        "soft_hard_fidelity": float(r_gnn["soft_hard_fidelity"]),
                        "hard_test_fisher_p": float(gnn_p),
                        "rule_type": r_gnn["rule_type"],
                        "prolog": r_gnn["prolog"],
                        "time_sec": float(r_gnn["time_sec"]),
                    }
                )
                print(
                    f"      fold {fold_i} ({time.perf_counter()-t_f:.1f}s): "
                    f"GSEA={r_gsea['top1_test_wracc']:.3f}, SEGS={r_segs['top1_test_wracc']:.3f}, "
                    f"Hed={r_hed['top1_test_wracc']:.3f}, DSSD={r_dssd['top1_test_wracc']:.3f}, "
                    f"SSD++={r_ssdpp.get('set_union_wracc', r_ssdpp['top1_test_wracc']):.3f}, "
                    f"RelSQ-GNN={r_gnn['hard_test_wracc']:.3f} (soft={r_gnn['soft_test_wracc']:.3f})"
                )

            # Also run 1 Boosted MDL discovery audit on Fold 0 for multi-rule inspection
            tr_f0, te_f0 = next(skf.split(np.zeros(len(y)), y))
            inner_skf0 = StratifiedKFold(n_splits=5, shuffle=True, random_state=100)
            tr0_rel, va0_rel = next(inner_skf0.split(np.zeros(len(tr_f0)), y[tr_f0]))
            r_boost0 = train_relsq_gnn_boosted_list(
                ds, ser, tr_f0[tr0_rel], tr_f0[va0_rel], te_f0,
                k_max=3, d_model=48, n_layers=3 if rep != "standard_go_reactome" else 2,
                pooling_agg="hybrid", epochs=25, batch_size=64, lr=3e-3, seed=42,
            )

            summary = {
                "meta": {
                    "n_genes": len(y),
                    "n_pos": int(y.sum()),
                    "pos_rate": round(float(y.mean()), 4),
                    "n_flat_sets": len(flat_sets),
                    "vocab_size": len(ser.vocab),
                    "block_time_sec": round(time.perf_counter() - t_blk, 1),
                },
                "gsea": {
                    "test_wracc": _agg([f["top1_test_wracc"] for f in folds["gsea"]]),
                    "test_cov": _agg([f["top1_test_coverage"] for f in folds["gsea"]]),
                    "median_fisher_p": float(np.median([f["top1_test_fisher_p"] for f in folds["gsea"]])),
                    "fold0_term": folds["gsea"][0]["top1_term"],
                    "all_fold_terms": [f["top1_term"] for f in folds["gsea"]],
                    "time_sec": round(float(np.mean([f["time_sec"] for f in folds["gsea"]])), 2),
                },
                "segs": {
                    "test_wracc": _agg([f["top1_test_wracc"] for f in folds["segs"]]),
                    "test_cov": _agg([f["top1_test_coverage"] for f in folds["segs"]]),
                    "median_fisher_p": float(np.median([f["top1_test_fisher_p"] for f in folds["segs"]])),
                    "fold0_rule": folds["segs"][0]["rule"],
                    "all_fold_rules": [f["rule"] for f in folds["segs"]],
                    "time_sec": round(float(np.mean([f["time_sec"] for f in folds["segs"]])), 2),
                },
                "hedwig": {
                    "test_wracc": _agg([f["top1_test_wracc"] for f in folds["hedwig"]]),
                    "test_cov": _agg([f["top1_test_coverage"] for f in folds["hedwig"]]),
                    "median_fisher_p": float(np.median([f["top1_test_fisher_p"] for f in folds["hedwig"]])),
                    "fold0_rule": folds["hedwig"][0]["rule"],
                    "all_fold_rules": [f["rule"] for f in folds["hedwig"]],
                    "time_sec": round(float(np.mean([f["time_sec"] for f in folds["hedwig"]])), 2),
                },
                "cross2_dssd": {
                    "test_wracc": _agg([f["top1_test_wracc"] for f in folds["cross2_dssd"]]),
                    "fold0_rule": folds["cross2_dssd"][0]["rules"][0] if folds["cross2_dssd"][0].get("rules") else "<EMPTY>",
                    "time_sec": round(float(np.mean([f.get("total_time_sec", 0.0) for f in folds["cross2_dssd"]])), 2),
                },
                "cross2_ssdpp": {
                    "test_wracc": _agg([f.get("set_union_wracc", f["top1_test_wracc"]) for f in folds["cross2_ssdpp"]]),
                    "mean_k": round(float(np.mean([f.get("num_subgroups_found", 0) for f in folds["cross2_ssdpp"]])), 2),
                    "time_sec": round(float(np.mean([f.get("total_time_sec", 0.0) for f in folds["cross2_ssdpp"]])), 2),
                },
                "relsq_gnn_1rule": {
                    "hard_test_wracc": _agg([f["hard_test_wracc"] for f in folds["relsq_gnn_1rule"]]),
                    "soft_test_wracc": _agg([f["soft_test_wracc"] for f in folds["relsq_gnn_1rule"]]),
                    "soft_test_auroc": _agg([f["soft_test_auroc"] for f in folds["relsq_gnn_1rule"]]),
                    "test_cov": _agg([f["hard_test_coverage"] for f in folds["relsq_gnn_1rule"]]),
                    "fidelity": _agg([f["soft_hard_fidelity"] for f in folds["relsq_gnn_1rule"]]),
                    "median_fisher_p": float(np.median([f["hard_test_fisher_p"] for f in folds["relsq_gnn_1rule"]])),
                    "fold0_rule": folds["relsq_gnn_1rule"][0]["prolog"],
                    "all_fold_rules": [f["prolog"] for f in folds["relsq_gnn_1rule"]],
                    "time_sec": round(float(np.mean([f["time_sec"] for f in folds["relsq_gnn_1rule"]])), 2),
                },
                "relsq_gnn_boost_fold0": {
                    "k_found": int(r_boost0["k_found"]),
                    "union_test_wracc": round(float(r_boost0["list_union_test_wracc"]), 4),
                    "prolog_list": r_boost0["prolog_list"],
                },
            }
            results[ds_name][rep] = summary
            _save(payload)
            print(
                f"    === BLOCK SUMMARY {ds_name} [{rep}] ({summary['meta']['block_time_sec']}s) ===\n"
                f"      GSEA={summary['gsea']['test_wracc']['mean']:.4f}±{summary['gsea']['test_wracc']['sd']:.4f} | "
                f"SEGS={summary['segs']['test_wracc']['mean']:.4f}±{summary['segs']['test_wracc']['sd']:.4f} | "
                f"Hedwig={summary['hedwig']['test_wracc']['mean']:.4f}±{summary['hedwig']['test_wracc']['sd']:.4f}\n"
                f"      Cross2->DSSD={summary['cross2_dssd']['test_wracc']['mean']:.4f} | "
                f"SSD++={summary['cross2_ssdpp']['test_wracc']['mean']:.4f} | "
                f"RelSQ-GNN Hard={summary['relsq_gnn_1rule']['hard_test_wracc']['mean']:.4f}±{summary['relsq_gnn_1rule']['hard_test_wracc']['sd']:.4f} "
                f"(Soft={summary['relsq_gnn_1rule']['soft_test_wracc']['mean']:.4f}, BoostF0={summary['relsq_gnn_boost_fold0']['union_test_wracc']:.4f} k={summary['relsq_gnn_boost_fold0']['k_found']})\n"
                f"      Fold0 RelSQ-GNN: {summary['relsq_gnn_1rule']['fold0_rule']}"
            )
    return results


def run_part_c_full_genome_coverage_study(go_archive, gocam_data, c2_sets, reactome_sets) -> Dict[str, Any]:
    """Part C: Full-genome (~9,000 genes) honest assessment of GO-CAM coverage (~15.4%)
    vs. Standard GO+Reactome breadth on P53 WT-up, Leukemia AML-up, and Leukemia ALL-up.
    """
    print("\n" + "=" * 78)
    print("PART C: Full-Genome Coverage vs. Mechanistic Specificity (~9,000 genes)")
    print("=" * 78)
    out: Dict[str, Any] = {}
    for ds_name in ("p53_wt", "leukemia_aml", "leukemia_all"):
        out[ds_name] = {}
        for rep in ("standard_go_reactome", "combined_go_gocam"):
            ds, expr_df, flat_sets = build_real_genomics_benchmark(
                ds_name,
                rep,
                go_archive=go_archive,
                gocam_data=gocam_data,
                c2_sets=c2_sets,
                reactome_sets=reactome_sets,
                cohort_mode="full_genome",
            )
            syms = expr_df["gene_symbol"].tolist()
            snr = expr_df["snr"].to_numpy(dtype=np.float64)
            y = expr_df["y"].to_numpy(dtype=np.int64)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            gsea_ws, segs_ws = [], []
            f0_gsea, f0_segs = "", ""
            for fi, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
                rg = run_gsea_cv_fold(syms, snr, y, flat_sets, tr_idx, te_idx, min_size=15, max_size=500, n_perm=300, seed=42 + fi)
                rs = run_segs_on_gene_sets(syms, y, flat_sets, tr_idx, te_idx, max_conjuncts=2, min_support=20, top_k_pair_pool=60, fdr_alpha=0.25)
                gsea_ws.append(rg["top1_test_wracc"])
                segs_ws.append(rs["top1_test_wracc"])
                if fi == 0:
                    f0_gsea = rg["top1_term"]
                    f0_segs = rs["rule"]
            out[ds_name][rep] = {
                "n_genes": len(y),
                "n_pos": int(y.sum()),
                "gocam_coverage_frac": round(float(expr_df["gene_symbol"].isin(gocam_data.gene_activities).mean()), 4),
                "gsea_test_wracc": _agg(gsea_ws),
                "segs_test_wracc": _agg(segs_ws),
                "fold0_gsea": f0_gsea,
                "fold0_segs": f0_segs,
            }
            print(
                f"  Full-Genome {ds_name} [{rep}] (N={len(y)}, GO-CAM cov={out[ds_name][rep]['gocam_coverage_frac']:.1%}): "
                f"GSEA={out[ds_name][rep]['gsea_test_wracc']['mean']:.4f} ({f0_gsea[:42]}) | "
                f"SEGS={out[ds_name][rep]['segs_test_wracc']['mean']:.4f} ({f0_segs[:65]})"
            )
    return out


def main() -> None:
    t_start = time.perf_counter()
    print("Loading official Gene Ontology (go-basic.obo + goa_human.gaf.gz)...")
    go_archive = load_go_archive(RAW_GENOMICS_DIR)
    print(f"  Loaded {len(go_archive.term_names):,} GO terms and {len(go_archive.gene_to_direct_go):,} human genes.")

    print("Loading curated pathways (Subramanian 2005 C2 + Reactome)...")
    c2_sets = load_gmt(RAW_GENOMICS_DIR / "broad_gsea" / "c2.symbols.gmt")
    reactome_sets = load_gmt(RAW_GENOMICS_DIR / "reactome" / "ReactomePathways.gmt")
    print(f"  Loaded {len(c2_sets)} C2 sets and {len(reactome_sets)} Reactome sets.")

    print("Parsing all 1,520 production human GO-CAM JSON models...")
    gocam_data = parse_human_gocams(go_archive, RAW_GENOMICS_DIR)
    print(
        f"  Parsed {gocam_data.n_models} human GO-CAMs: {gocam_data.n_activities:,} activities, "
        f"{gocam_data.n_causal_edges:,} directed causal edges, {len(gocam_data.gene_activities):,} unique genes."
    )

    payload: Dict[str, Any] = {
        "metadata": {
            "go_terms_parsed": len(go_archive.term_names),
            "goa_human_genes": len(go_archive.gene_to_direct_go),
            "c2_sets": len(c2_sets),
            "reactome_sets": len(reactome_sets),
            "gocam_human_models": gocam_data.n_models,
            "gocam_activities": gocam_data.n_activities,
            "gocam_causal_edges": gocam_data.n_causal_edges,
            "gocam_unique_genes": len(gocam_data.gene_activities),
        }
    }

    payload["part_a_subramanian_gsea_reproduction"] = run_part_a_subramanian_reproduction(
        go_archive, gocam_data, c2_sets, reactome_sets
    )
    _save(payload)

    run_part_b_cv_comparison(go_archive, gocam_data, c2_sets, reactome_sets, payload)

    payload["part_c_full_genome_coverage"] = run_part_c_full_genome_coverage_study(
        go_archive, gocam_data, c2_sets, reactome_sets
    )
    payload["metadata"]["total_time_sec"] = round(time.perf_counter() - t_start, 2)
    _save(payload)
    print(f"\nSaved complete Experiment 11 results to {OUT_PATH} in {payload['metadata']['total_time_sec']}s")


if __name__ == "__main__":
    main()
