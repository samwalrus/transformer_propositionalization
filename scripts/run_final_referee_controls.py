"""Final Referee Controls Suite:
  A. 30-seed Readout & Attribution Ablation (including gradnorm at pure global_max_pool!)
  B. Order-Matched Parity Suite: Uncapped Cross3/Cross4, Official Java TreeLiker (HiFi & RelF),
     Official Popper 5.0 (max_body=8, max_vars=5, 60s), and O(M) Row-Entity RelSQ-GNN
  C. Updated Exp 2 (10 seeds): 2x2 XOR-Balanced COUNT-Unsolvable & RELAGGS-Unsolvable
     Conditional AVG with explicit Untrained & Univariate Extractor-Only controls
  D. Exp 3a Extractor-Only Controls (10 seeds: Untrained & Univariate across 0..25% noise + prob)
  E. F1 DNF Numeric-Literal Parity (5-fold CV + Temporal split: RelSQ-GNN numeric literal vs
     Univariate vs Cond-Agg -> DSSD with matched numeric thresholds)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.stats import fisher_exact, wilcoxon, ttest_rel
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqrt_sd.baselines.methods import run_relaggs_baseline
from sqrt_sd.baselines.official_baselines import (
    run_official_popper,
    run_official_pysubgroup,
    run_official_ssdpp,
    run_official_treeliker,
)
from sqrt_sd.data.relbench_f1 import get_rel_f1_dnf_temporal_indices, load_rel_f1_dnf
from sqrt_sd.data.synthetic.aggregates import (
    generate_aggregate_count_benchmark,
    generate_count_unsolvable_avg_benchmark,
)
from sqrt_sd.data.synthetic.coreference import (
    generate_4way_coreference_benchmark,
    generate_coref_3way_benchmark,
    generate_coreference_benchmark,
)
from sqrt_sd.data.witemizer import serialize_relational_dataset
from sqrt_sd.models.relsq_gnn import build_sparse_entity_graphs, train_relsq_gnn_single_slot
from sqrt_sd.models.row_entity_gnn import serialize_row_entity_dataset, train_row_entity_relsq_gnn

OUT_PATH = ROOT / "results" / "rigorous" / "exp14_final_referee_controls.json"


def _agg(vals: List[float]) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "sd": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4),
        "n": int(len(a)),
        "values": [round(float(x), 4) for x in a],
    }


def _split60_20_20(y: np.ndarray, seed: int):
    sss1 = StratifiedShuffleSplit(1, test_size=0.2, random_state=seed)
    trva, te = next(sss1.split(np.zeros(len(y)), y))
    sss2 = StratifiedShuffleSplit(1, test_size=0.25, random_state=seed)
    tri, vai = next(sss2.split(np.zeros(len(trva)), y[trva]))
    return trva[tri], trva[vai], te


def _save(payload: Dict[str, Any]) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))


def main() -> None:
    torch.set_num_threads(4)
    t_all = time.perf_counter()
    payload: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # PART A: 30-Seed Readout & Attribution Ablation (3-table parity C=2)
    # ------------------------------------------------------------------
    print("=== PART A: 30-Seed Readout & Attribution Ablation (3-table parity) ===", flush=True)
    configs = [
        ("add_maxonly_occ", "add", "max", "occlusion"),
        ("add_maxonly_gradnorm", "add", "max", "gradnorm"),
        ("mean_maxonly_occ", "mean", "max", "occlusion"),
        ("add_maxattn_occ", "add", "max_attn", "occlusion"),
        ("add_maxattn_gradnorm", "add", "max_attn", "gradnorm"),
    ]
    part_a_raw: Dict[str, Dict[str, List[float]]] = {
        k: {"hard": [], "soft": [], "fid": [], "solved": []} for k, *_ in configs
    }
    for sd in range(42, 72):  # 30 seeds!
        ds = generate_coref_3way_benchmark(n_entities=1200, n_distractor_attrs=2, seed=sd)
        ser = serialize_relational_dataset(ds, max_hops=3)
        y = ser.y.astype(np.int64)
        graphs = build_sparse_entity_graphs(ser, range(len(y)), use_row_hub=False)
        tr, va, te = _split60_20_20(y, sd)
        for cname, aggr, ro, amode in configs:
            r = train_relsq_gnn_single_slot(
                ds, ser, tr, va, te,
                d_model=64, n_layers=3, pooling_agg="existential",
                aggr=aggr, readout=ro, attribution_mode=amode,
                epochs=40, batch_size=64, lr=3e-3, seed=sd, precomputed_graphs=graphs,
            )
            part_a_raw[cname]["hard"].append(r["hard_test_wracc"])
            part_a_raw[cname]["soft"].append(r["soft_test_wracc"])
            part_a_raw[cname]["fid"].append(r["soft_hard_fidelity"])
            part_a_raw[cname]["solved"].append(1.0 if r["hard_test_wracc"] >= 0.17 else 0.0)
        if (sd - 41) % 5 == 0:
            s_str = " | ".join(f"{k}={int(sum(v['solved']))}/{sd-41}" for k, v in part_a_raw.items())
            print(f"  [Part A seed {sd-41:2d}/30] {s_str}", flush=True)

    part_a_sum: Dict[str, Any] = {}
    for cname, d in part_a_raw.items():
        part_a_sum[cname] = {
            "hard_wracc": _agg(d["hard"]),
            "soft_wracc": _agg(d["soft"]),
            "fidelity": _agg(d["fid"]),
            "solved_out_of_30": int(sum(d["solved"])),
        }
    # Pairwise exact statistical tests across 30 seeds
    def _pair_p(k1: str, k2: str) -> Dict[str, float]:
        v1 = np.asarray(part_a_raw[k1]["hard"])
        v2 = np.asarray(part_a_raw[k2]["hard"])
        diff = v1 - v2
        p_t = float(ttest_rel(v1, v2).pvalue) if np.std(diff) > 1e-12 else 1.0
        p_w = float(wilcoxon(v1, v2).pvalue) if np.any(np.abs(diff) > 1e-12) else 1.0
        s1, s2 = int(sum(part_a_raw[k1]["solved"])), int(sum(part_a_raw[k2]["solved"]))
        _, p_f = fisher_exact([[s1, 30 - s1], [s2, 30 - s2]])
        return {"p_ttest": round(p_t, 4), "p_wilcoxon": round(p_w, 4), "p_fisher_solved": round(float(p_f), 4)}

    part_a_sum["pairwise_tests"] = {
        "maxonly_occ_vs_maxonly_gradnorm": _pair_p("add_maxonly_occ", "add_maxonly_gradnorm"),
        "maxonly_occ_vs_maxattn_occ": _pair_p("add_maxonly_occ", "add_maxattn_occ"),
        "maxonly_occ_vs_mean_maxonly_occ": _pair_p("add_maxonly_occ", "mean_maxonly_occ"),
        "maxattn_occ_vs_maxattn_gradnorm": _pair_p("add_maxattn_occ", "add_maxattn_gradnorm"),
    }
    payload["part_a_30seed_ablation"] = part_a_sum
    _save(payload)
    print("  [Part A DONE] tests:", part_a_sum["pairwise_tests"], flush=True)

    # ------------------------------------------------------------------
    # PART B: Order-Matched Parity Baselines (Uncapped Cross3/4, TreeLiker HiFi/RelF, Popper-8)
    # ------------------------------------------------------------------
    print("\n=== PART B: Order-Matched Parity Baselines (10 seeds) ===", flush=True)
    part_b: Dict[str, Any] = {}

    # B1: 4-table parity C=0 and C=2 (10 seeds for Cross4 & TreeLiker; 5 seeds for Popper-8 60s)
    for C in (0, 2):
        b_res: Dict[str, List[float]] = {
            "cross4_dssd": [], "cross4_feats": [], "cross4_time": [],
            "treeliker_hifi": [], "treeliker_hifi_time": [],
            "treeliker_relf": [], "treeliker_relf_time": [],
            "popper_b8_v5_60s": [],
            "row_entity_gnn_soft": [], "row_entity_gnn_hard": [], "row_entity_gnn_time": [],
        }
        for sd in range(42, 52):
            ds = generate_4way_coreference_benchmark(n_entities=1200, n_distractor_attrs=C, seed=sd)
            y = ds.tables["target"]["y"].to_numpy(dtype=np.int64)
            tr, va, te = _split60_20_20(y, sd)
            tr_full = np.concatenate([tr, va])

            r4 = run_official_pysubgroup(
                ds, tr_full, te, prop_method="word_cross_n4", max_hops=4,
                max_features=None if C == 0 else 500_000, wracc_prefilter_top=256,
            )
            b_res["cross4_dssd"].append(r4["top1_test_wracc"])
            b_res["cross4_feats"].append(float(r4["prop_feature_dim"]))
            b_res["cross4_time"].append(r4["total_time_sec"])

            if sd < 47:
                rh = run_official_treeliker(ds, tr_full, te, algorithm="hifi", max_hops=4, max_degree=5, timeout_sec=30)
                b_res["treeliker_hifi"].append(rh["top1_test_wracc"])
                b_res["treeliker_hifi_time"].append(rh["total_time_sec"])

                rr = run_official_treeliker(ds, tr_full, te, algorithm="relf", max_hops=4, max_degree=5, timeout_sec=30)
                b_res["treeliker_relf"].append(rr["top1_test_wracc"])
                b_res["treeliker_relf_time"].append(rr["total_time_sec"])

                rp = run_official_popper(
                    ds, tr_full, te, noisy=True, timeout_sec=60,
                    max_train_examples=300, max_body=8, max_vars=5, max_clauses=1, seed=sd,
                )
                b_res["popper_b8_v5_60s"].append(rp["test_wracc"])

                rser = serialize_row_entity_dataset(ds, max_hops=4)
                rg = train_row_entity_relsq_gnn(ds, rser, tr, va, te, d_model=64, n_layers=4, epochs=40, seed=sd)
                b_res["row_entity_gnn_soft"].append(rg["soft_test_wracc"])
                b_res["row_entity_gnn_hard"].append(rg["hard_test_wracc"])
                b_res["row_entity_gnn_time"].append(rg["time_sec"])

        part_b[f"4way_C{C}"] = {k: _agg(v) for k, v in b_res.items()}
        print(
            f"  [Part B 4-way C={C}] Cross4={part_b[f'4way_C{C}']['cross4_dssd']['mean']:.4f} "
            f"(feat={part_b[f'4way_C{C}']['cross4_feats']['mean']:.0f}, {part_b[f'4way_C{C}']['cross4_time']['mean']:.2f}s) | "
            f"HiFi={part_b[f'4way_C{C}']['treeliker_hifi']['mean']:.4f} | "
            f"RelF={part_b[f'4way_C{C}']['treeliker_relf']['mean']:.4f} | "
            f"Popper8={part_b[f'4way_C{C}']['popper_b8_v5_60s']['mean']:.4f} | "
            f"RowGNN_soft={part_b[f'4way_C{C}']['row_entity_gnn_soft']['mean']:.4f}",
            flush=True,
        )

    # B2: Uncapped WRAcc-filtered Cross3 on 3-table C=2, 8, 16 (5 seeds)
    b_3way: Dict[str, Any] = {}
    for C in (2, 8, 16):
        ws, fs, ts = [], [], []
        for sd in range(42, 47):
            ds = generate_coref_3way_benchmark(n_entities=800, n_distractor_attrs=C, seed=sd)
            y = ds.tables["target"]["y"].to_numpy(dtype=np.int64)
            tr, va, te = _split60_20_20(y, sd)
            r3 = run_official_pysubgroup(
                ds, np.concatenate([tr, va]), te, prop_method="word_cross_n3",
                max_hops=3, max_features=None, wracc_prefilter_top=256,
            )
            ws.append(r3["top1_test_wracc"])
            fs.append(float(r3["prop_feature_dim"]))
            ts.append(r3["total_time_sec"])
        b_3way[f"C{C}"] = {"wracc": _agg(ws), "raw_features": _agg(fs), "time_sec": _agg(ts)}
        print(
            f"  [Part B Uncapped Cross3 C={C:2d}] WRAcc={b_3way[f'C{C}']['wracc']['mean']:.4f}, "
            f"feat={b_3way[f'C{C}']['raw_features']['mean']:.0f}, t={b_3way[f'C{C}']['time_sec']['mean']:.2f}s",
            flush=True,
        )
    part_b["uncapped_cross3_3way"] = b_3way
    payload["part_b_order_matched_parity"] = part_b
    _save(payload)

    # ------------------------------------------------------------------
    # PART C: Updated Exp 2 (2x2 XOR True Conditional AVG + Extractor Controls, 10 seeds)
    # ------------------------------------------------------------------
    print("\n=== PART C: Updated Exp 2 (2x2 XOR True Conditional AVG + Extractor Controls) ===", flush=True)
    part_c: Dict[str, Any] = {}
    for tname, gen_fn in [
        ("agg_var_count", lambda sd: generate_aggregate_count_benchmark(n_entities=1200, variable_cardinality=True, seed=sd)),
        ("agg_xor_true_avg", lambda sd: generate_count_unsolvable_avg_benchmark(n_entities=1200, seed=sd)),
    ]:
        c_res: Dict[str, List[float]] = {
            "word_n2_tf_dssd": [],
            "relaggs_dssd": [],
            "cond_agg_dssd": [],
            "univariate_extractor": [],
            "untrained_extractor": [],
            "relsq_gnn_hard": [],
            "relsq_gnn_soft": [],
        }
        seed42_prolog = ""
        for sd in range(42, 52):
            ds = gen_fn(sd)
            ser = serialize_relational_dataset(ds, max_hops=2)
            y = ser.y.astype(np.int64)
            graphs = build_sparse_entity_graphs(ser, range(len(y)), use_row_hub=False)
            tr, va, te = _split60_20_20(y, sd)
            tr_full = np.concatenate([tr, va])

            c_res["word_n2_tf_dssd"].append(
                run_official_pysubgroup(ds, tr_full, te, prop_method="word_n2_tf", depth=2, num_subgroups=3)["top1_test_wracc"]
            )
            c_res["relaggs_dssd"].append(run_relaggs_baseline(ds, tr_full, te)["test_wracc"])
            c_res["cond_agg_dssd"].append(
                run_official_pysubgroup(ds, tr_full, te, prop_method="cond_agg", depth=2, num_subgroups=3)["top1_test_wracc"]
            )
            ru = train_relsq_gnn_single_slot(
                ds, ser, tr, va, te, d_model=48, n_layers=2, pooling_agg="hybrid",
                attribution_mode="univariate", epochs=1, seed=sd, precomputed_graphs=graphs,
            )
            c_res["univariate_extractor"].append(ru["hard_test_wracc"])

            r0 = train_relsq_gnn_single_slot(
                ds, ser, tr, va, te, d_model=48, n_layers=2, pooling_agg="hybrid",
                attribution_mode="untrained_occlusion", epochs=1, seed=sd, precomputed_graphs=graphs,
            )
            c_res["untrained_extractor"].append(r0["hard_test_wracc"])

            rg = train_relsq_gnn_single_slot(
                ds, ser, tr, va, te, d_model=48, n_layers=2, pooling_agg="hybrid",
                aggr="add", readout="max_attn", epochs=30, batch_size=64, lr=3e-3,
                seed=sd, precomputed_graphs=graphs,
            )
            c_res["relsq_gnn_hard"].append(rg["hard_test_wracc"])
            c_res["relsq_gnn_soft"].append(rg["soft_test_wracc"])
            if sd == 42:
                seed42_prolog = rg["prolog"]

        part_c[tname] = {k: _agg(v) for k, v in c_res.items()}
        part_c[tname]["seed42_prolog"] = seed42_prolog
        print(
            f"  [Part C {tname:16s}] W2-TF={part_c[tname]['word_n2_tf_dssd']['mean']:.4f} | "
            f"RELAGGS={part_c[tname]['relaggs_dssd']['mean']:.4f} | "
            f"CondAgg={part_c[tname]['cond_agg_dssd']['mean']:.4f} | "
            f"Univ={part_c[tname]['univariate_extractor']['mean']:.4f} | "
            f"Untr={part_c[tname]['untrained_extractor']['mean']:.4f} | "
            f"GNN-Hard={part_c[tname]['relsq_gnn_hard']['mean']:.4f} | "
            f"GNN-Soft={part_c[tname]['relsq_gnn_soft']['mean']:.4f}",
            flush=True,
        )
        print(f"    Prolog(42): {seed42_prolog}", flush=True)
    payload["part_c_xor_aggregates_and_controls"] = part_c
    _save(payload)

    # ------------------------------------------------------------------
    # PART D: Exp 3a Extractor-Only Controls (10 seeds across noise & prob)
    # ------------------------------------------------------------------
    print("\n=== PART D: Exp 3a Untrained & Univariate Extractor Controls (10 seeds) ===", flush=True)
    part_d: Dict[str, Any] = {}
    regimes = [
        ("noise_0", dict(label_noise=0.0, prob_mode=False)),
        ("noise_5", dict(label_noise=0.05, prob_mode=False)),
        ("noise_15", dict(label_noise=0.15, prob_mode=False)),
        ("noise_25", dict(label_noise=0.25, prob_mode=False)),
        ("prob_45_10", dict(label_noise=0.0, prob_mode=True)),
    ]
    for rname, rkw in regimes:
        uv, ut = [], []
        for sd in range(42, 52):
            ds = generate_coreference_benchmark(depth=2, n_entities=1500, n_distractor_attrs=2, seed=sd)
            tgt = ds.tables[ds.schema.target_table]
            sub = tgt["is_subgroup"].to_numpy(dtype=bool)
            rng_l = np.random.default_rng(sd + 999)
            if rkw["prob_mode"]:
                y_new = np.where(sub, rng_l.random(len(sub)) < 0.45, rng_l.random(len(sub)) < 0.10).astype(np.int64)
            else:
                y_new = sub.astype(np.int64).copy()
                if rkw["label_noise"] > 0:
                    fl = rng_l.random(len(sub)) < rkw["label_noise"]
                    y_new[fl] = 1 - y_new[fl]
            tgt["y"] = y_new
            ser = serialize_relational_dataset(ds, max_hops=2)
            tr, va, te = _split60_20_20(y_new, sd)
            graphs = build_sparse_entity_graphs(ser, range(len(y_new)), use_row_hub=False)
            ru = train_relsq_gnn_single_slot(
                ds, ser, tr, va, te, d_model=48, n_layers=2, pooling_agg="existential",
                attribution_mode="univariate", epochs=1, seed=sd, precomputed_graphs=graphs,
            )
            r0 = train_relsq_gnn_single_slot(
                ds, ser, tr, va, te, d_model=48, n_layers=2, pooling_agg="existential",
                attribution_mode="untrained_occlusion", epochs=1, seed=sd, precomputed_graphs=graphs,
            )
            uv.append(ru["hard_test_wracc"])
            ut.append(r0["hard_test_wracc"])
        part_d[rname] = {"univariate_extractor": _agg(uv), "untrained_occ": _agg(ut)}
        print(f"  [Part D {rname:10s}] Univ={part_d[rname]['univariate_extractor']['mean']:.4f} | Untr={part_d[rname]['untrained_occ']['mean']:.4f}", flush=True)
    payload["part_d_exp3a_extractor_controls"] = part_d
    _save(payload)

    # ------------------------------------------------------------------
    # PART E: F1 DNF 1-to-1 Numeric Literal Parity (5-fold CV + Temporal)
    # ------------------------------------------------------------------
    print("\n=== PART E: F1 DNF Numeric-Literal Parity (CV & Temporal) ===", flush=True)
    ds_f1 = load_rel_f1_dnf(max_entities=4000, seed=42)
    ser_f1 = serialize_relational_dataset(ds_f1, max_hops=3)
    y_f1 = ser_f1.y.astype(np.int64)
    g_f1 = build_sparse_entity_graphs(ser_f1, range(len(y_f1)), use_row_hub=False)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f1_cv: Dict[str, List[float]] = {
        "relsq_gnn_numlit": [], "univariate_numlit": [], "cond_agg_dssd": [], "cond_agg_ssdpp_abs": [],
    }
    f1_fold0_prolog = ""
    for fi, (tr_full, te_idx) in enumerate(skf.split(np.zeros(len(y_f1)), y_f1)):
        rng_f = np.random.default_rng(42 + fi)
        perm = rng_f.permutation(len(tr_full))
        n_va = int(0.2 * len(tr_full))
        va_idx, tr_idx = tr_full[perm[:n_va]], tr_full[perm[n_va:]]

        rg = train_relsq_gnn_single_slot(
            ds_f1, ser_f1, tr_idx, va_idx, te_idx,
            d_model=48, n_layers=2, pooling_agg="hybrid",
            aggr="add", readout="max_attn", epochs=30, batch_size=64, lr=3e-3,
            seed=42 + fi, precomputed_graphs=g_f1,
        )
        f1_cv["relsq_gnn_numlit"].append(rg["hard_test_wracc"])
        if fi == 0:
            f1_fold0_prolog = rg["prolog"]

        ru = train_relsq_gnn_single_slot(
            ds_f1, ser_f1, tr_idx, va_idx, te_idx,
            d_model=48, n_layers=2, pooling_agg="hybrid",
            attribution_mode="univariate", epochs=1, seed=42 + fi, precomputed_graphs=g_f1,
        )
        f1_cv["univariate_numlit"].append(ru["hard_test_wracc"])

        rc = run_official_pysubgroup(ds_f1, tr_full, te_idx, prop_method="cond_agg", depth=2, num_subgroups=3)
        f1_cv["cond_agg_dssd"].append(rc["top1_test_wracc"])

        rs = run_official_ssdpp(
            ds_f1, tr_full, te_idx, prop_method="cond_agg",
            alpha_gain=0.0, min_support=max(10, int(0.02 * len(tr_full))),
        )
        f1_cv["cond_agg_ssdpp_abs"].append(rs.get("set_union_wracc", rs["top1_test_wracc"]))

    # Chronological temporal split (train <2005, val 2005-2006, test >=2007)
    tr_t, va_t, te_t = get_rel_f1_dnf_temporal_indices(ds_f1, val_year=2005, test_year=2007)
    tr_t_full = np.concatenate([tr_t, va_t])
    rg_t = train_relsq_gnn_single_slot(
        ds_f1, ser_f1, tr_t, va_t, te_t,
        d_model=48, n_layers=2, pooling_agg="hybrid",
        aggr="add", readout="max_attn", epochs=30, batch_size=64, lr=3e-3,
        seed=42, precomputed_graphs=g_f1,
    )
    ru_t = train_relsq_gnn_single_slot(
        ds_f1, ser_f1, tr_t, va_t, te_t,
        d_model=48, n_layers=2, pooling_agg="hybrid",
        attribution_mode="univariate", epochs=1, seed=42, precomputed_graphs=g_f1,
    )
    rc_t = run_official_pysubgroup(ds_f1, tr_t_full, te_t, prop_method="cond_agg", depth=2, num_subgroups=3)
    rs_t = run_official_ssdpp(
        ds_f1, tr_t_full, te_t, prop_method="cond_agg",
        alpha_gain=0.0, min_support=max(10, int(0.02 * len(tr_t_full))),
    )
    part_e = {
        "cv_5fold": {k: _agg(v) for k, v in f1_cv.items()},
        "fold0_prolog": f1_fold0_prolog,
        "temporal_split": {
            "relsq_gnn_numlit": round(float(rg_t["hard_test_wracc"]), 4),
            "relsq_gnn_prolog": rg_t["prolog"],
            "univariate_numlit": round(float(ru_t["hard_test_wracc"]), 4),
            "univariate_prolog": ru_t["prolog"],
            "cond_agg_dssd": round(float(rc_t["top1_test_wracc"]), 4),
            "cond_agg_ssdpp_abs": round(float(rs_t.get("set_union_wracc", rs_t["top1_test_wracc"])), 4),
        },
    }
    payload["part_e_f1_numeric_literal_parity"] = part_e
    _save(payload)
    print(
        f"  [Part E F1 DNF CV] GNN-NumLit={part_e['cv_5fold']['relsq_gnn_numlit']['mean']:.4f} | "
        f"Univ-NumLit={part_e['cv_5fold']['univariate_numlit']['mean']:.4f} | "
        f"CondAgg->DSSD={part_e['cv_5fold']['cond_agg_dssd']['mean']:.4f} | "
        f"CondAgg->SSD++={part_e['cv_5fold']['cond_agg_ssdpp_abs']['mean']:.4f}",
        flush=True,
    )
    print(f"  [Part E F1 DNF Fold0] {f1_fold0_prolog}", flush=True)
    print(f"  [Part E F1 DNF Temporal] {part_e['temporal_split']}", flush=True)
    print(f"\n[DONE] Saved {OUT_PATH} in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
