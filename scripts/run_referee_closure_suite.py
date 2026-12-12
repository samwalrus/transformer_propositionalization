"""Comprehensive Referee-Closure Experimental Suite (Experiment 12).

Supports running individual suites in parallel (`--suite A|B1|B2|C|D|E`) with
isolated per-suite JSON outputs (`results/rigorous/exp12_suite_<NAME>.json`)
and `torch.set_num_threads(2)` so Suites A, B1, C, D, E can execute concurrently
across multi-core CPUs, while Suite B2 (OS ru_maxrss & uncontended wall-clock)
runs solo.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqrt_sd.baselines.methods import run_relaggs_baseline
from sqrt_sd.baselines.official_baselines import (
    run_official_popper,
    run_official_pysubgroup,
    run_official_ssdpp,
    run_pyg_rgcn_baseline,
)
from sqrt_sd.data.classic.extra_loaders import (
    load_breast_cancer,
    load_imdb_top,
    load_mushroom,
    load_tic_tac_toe,
    load_zendo2_noisy,
)
from sqrt_sd.data.classic.loaders import (
    load_carcinogenesis,
    load_mutagenesis_42,
    load_mutagenesis_188,
    load_trains,
)
from sqrt_sd.data.relbench_f1 import (
    get_rel_f1_dnf_temporal_indices,
    load_rel_f1_dnf,
    load_rel_f1_drivers,
)
from sqrt_sd.data.synthetic.aggregates import (
    generate_aggregate_count_benchmark,
    generate_count_unsolvable_avg_benchmark,
)
from sqrt_sd.data.synthetic.coreference import (
    generate_coref_3way_benchmark,
    generate_coreference_benchmark,
    generate_4way_coreference_benchmark,
)
from sqrt_sd.data.synthetic.multisubtype import generate_multisubtype_benchmark
from sqrt_sd.data.witemizer import serialize_relational_dataset
from sqrt_sd.models.relsq_gnn import (
    build_sparse_entity_graphs,
    train_relsq_gnn_boosted_list,
    train_relsq_gnn_single_slot,
)

RAW_CLASSIC = ROOT / "data" / "raw" / "classic"
RAW_EXTRA = ROOT / "data" / "raw" / "extra"
OUT_DIR = ROOT / "results" / "rigorous"


def _agg(vals: List[float]) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "sd": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4),
        "n": len(a),
        "values": [round(float(x), 4) for x in a],
    }


def _save_suite(name: str, data: Dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"exp12_suite_{name}.json"
    p.write_text(json.dumps(data, indent=2))
    print(f"[saved] {p}", flush=True)


def _split_60_20_20(n: int, y: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.arange(n, dtype=np.int64)
    pos = idx[y == 1]
    neg = idx[y == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    p1, p2 = int(0.6 * len(pos)), int(0.8 * len(pos))
    n1, n2 = int(0.6 * len(neg)), int(0.8 * len(neg))
    tr = np.concatenate([pos[:p1], neg[:n1]])
    va = np.concatenate([pos[p1:p2], neg[n1:n2]])
    te = np.concatenate([pos[p2:], neg[n2:]])
    rng.shuffle(tr); rng.shuffle(va); rng.shuffle(te)
    return tr, va, te


def _make_exp3_dataset(n_entities: int, label_noise: float = 0.0, prob_mode: bool = False, seed: int = 42):
    ds = generate_coreference_benchmark(
        depth=2, n_entities=n_entities, label_noise=0.0 if prob_mode else label_noise, seed=seed
    )
    if prob_mode:
        rng = np.random.default_rng(seed + 999)
        tdf = ds.tables[ds.schema.target_table].copy()
        s = tdf["is_subgroup"].to_numpy(dtype=bool)
        p = np.where(s, 0.45, 0.10)
        tdf["y"] = (rng.random(len(s)) < p).astype(np.int64)
        ds.tables[ds.schema.target_table] = tdf
    return ds


# ============================================================================
# SUITE A: Architectural & Attribution Ablations on 3-Way Parity (10 seeds)
# ============================================================================
def run_suite_a() -> None:
    print("=== SUITE A: R-GCN Aggregation, Readout & Attribution Ablations (10 seeds) ===", flush=True)
    seeds = list(range(42, 52))
    variants = [
        ("add_maxattn_occ", dict(aggr="add", readout="max_attn", use_row_hub=False, attribution_mode="occlusion")),
        ("mean_maxattn_occ", dict(aggr="mean", readout="max_attn", use_row_hub=False, attribution_mode="occlusion")),
        ("add_maxonly_occ", dict(aggr="add", readout="max", use_row_hub=False, attribution_mode="occlusion")),
        ("add_attnonly_occ", dict(aggr="add", readout="attn", use_row_hub=False, attribution_mode="occlusion")),
        ("add_meanonly_occ", dict(aggr="add", readout="mean", use_row_hub=False, attribution_mode="occlusion")),
        ("add_maxattn_gradnorm", dict(aggr="add", readout="max_attn", use_row_hub=False, attribution_mode="gradnorm")),
        ("untrained_occ", dict(aggr="add", readout="max_attn", use_row_hub=False, attribution_mode="untrained_occlusion")),
        ("univariate_only", dict(aggr="add", readout="max_attn", use_row_hub=False, attribution_mode="univariate")),
    ]
    res: Dict[str, Dict[str, List[float]]] = {
        vname: {"hard": [], "soft": [], "fid": [], "solved": [], "time": []}
        for vname, _ in variants
    }

    for sd in seeds:
        t_s = time.perf_counter()
        ds = generate_coref_3way_benchmark(n_entities=1200, n_distractor_attrs=2, seed=sd)
        ser = serialize_relational_dataset(ds, max_hops=3)
        y = ser.y.astype(np.int64)
        tr, va, te = _split_60_20_20(len(y), y, seed=sd)
        g_clique = build_sparse_entity_graphs(ser, range(len(y)), use_row_hub=False)

        for vname, kw in variants:
            r = train_relsq_gnn_single_slot(
                ds, ser, tr, va, te,
                d_model=64, n_layers=3, pooling_agg="existential",
                epochs=35, batch_size=64, lr=3e-3, dropout=0.05,
                seed=sd, precomputed_graphs=g_clique, **kw,
            )
            res[vname]["hard"].append(r["hard_test_wracc"])
            res[vname]["soft"].append(r["soft_test_wracc"])
            res[vname]["fid"].append(r["soft_hard_fidelity"])
            res[vname]["solved"].append(1.0 if r["hard_test_wracc"] >= 0.17 else 0.0)
            res[vname]["time"].append(r["time_sec"])
        print(
            f"  [Suite A] seed {sd} done ({time.perf_counter()-t_s:.1f}s): "
            f"add={res['add_maxattn_occ']['hard'][-1]:.3f}, mean={res['mean_maxattn_occ']['hard'][-1]:.3f}, "
            f"max={res['add_maxonly_occ']['hard'][-1]:.3f}, attn={res['add_attnonly_occ']['hard'][-1]:.3f}, "
            f"meanpool={res['add_meanonly_occ']['hard'][-1]:.3f}, grad={res['add_maxattn_gradnorm']['hard'][-1]:.3f}, "
            f"untr={res['untrained_occ']['hard'][-1]:.3f}, univ={res['univariate_only']['hard'][-1]:.3f}",
            flush=True,
        )

    summary = {}
    for vname, d in res.items():
        summary[vname] = {
            "hard_wracc": _agg(d["hard"]),
            "soft_wracc": _agg(d["soft"]),
            "fidelity": _agg(d["fid"]),
            "solved_out_of_10": int(sum(d["solved"])),
            "mean_time_sec": round(float(np.mean(d["time"])), 2),
        }
        print(
            f"  SUMMARY {vname:22s}: Hard={summary[vname]['hard_wracc']['mean']:.4f}±{summary[vname]['hard_wracc']['sd']:.4f} "
            f"({summary[vname]['solved_out_of_10']:2d}/10) | Soft={summary[vname]['soft_wracc']['mean']:.4f} "
            f"| Fid={summary[vname]['fidelity']['mean']:.3f}",
            flush=True,
        )
    _save_suite("A", summary)


# ============================================================================
# SUITE B1: 4-Table Shortcut-Free 4-Way Parity (10 seeds)
# ============================================================================
def run_suite_b1() -> None:
    print("=== SUITE B1: 4-Table Shortcut-Free 4-Way Parity (10 seeds) ===", flush=True)
    seeds = list(range(42, 52))
    b1: Dict[str, Dict[str, List[float]]] = {
        m: {"hard": [], "soft": [], "fid": [], "solved": [], "time": []}
        for m in ("cross2_dssd", "cross3_dssd", "relsq_gnn_add", "relsq_gnn_mean", "untrained_occ", "univariate_only", "pyg_rgcn_bb")
    }
    seed42_rule = ""
    for sd in seeds:
        t_s = time.perf_counter()
        ds = generate_4way_coreference_benchmark(n_entities=1200, n_distractor_attrs=0, seed=sd)
        ser = serialize_relational_dataset(ds, max_hops=4)
        y = ser.y.astype(np.int64)
        tr, va, te = _split_60_20_20(len(y), y, seed=sd)
        tr_full = np.concatenate([tr, va])
        graphs = build_sparse_entity_graphs(ser, range(len(y)), use_row_hub=False)

        r2 = run_official_pysubgroup(ds, tr_full, te, prop_method="word_cross_n2", depth=2, num_subgroups=3, max_hops=4)
        b1["cross2_dssd"]["hard"].append(r2["top1_test_wracc"])
        b1["cross2_dssd"]["solved"].append(1.0 if r2["top1_test_wracc"] >= 0.17 else 0.0)
        b1["cross2_dssd"]["time"].append(r2["total_time_sec"])

        r3 = run_official_pysubgroup(ds, tr_full, te, prop_method="word_cross_n3", depth=2, num_subgroups=3, max_hops=4)
        b1["cross3_dssd"]["hard"].append(r3["top1_test_wracc"])
        b1["cross3_dssd"]["solved"].append(1.0 if r3["top1_test_wracc"] >= 0.17 else 0.0)
        b1["cross3_dssd"]["time"].append(r3["total_time_sec"])

        for key, aggr_mode, amode in (
            ("relsq_gnn_add", "add", "occlusion"),
            ("relsq_gnn_mean", "mean", "occlusion"),
            ("untrained_occ", "add", "untrained_occlusion"),
            ("univariate_only", "add", "univariate"),
        ):
            rg = train_relsq_gnn_single_slot(
                ds, ser, tr, va, te,
                d_model=64, n_layers=4, pooling_agg="existential",
                aggr=aggr_mode, readout="max_attn", attribution_mode=amode,
                epochs=45, batch_size=64, lr=3e-3, dropout=0.05,
                seed=sd, precomputed_graphs=graphs,
            )
            b1[key]["hard"].append(rg["hard_test_wracc"])
            b1[key]["soft"].append(rg["soft_test_wracc"])
            b1[key]["fid"].append(rg["soft_hard_fidelity"])
            b1[key]["solved"].append(1.0 if rg["hard_test_wracc"] >= 0.17 else 0.0)
            b1[key]["time"].append(rg["time_sec"])
            if key == "relsq_gnn_add" and sd == 42:
                seed42_rule = rg["prolog"]

        rp = run_pyg_rgcn_baseline(ser, tr, va, te, hidden_dim=64, num_layers=4, epochs=45, seed=sd)
        b1["pyg_rgcn_bb"]["soft"].append(rp["test_wracc"])
        b1["pyg_rgcn_bb"]["solved"].append(1.0 if rp["test_wracc"] >= 0.17 else 0.0)
        b1["pyg_rgcn_bb"]["time"].append(rp["time_sec"])

        print(
            f"  [Suite B1] seed {sd} ({time.perf_counter()-t_s:.1f}s): "
            f"C2={b1['cross2_dssd']['hard'][-1]:.3f}, C3={b1['cross3_dssd']['hard'][-1]:.3f}, "
            f"GNN-add={b1['relsq_gnn_add']['hard'][-1]:.3f}, GNN-mean={b1['relsq_gnn_mean']['hard'][-1]:.3f}, "
            f"RGCN={b1['pyg_rgcn_bb']['soft'][-1]:.3f}",
            flush=True,
        )

    b1_sum: Dict[str, Any] = {}
    for m, d in b1.items():
        b1_sum[m] = {
            "hard_wracc": _agg(d["hard"]) if d["hard"] else None,
            "soft_wracc": _agg(d["soft"]) if d["soft"] else None,
            "fidelity": _agg(d["fid"]) if d["fid"] else None,
            "solved_out_of_10": int(sum(d["solved"])),
            "mean_time_sec": round(float(np.mean(d["time"])), 2),
        }
    b1_sum["seed42_prolog"] = seed42_rule
    _save_suite("B1", b1_sum)


# ============================================================================
# SUITE B2 (RUN SOLO): High-C 3-Way & 4-Way Isolated-Subprocess OS RSS & Time
# ============================================================================
def _run_isolated_rss_probe(cmd_code: str, timeout: int = 180) -> Dict[str, Any]:
    wrapper = f"""
import json, resource, sys, time
sys.path.insert(0, {str(ROOT / 'src')!r})
t0 = time.perf_counter()
res = {{}}
{cmd_code}
elapsed = time.perf_counter() - t0
rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss_mb = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0
res["time_sec"] = round(elapsed, 2)
res["peak_rss_mb"] = round(rss_mb, 1)
print("__PROBE__" + json.dumps(res))
"""
    try:
        cp = subprocess.run([sys.executable, "-c", wrapper], capture_output=True, text=True, timeout=timeout)
        for ln in cp.stdout.splitlines():
            if ln.startswith("__PROBE__"):
                return json.loads(ln[len("__PROBE__") :])
        return {"status": "error", "stderr": cp.stderr[-300:], "time_sec": timeout, "peak_rss_mb": 0.0}
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "time_sec": timeout, "peak_rss_mb": 0.0}


def run_suite_b2() -> None:
    print("=== SUITE B2 (SOLO): High-C 3-Way & 4-Way OS Peak RSS & Wall-Clock ===", flush=True)
    rows = []
    for C in (2, 8, 16, 24):
        row: Dict[str, Any] = {"C": C}
        p_c3 = _run_isolated_rss_probe(f"""
import numpy as np
from sqrt_sd.data.synthetic.coreference import generate_coref_3way_benchmark
from sqrt_sd.baselines.official_baselines import run_official_pysubgroup
ds = generate_coref_3way_benchmark(n_entities=800, n_distractor_attrs={C}, seed=42)
tr, te = np.arange(640), np.arange(640, 800)
r = run_official_pysubgroup(ds, tr, te, prop_method='word_cross_n3', depth=2, num_subgroups=3, max_hops=3)
res['wracc'] = round(float(r['top1_test_wracc']), 4)
res['n_features'] = int(r['prop_feature_dim'])
""", timeout=240)
        row["cross3_dssd"] = p_c3

        p_gnn = _run_isolated_rss_probe(f"""
import numpy as np, torch
torch.set_num_threads(4)
from sqrt_sd.data.synthetic.coreference import generate_coref_3way_benchmark
from sqrt_sd.data.witemizer import serialize_relational_dataset
from sqrt_sd.models.relsq_gnn import train_relsq_gnn_single_slot
ds = generate_coref_3way_benchmark(n_entities=800, n_distractor_attrs={C}, seed=42)
ser = serialize_relational_dataset(ds, max_hops=3)
tr, va, te = np.arange(480), np.arange(480, 640), np.arange(640, 800)
r = train_relsq_gnn_single_slot(ds, ser, tr, va, te, d_model=64, n_layers=3, pooling_agg='existential', aggr='add', readout='max', epochs=35, seed=42)
res['wracc'] = round(float(r['hard_test_wracc']), 4)
res['soft_wracc'] = round(float(r['soft_test_wracc']), 4)
res['vocab'] = len(ser.vocab)
""", timeout=240)
        row["relsq_gnn"] = p_gnn

        rows.append(row)
        print(
            f"  [B2 3-way C={C:2d}] Cross3: WRAcc={p_c3.get('wracc','?')}, feat={p_c3.get('n_features','?')}, "
            f"{p_c3['time_sec']}s, {p_c3['peak_rss_mb']}MB | "
            f"RelSQ-GNN: WRAcc={p_gnn.get('wracc','?')} (soft={p_gnn.get('soft_wracc','?')}), vocab={p_gnn.get('vocab','?')}, "
            f"{p_gnn['time_sec']}s, {p_gnn['peak_rss_mb']}MB",
            flush=True,
        )

    # Also measure 4-way parity (C=0, 2) isolated OS RSS for Cross3 vs RelSQ-GNN!
    b2_4way = []
    for C in (0, 2):
        p_c3_4 = _run_isolated_rss_probe(f"""
import numpy as np
from sqrt_sd.data.synthetic.coreference import generate_4way_coreference_benchmark
from sqrt_sd.baselines.official_baselines import run_official_pysubgroup
ds = generate_4way_coreference_benchmark(n_entities=1200, n_distractor_attrs={C}, seed=42)
tr, te = np.arange(960), np.arange(960, 1200)
r = run_official_pysubgroup(ds, tr, te, prop_method='word_cross_n3', depth=2, num_subgroups=3, max_hops=4)
res['wracc'] = round(float(r['top1_test_wracc']), 4)
res['n_features'] = int(r['prop_feature_dim'])
""", timeout=150)
        p_gnn_4 = _run_isolated_rss_probe(f"""
import numpy as np, torch
torch.set_num_threads(4)
from sqrt_sd.data.synthetic.coreference import generate_4way_coreference_benchmark
from sqrt_sd.data.witemizer import serialize_relational_dataset
from sqrt_sd.models.relsq_gnn import train_relsq_gnn_single_slot
ds = generate_4way_coreference_benchmark(n_entities=1200, n_distractor_attrs={C}, seed=42)
ser = serialize_relational_dataset(ds, max_hops=4)
tr, va, te = np.arange(720), np.arange(720, 960), np.arange(960, 1200)
r = train_relsq_gnn_single_slot(ds, ser, tr, va, te, d_model=64, n_layers=4, pooling_agg='existential', aggr='add', readout='max', epochs=40, seed=42)
res['wracc'] = round(float(r['hard_test_wracc']), 4)
res['soft_wracc'] = round(float(r['soft_test_wracc']), 4)
res['vocab'] = len(ser.vocab)
""", timeout=240)
        b2_4way.append({"C": C, "cross3_dssd": p_c3_4, "relsq_gnn": p_gnn_4})
        print(
            f"  [B2 4-way C={C:2d}] Cross3: WRAcc={p_c3_4.get('wracc','?')}, feat={p_c3_4.get('n_features','?')}, "
            f"{p_c3_4['time_sec']}s, {p_c3_4['peak_rss_mb']}MB | "
            f"RelSQ-GNN: WRAcc={p_gnn_4.get('wracc','?')}, vocab={p_gnn_4.get('vocab','?')}, "
            f"{p_gnn_4['time_sec']}s, {p_gnn_4['peak_rss_mb']}MB",
            flush=True,
        )

    _save_suite("B2", {"high_c_3way": rows, "four_way_rss": b2_4way})


# ============================================================================
# SUITE C: Exp 2 Variable-Card COUNT & True COUNT-Unsolvable AVG (10 seeds)
# ============================================================================
def run_suite_c() -> None:
    print("=== SUITE C: Exp 2 Variable-Card COUNT & COUNT-Unsolvable Continuous AVG (10 seeds) ===", flush=True)
    seeds = list(range(42, 52))
    out: Dict[str, Any] = {}

    for tname, gen_fn in [
        ("agg_var_count", lambda n_entities, seed: generate_aggregate_count_benchmark(n_entities=n_entities, variable_cardinality=True, seed=seed)),
        ("agg_true_avg", generate_count_unsolvable_avg_benchmark),
    ]:
        m_res: Dict[str, List[float]] = {
            "word_n2_tf_dssd": [],
            "relaggs_dssd": [],
            "cond_agg_dssd": [],
            "relsq_gnn_hard": [],
            "relsq_gnn_soft": [],
            "pyg_rgcn_bb": [],
        }
        rule_sample = ""
        for sd in seeds:
            ds = gen_fn(n_entities=1200, seed=sd)
            ser = serialize_relational_dataset(ds, max_hops=2)
            y = ser.y.astype(np.int64)
            tr, va, te = _split_60_20_20(len(y), y, seed=sd)
            tr_full = np.concatenate([tr, va])

            r_w2 = run_official_pysubgroup(ds, tr_full, te, prop_method="word_n2_tf", depth=2, num_subgroups=3)
            m_res["word_n2_tf_dssd"].append(r_w2["top1_test_wracc"])

            r_rel = run_relaggs_baseline(ds, tr_full, te, max_hops=2)
            m_res["relaggs_dssd"].append(r_rel["test_wracc"])

            r_ca = run_official_pysubgroup(ds, tr_full, te, prop_method="cond_agg", depth=2, num_subgroups=3)
            m_res["cond_agg_dssd"].append(r_ca["top1_test_wracc"])

            rg = train_relsq_gnn_single_slot(
                ds, ser, tr, va, te,
                d_model=64, n_layers=2, pooling_agg="hybrid",
                aggr="add", readout="max_attn", epochs=35, batch_size=64, lr=3e-3, seed=sd,
            )
            m_res["relsq_gnn_hard"].append(rg["hard_test_wracc"])
            m_res["relsq_gnn_soft"].append(rg["soft_test_wracc"])
            if sd == 42:
                rule_sample = rg["prolog"]

            rp = run_pyg_rgcn_baseline(ser, tr, va, te, hidden_dim=64, num_layers=2, epochs=35, seed=sd)
            m_res["pyg_rgcn_bb"].append(rp["test_wracc"])
            print(f"  [Suite C {tname}] seed {sd}: W2-TF={r_w2['top1_test_wracc']:.3f}, RELAGGS={r_rel['test_wracc']:.3f}, CondAgg={r_ca['top1_test_wracc']:.3f}, GNN={rg['hard_test_wracc']:.3f}", flush=True)

        out[tname] = {k: _agg(v) for k, v in m_res.items()}
        out[tname]["seed42_prolog"] = rule_sample
        print(f"  SUMMARY {tname}: {out[tname]['relsq_gnn_hard']['mean']:.4f} | rule={rule_sample}", flush=True)

    _save_suite("C", out)


# ============================================================================
# SUITE D: Exp 3a & 3b Closed (RelSQ-GNN, Cross2->DSSD, SSD++ abs, 60s Popper)
# ============================================================================
def run_suite_d() -> None:
    print("=== SUITE D: Exp 3a Noise & Exp 3b Large-N Probabilistic Crossover ===", flush=True)
    d1: Dict[str, Any] = {}
    regimes = [
        ("noise_0", dict(label_noise=0.0, prob_mode=False)),
        ("noise_5", dict(label_noise=0.05, prob_mode=False)),
        ("noise_15", dict(label_noise=0.15, prob_mode=False)),
        ("noise_25", dict(label_noise=0.25, prob_mode=False)),
        ("prob_45_10", dict(label_noise=0.0, prob_mode=True)),
    ]
    for rname, rkw in regimes:
        vals: Dict[str, List[float]] = {
            "relsq_gnn_hard": [], "relsq_gnn_soft": [],
            "ssdpp_abs": [], "popper_60s": [],
        }
        for sd in range(42, 52):
            ds = _make_exp3_dataset(n_entities=1500, seed=sd, **rkw)
            ser = serialize_relational_dataset(ds, max_hops=2)
            y = ser.y.astype(np.int64)
            tr, va, te = _split_60_20_20(len(y), y, seed=sd)
            tr_full = np.concatenate([tr, va])

            rg = train_relsq_gnn_single_slot(
                ds, ser, tr, va, te,
                d_model=48, n_layers=2, pooling_agg="existential",
                aggr="add", readout="max_attn", epochs=35, batch_size=64, lr=3e-3, seed=sd,
            )
            vals["relsq_gnn_hard"].append(rg["hard_test_wracc"])
            vals["relsq_gnn_soft"].append(rg["soft_test_wracc"])

            rs = run_official_ssdpp(ds, tr_full, te, prop_method="word_cross_n2", alpha_gain=0.0, min_support=15)
            vals["ssdpp_abs"].append(rs.get("set_union_wracc", rs["top1_test_wracc"]))

            if sd < 47:
                rp = run_official_popper(ds, tr_full, te, noisy=True, timeout_sec=60, max_train_examples=600)
                vals["popper_60s"].append(rp["test_wracc"])

        d1[rname] = {k: _agg(v) for k, v in vals.items()}
        print(
            f"  [Suite D Exp 3a {rname:10s}] RelSQ-GNN={d1[rname]['relsq_gnn_hard']['mean']:.4f}±{d1[rname]['relsq_gnn_hard']['sd']:.4f} | "
            f"SSD++(abs)={d1[rname]['ssdpp_abs']['mean']:.4f} | Popper(60s)={d1[rname]['popper_60s']['mean']:.4f}",
            flush=True,
        )

    d2: Dict[str, Any] = {}
    for N in (500, 1500, 5000, 10000):
        vals: Dict[str, List[float]] = {
            "cross2_dssd": [], "ssdpp_abs": [], "ssdpp_norm": [],
            "popper_60s": [], "relsq_gnn_hard": [], "relsq_gnn_soft": [],
        }
        for sd in range(42, 47):
            ds = _make_exp3_dataset(n_entities=N, prob_mode=True, seed=sd)
            ser = serialize_relational_dataset(ds, max_hops=2)
            y = ser.y.astype(np.int64)
            tr, va, te = _split_60_20_20(len(y), y, seed=sd)
            tr_full = np.concatenate([tr, va])

            r_d = run_official_pysubgroup(ds, tr_full, te, prop_method="word_cross_n2", depth=2, num_subgroups=3)
            vals["cross2_dssd"].append(r_d["top1_test_wracc"])

            ms = max(10, int(0.02 * len(tr_full)))
            r_sa = run_official_ssdpp(ds, tr_full, te, prop_method="word_cross_n2", alpha_gain=0.0, min_support=ms)
            vals["ssdpp_abs"].append(r_sa.get("set_union_wracc", r_sa["top1_test_wracc"]))

            r_sn = run_official_ssdpp(ds, tr_full, te, prop_method="word_cross_n2", alpha_gain=1.0, min_support=ms)
            vals["ssdpp_norm"].append(r_sn.get("set_union_wracc", r_sn["top1_test_wracc"]))

            rp = run_official_popper(ds, tr_full, te, noisy=True, timeout_sec=60, max_train_examples=600)
            vals["popper_60s"].append(rp["test_wracc"])

            rg = train_relsq_gnn_single_slot(
                ds, ser, tr, va, te,
                d_model=48, n_layers=2, pooling_agg="existential",
                aggr="add", readout="max_attn", epochs=30, batch_size=128 if N >= 5000 else 64, lr=3e-3, seed=sd,
            )
            vals["relsq_gnn_hard"].append(rg["hard_test_wracc"])
            vals["relsq_gnn_soft"].append(rg["soft_test_wracc"])

        d2[str(N)] = {k: _agg(v) for k, v in vals.items()}
        print(
            f"  [Suite D Exp 3b N={N:5d}] DSSD={d2[str(N)]['cross2_dssd']['mean']:.4f} | "
            f"SSD++(abs)={d2[str(N)]['ssdpp_abs']['mean']:.4f} | SSD++(norm)={d2[str(N)]['ssdpp_norm']['mean']:.4f} | "
            f"Popper(60s)={d2[str(N)]['popper_60s']['mean']:.4f} | RelSQ-GNN={d2[str(N)]['relsq_gnn_hard']['mean']:.4f}",
            flush=True,
        )

    _save_suite("D", {"exp3a_noise": d1, "exp3b_prob_N": d2})


# ============================================================================
# SUITE E: Real Datasets (Pruned RelSQ-GNN, Untrained/Univariate Extractor,
#          SSD++ abs, F1 Temporal Split, + 10-Seed Planted K*=2 MDL)
# ============================================================================
def run_suite_e() -> None:
    print("=== SUITE E: Validation-Pruned RelSQ-GNN, Extractor Ablations, F1 Temporal & 10-Seed MDL ===", flush=True)
    real_loaders = [
        ("trains", lambda: load_trains(RAW_CLASSIC), 2, "existential"),
        ("zendo2_10", lambda: load_zendo2_noisy(RAW_EXTRA), 2, "hybrid"),
        ("mutag_42", lambda: load_mutagenesis_42(RAW_CLASSIC), 2, "hybrid"),
        ("mutag_188", lambda: load_mutagenesis_188(RAW_CLASSIC), 2, "hybrid"),
        ("carcinogenesis", lambda: load_carcinogenesis(RAW_CLASSIC), 2, "hybrid"),
        ("imdb_top", lambda: load_imdb_top(RAW_EXTRA), 2, "hybrid"),
        ("rel_f1_drivers", lambda: load_rel_f1_drivers(seed=42), 2, "hybrid"),
        ("rel_f1_dnf", lambda: load_rel_f1_dnf(max_entities=4000, seed=42), 2, "hybrid"),
        ("breast_cancer", lambda: load_breast_cancer(), 2, "existential"),
        ("tic_tac_toe", lambda: load_tic_tac_toe(RAW_EXTRA), 2, "existential"),
        ("mushroom", lambda: load_mushroom(RAW_EXTRA), 2, "existential"),
    ]

    e_real: Dict[str, Any] = {}
    for dname, loader, nl, pagg in real_loaders:
        ds = loader()
        ser = serialize_relational_dataset(ds, max_hops=3)
        y = ser.y.astype(np.int64)
        graphs = build_sparse_entity_graphs(ser, range(len(y)), use_row_hub=False)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        prop_m = "direct" if len(ds.tables) == 1 else "word_cross_n2"

        f_gnn, f_gnn_soft, f_fid, f_untr, f_univ, f_ssda = [], [], [], [], [], []
        f0_rule = ""
        for fi, (tr_full, te_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
            inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + fi)
            tr_r, va_r = next(inner.split(np.zeros(len(tr_full)), y[tr_full]))
            tr_idx, va_idx = tr_full[tr_r], tr_full[va_r]

            r_g = train_relsq_gnn_single_slot(
                ds, ser, tr_idx, va_idx, te_idx,
                d_model=48, n_layers=nl, pooling_agg=pagg,
                aggr="add", readout="max_attn", attribution_mode="occlusion",
                use_val_pruning=True, abstain_on_nonpositive_val=True,
                epochs=40, batch_size=64, lr=3e-3, seed=42 + fi, precomputed_graphs=graphs,
            )
            f_gnn.append(r_g["hard_test_wracc"])
            f_gnn_soft.append(r_g["soft_test_wracc"])
            f_fid.append(r_g["soft_hard_fidelity"])
            if fi == 0:
                f0_rule = r_g["prolog"]

            r_u = train_relsq_gnn_single_slot(
                ds, ser, tr_idx, va_idx, te_idx,
                d_model=48, n_layers=nl, pooling_agg=pagg,
                aggr="add", readout="max_attn", attribution_mode="untrained_occlusion",
                use_val_pruning=True, abstain_on_nonpositive_val=True,
                epochs=1, seed=42 + fi, precomputed_graphs=graphs,
            )
            f_untr.append(r_u["hard_test_wracc"])

            r_uv = train_relsq_gnn_single_slot(
                ds, ser, tr_idx, va_idx, te_idx,
                pooling_agg=pagg, attribution_mode="univariate",
                use_val_pruning=True, abstain_on_nonpositive_val=True,
                seed=42 + fi, precomputed_graphs=graphs,
            )
            f_univ.append(r_uv["hard_test_wracc"])

            r_sa = run_official_ssdpp(ds, tr_full, te_idx, prop_method=prop_m, alpha_gain=0.0, min_support=max(3, int(0.02 * len(tr_full))))
            f_ssda.append(r_sa.get("set_union_wracc", r_sa["top1_test_wracc"]))

        e_real[dname] = {
            "relsq_gnn_pruned": _agg(f_gnn),
            "relsq_gnn_soft": _agg(f_gnn_soft),
            "fidelity": _agg(f_fid),
            "untrained_extractor": _agg(f_untr),
            "univariate_extractor": _agg(f_univ),
            "ssdpp_abs": _agg(f_ssda),
            "fold0_prolog": f0_rule,
        }
        print(
            f"  [Suite E {dname:14s}] GNN-Pruned={e_real[dname]['relsq_gnn_pruned']['mean']:.4f}±{e_real[dname]['relsq_gnn_pruned']['sd']:.4f} "
            f"(Fid={e_real[dname]['fidelity']['mean']:.2f}) | Untr={e_real[dname]['untrained_extractor']['mean']:.4f} | "
            f"Univ={e_real[dname]['univariate_extractor']['mean']:.4f} | SSD++(abs)={e_real[dname]['ssdpp_abs']['mean']:.4f}",
            flush=True,
        )
        print(f"    Fold0 pruned rule: {f0_rule}", flush=True)

    # Strict Temporal Split on Custom F1 DNF (train < 2005, val 2005-2009, test >= 2010)
    ds_f1 = load_rel_f1_dnf(max_entities=4000, seed=42)
    ser_f1 = serialize_relational_dataset(ds_f1, max_hops=3)
    tr_t, va_t, te_t = get_rel_f1_dnf_temporal_indices(ds_f1)
    tr_tv = np.concatenate([tr_t, va_t])
    r_f1_dssd = run_official_pysubgroup(ds_f1, tr_tv, te_t, prop_method="word_cross_n2", depth=2, num_subgroups=3)
    r_f1_ssda = run_official_ssdpp(ds_f1, tr_tv, te_t, prop_method="word_cross_n2", alpha_gain=0.0, min_support=20)
    r_f1_gnn = train_relsq_gnn_single_slot(
        ds_f1, ser_f1, tr_t, va_t, te_t,
        d_model=48, n_layers=2, pooling_agg="hybrid", aggr="add",
        use_val_pruning=True, epochs=40, batch_size=64, lr=3e-3, seed=42,
    )
    r_f1_univ = train_relsq_gnn_single_slot(
        ds_f1, ser_f1, tr_t, va_t, te_t,
        pooling_agg="hybrid", attribution_mode="univariate", use_val_pruning=True, seed=42,
    )
    f1_temporal = {
        "n_train": int(len(tr_t)), "n_val": int(len(va_t)), "n_test": int(len(te_t)),
        "cross2_dssd": round(float(r_f1_dssd["top1_test_wracc"]), 4),
        "ssdpp_abs": round(float(r_f1_ssda.get("set_union_wracc", r_f1_ssda["top1_test_wracc"])), 4),
        "relsq_gnn_hard": round(float(r_f1_gnn["hard_test_wracc"]), 4),
        "relsq_gnn_soft": round(float(r_f1_gnn["soft_test_wracc"]), 4),
        "relsq_gnn_prolog": r_f1_gnn["prolog"],
        "univariate_hard": round(float(r_f1_univ["hard_test_wracc"]), 4),
    }
    print(f"  [Suite E F1 Temporal]: {f1_temporal}", flush=True)

    # 10-Seed Planted K*=2 Boosted MDL Variance Audit
    k_gnn, w_gnn, k_ssda, k_ssdn = [], [], [], []
    for sd in range(42, 52):
        ds_k = generate_multisubtype_benchmark(n_entities=1200, seed=sd)
        ser_k = serialize_relational_dataset(ds_k, max_hops=2)
        y_k = ser_k.y.astype(np.int64)
        tr, va, te = _split_60_20_20(len(y_k), y_k, seed=sd)
        tr_full = np.concatenate([tr, va])
        rb = train_relsq_gnn_boosted_list(
            ds_k, ser_k, tr, va, te, k_max=4, d_model=48, n_layers=2,
            pooling_agg="existential", epochs=30, seed=sd,
        )
        k_gnn.append(float(rb["k_found"]))
        w_gnn.append(float(rb["list_union_test_wracc"]))
        rsa = run_official_ssdpp(ds_k, tr_full, te, prop_method="word_cross_n2", alpha_gain=0.0, min_support=15)
        rsn = run_official_ssdpp(ds_k, tr_full, te, prop_method="word_cross_n2", alpha_gain=1.0, min_support=15)
        k_ssda.append(float(rsa["num_subgroups_found"]))
        k_ssdn.append(float(rsn["num_subgroups_found"]))

    mdl_10seed = {
        "relsq_gnn_k_hat": _agg(k_gnn),
        "relsq_gnn_union_wracc": _agg(w_gnn),
        "ssdpp_abs_k_hat": _agg(k_ssda),
        "ssdpp_norm_k_hat": _agg(k_ssdn),
    }
    print(
        f"  [Suite E 10-Seed MDL] RelSQ-GNN K_hat={mdl_10seed['relsq_gnn_k_hat']['mean']:.2f}±{mdl_10seed['relsq_gnn_k_hat']['sd']:.2f} | "
        f"SSD++(abs)={mdl_10seed['ssdpp_abs_k_hat']['mean']:.2f}±{mdl_10seed['ssdpp_abs_k_hat']['sd']:.2f} | "
        f"SSD++(norm)={mdl_10seed['ssdpp_norm_k_hat']['mean']:.2f}±{mdl_10seed['ssdpp_norm_k_hat']['sd']:.2f}",
        flush=True,
    )

    _save_suite(
        "E",
        {
            "real_5fold_cv": e_real,
            "f1_dnf_temporal": f1_temporal,
            "planted_k2_10seed_mdl": mdl_10seed,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["A", "B1", "B2", "C", "D", "E"])
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    dispatch = {
        "A": run_suite_a,
        "B1": run_suite_b1,
        "B2": run_suite_b2,
        "C": run_suite_c,
        "D": run_suite_d,
        "E": run_suite_e,
    }
    dispatch[args.suite]()
    print(f"Suite {args.suite} finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
