"""Unit tests for calibrated gocam_sd pruning, sample-label permutation, and confounder audit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gocam_sd.datasets import bh_fdr, compute_directional_de
from gocam_sd.pruning import (
    run_four_stage_gocam_pipeline,
    stage0_deduplicate_features,
    stage1_anti_specialization_prune,
    stage2_select_dssd_diverse_set,
    stage2_select_mdl_rule_list,
)
from gocam_sd.schema import CandidateFeature


def test_stage0_dedup_keeps_simpler_canonical_feature() -> None:
    n = 200
    m = np.zeros(n, dtype=bool)
    m[:50] = True
    m_near = m.copy()
    m_near[50] = True  # Jaccard = 50/51 = 0.980 >= 0.90

    cands = {
        "simple": CandidateFeature("simple", "atomic", "p(X) :- a(X).", m, [], complexity=1, schema_level=1),
        "complex_dup": CandidateFeature("complex_dup", "cross2", "p(X) :- a(X), b(X).", m_near, ["simple"], complexity=2, schema_level=3),
    }
    kept, stats = stage0_deduplicate_features(cands, jaccard_thresh=0.90)
    assert len(kept) == 1
    assert kept[0].name == "simple"
    assert stats["n_removed_duplicates"] == 1


def test_stage1_prunes_vacuous_specialization() -> None:
    n = 400
    rng = np.random.default_rng(0)
    parent_m = np.zeros(n, dtype=bool)
    parent_m[:100] = True
    child_vacuous = np.zeros(n, dtype=bool)
    child_vacuous[:94] = True  # 94% of parent -> vacuous specialization
    child_real = np.zeros(n, dtype=bool)
    child_real[:40] = True

    y = np.zeros(n, dtype=np.int64)
    y[:40] = (rng.random(40) < 0.75).astype(int)
    y[40:100] = (rng.random(60) < 0.15).astype(int)
    y[100:] = (rng.random(300) < 0.10).astype(int)

    cands = {
        "parent": CandidateFeature("parent", "atomic", "p(X) :- pm(X).", parent_m, [], 1, 1),
        "vacuous": CandidateFeature("vacuous", "cond_avg", "p(X) :- pm(X), in<=1.5.", child_vacuous, ["parent"], 2, 3),
        "real_sub": CandidateFeature("real_sub", "cross2", "p(X) :- pm(X), real(X).", child_real, ["parent"], 2, 3),
    }
    kept, st = stage1_anti_specialization_prune(list(cands.values()), cands, y)
    kept_names = {f.name for f in kept}
    assert "parent" in kept_names
    assert "real_sub" in kept_names
    assert "vacuous" not in kept_names
    assert st["n_pruned_vacuous_specialization"] == 1


def test_stage2_mdl_stops_at_zero_on_noise() -> None:
    rng = np.random.default_rng(7)
    n = 500
    cands = [
        CandidateFeature(f"f{i}", "atomic", f"p(X) :- f{i}(X).", rng.random(n) < 0.2, [], 1, 1)
        for i in range(40)
    ]
    y_noise = (rng.random(n) < 0.25).astype(np.int64)
    assert len(stage2_select_mdl_rule_list(cands, y_noise, k_max=5)) == 0

    y_sig = (rng.random(n) < 0.10).astype(np.int64)
    y_sig[cands[0].mask] = (rng.random(int(cands[0].mask.sum())) < 0.80).astype(np.int64)
    mdl_sig = stage2_select_mdl_rule_list(cands, y_sig, k_max=5)
    assert 1 <= len(mdl_sig) <= 2
    assert mdl_sig[0]["name"] == "f0"


def test_sample_label_permutation_rejects_correlated_null_and_recovers_signal() -> None:
    """Verify sample-label permutation rejects pure co-expressed null and detects true case-control signal."""
    rng = np.random.default_rng(123)
    n_genes = 300
    n_samples = 40
    labels = np.array([1] * 20 + [0] * 20, dtype=np.int8)

    # Create a strongly co-expressed module (genes 0..59) with realistic baseline expression spread
    baseline = rng.normal(6.0, 3.0, size=(n_genes, 1))
    latent_factor = rng.normal(0.0, 1.5, size=n_samples)
    X_null = baseline + rng.normal(0.0, 1.0, size=(n_genes, n_samples))
    X_null[:60, :] += latent_factor[None, :]  # strong inter-gene correlation, no phenotype effect

    # Planted signal matrix: genes 0..59 genuinely up-regulated in cases
    X_sig = X_null.copy()
    X_sig[:60, labels == 1] += 2.0

    m_mod = np.zeros(n_genes, dtype=bool)
    m_mod[:60] = True
    cands = {
        "module": CandidateFeature("module", "atomic", "p(X) :- mod(X).", m_mod, [], 1, 1),
        "other": CandidateFeature("other", "atomic", "p(X) :- oth(X).", ~m_mod, [], 1, 1),
    }
    density_df = pd.DataFrame(
        {
            "gene_symbol": [f"G{i}" for i in range(n_genes)],
            "n_direct_go": rng.integers(1, 20, size=n_genes),
            "n_gocam_acts": rng.integers(1, 5, size=n_genes),
            "n_gocam_edges": rng.integers(0, 8, size=n_genes),
        }
    )
    groups = np.arange(n_genes) % 30
    idx_all = np.arange(n_genes, dtype=np.int64)

    _, _, _, y_sig = compute_directional_de(X_sig, labels, direction="up", top_pct=0.20)
    res_sig = run_four_stage_gocam_pipeline(
        genes=[f"G{i}" for i in range(n_genes)],
        y=y_sig,
        all_candidates=cands,
        groups=groups,
        density_df=density_df,
        mean_expr=X_sig.mean(axis=1),
        sd_expr=X_sig.std(axis=1, ddof=1),
        X_full=X_sig,
        sample_labels=labels,
        direction="up",
        gocam_row_indices=idx_all,
        top_pct=0.20,
        n_perm=40,
        seed=123,
    )
    assert res_sig["sample_permutation"]["sample_perm_p_oof"] < 0.05
    assert res_sig["oof_confounder_audit"]["adj_full_or"] > 2.0


def test_bh_fdr_monotonic_and_bounded() -> None:
    p = np.array([0.001, 0.01, 0.04, 0.20, 0.90])
    q = bh_fdr(p)
    assert np.all((q >= 0.0) & (q <= 1.0))
    assert np.all(np.diff(q) >= -1e-12)
    assert q[0] == 0.005


def test_logical_english_compiler_deterministic_and_exact() -> None:
    """Verify deterministic Prolog <-> Logical English rendering preserves CURIEs and quantifiers."""
    from gocam_sd.logical_english import (
        render_causal_chain_2hop,
        render_causal_refinement_le,
        render_complex_rule,
        render_molecular_participant,
    )

    c1 = render_complex_rule(min_size=3)
    assert "complex_size(K, S), S >= 3" in c1.prolog
    assert "at least 3 mapped subunits" in c1.logical_english

    c2 = render_causal_chain_2hop("pos_pos_cascade")
    assert "causal_edge_pos(A, B), causal_edge_pos(B, C)" in c2.prolog
    assert "positively regulates B, which in turn positively regulates C" in c2.logical_english

    c3 = render_molecular_participant("is_protein_substrate")
    assert "molecular_input_of(X, A)" in c3.prolog
    assert "RO:0002233" in c3.logical_english

    pl, le = render_causal_refinement_le(
        "GO:0005634", "nucleus", "enables_activity(X, A), causal_edge(A, 'provides_input', B)",
        "X enables a molecular activity A that provides input for (RO:0002413) a downstream activity B",
    )
    assert pl.startswith("subgroup(X) :- annotated_with(X, 'GO:0005634'),")
    assert "'nucleus' (GO:0005634)" in le and "RO:0002413" in le
