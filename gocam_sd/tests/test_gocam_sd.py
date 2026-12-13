"""Unit tests for the self-contained gocam_sd 4-stage pruning and confounder-audit pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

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
        "simple": CandidateFeature("simple", "atomic", "p(X) :- a(X).", m, [], complexity=1),
        "complex_dup": CandidateFeature("complex_dup", "cross2", "p(X) :- a(X), b(X).", m_near, ["simple"], complexity=2),
    }
    kept, stats = stage0_deduplicate_features(cands, jaccard_thresh=0.90)
    assert len(kept) == 1
    assert kept[0].name == "simple"
    assert stats["n_removed_duplicates"] == 1


def test_stage1_prunes_vacuous_specialization_like_p53_in_le_1_5() -> None:
    """A specialization covering 94% of its parent with marginal lift must be pruned automatically."""
    n = 400
    rng = np.random.default_rng(0)
    parent_m = np.zeros(n, dtype=bool)
    parent_m[:100] = True
    child_vacuous = np.zeros(n, dtype=bool)
    child_vacuous[:94] = True  # 94% of parent (like P53 in<=1.5 covering 93.7% of PM!)
    child_real = np.zeros(n, dtype=bool)
    child_real[:40] = True     # Genuine strong sub-cohort inside parent

    y = np.zeros(n, dtype=np.int64)
    y[:40] = (rng.random(40) < 0.75).astype(int)
    y[40:100] = (rng.random(60) < 0.15).astype(int)
    y[100:] = (rng.random(300) < 0.10).astype(int)

    cands = {
        "parent": CandidateFeature("parent", "atomic", "p(X) :- pm(X).", parent_m, [], 1),
        "vacuous": CandidateFeature("vacuous", "cond_avg", "p(X) :- pm(X), in<=1.5.", child_vacuous, ["parent"], 2),
        "real_sub": CandidateFeature("real_sub", "cross2", "p(X) :- pm(X), real(X).", child_real, ["parent"], 2),
    }
    kept, st = stage1_anti_specialization_prune(list(cands.values()), cands, y)
    kept_names = {f.name for f in kept}
    assert "parent" in kept_names
    assert "real_sub" in kept_names
    assert "vacuous" not in kept_names
    assert st["n_pruned_vacuous_specialization"] == 1


def test_stage2_mdl_returns_zero_rules_on_pure_noise_and_finds_true_signal() -> None:
    rng = np.random.default_rng(7)
    n = 500
    cands = []
    for i in range(40):
        m = rng.random(n) < 0.2
        cands.append(CandidateFeature(f"f{i}", "atomic", f"p(X) :- f{i}(X).", m, [], 1))

    # Pure random noise -> MDL must stop at 0 rules!
    y_noise = (rng.random(n) < 0.25).astype(np.int64)
    mdl_noise = stage2_select_mdl_rule_list(cands, y_noise, k_max=5)
    assert len(mdl_noise) == 0

    # Planted strong subgroup on f0 -> MDL selects f0 and stops cleanly
    y_sig = (rng.random(n) < 0.10).astype(np.int64)
    y_sig[cands[0].mask] = (rng.random(int(cands[0].mask.sum())) < 0.80).astype(np.int64)
    mdl_sig = stage2_select_mdl_rule_list(cands, y_sig, k_max=5)
    assert 1 <= len(mdl_sig) <= 2
    assert mdl_sig[0]["name"] == "f0"


def test_stage2_dssd_enforces_jaccard_cap_and_full_pipeline_confounder_filter() -> None:
    rng = np.random.default_rng(11)
    n = 400
    # True mechanistic subgroup independent of flat_go and annotation density
    m_true = np.zeros(n, dtype=bool)
    m_true[:80] = True
    m_dup = m_true.copy()
    m_dup[80:85] = True  # Jaccard = 80/85 = 0.94 -> should be blocked by Jaccard cap

    # Confounded rule identical to flat_go
    flat_go = np.zeros(n, dtype=bool)
    flat_go[100:220] = True

    y = (rng.random(n) < 0.12).astype(np.int64)
    y[m_true] = (rng.random(80) < 0.65).astype(np.int64)
    y[flat_go] = (rng.random(120) < 0.55).astype(np.int64)

    cands = {
        "true_mech": CandidateFeature("true_mech", "cross2", "p(X) :- mech(X).", m_true, [], 1),
        "near_dup": CandidateFeature("near_dup", "cross2", "p(X) :- dup(X).", m_dup, [], 1),
        "flat_proxy": CandidateFeature("flat_proxy", "atomic", "p(X) :- flat(X).", flat_go, [], 1),
    }
    dssd_sel = stage2_select_dssd_diverse_set(list(cands.values()), y, k_max=5, max_jaccard=0.70)
    assert len({f.name for f in dssd_sel} & {"true_mech", "near_dup"}) == 1

    density_df = pd.DataFrame(
        {
            "gene_symbol": [f"G{i}" for i in range(n)],
            "n_direct_go": rng.integers(1, 20, size=n),
            "n_gocam_acts": rng.integers(1, 6, size=n),
            "n_gocam_edges": rng.integers(0, 10, size=n),
        }
    )
    groups = np.arange(n) % 40
    res = run_four_stage_gocam_pipeline(
        genes=[f"G{i}" for i in range(n)],
        y=y,
        all_candidates=cands,
        groups=groups,
        density_df=density_df,
        top_flat_go_mask=flat_go,
        n_perm=50,
        seed=11,
    )
    val_names = [r["name"] for r in res["validated_mechanistic_rules"]]
    assert len(set(val_names) & {"true_mech", "near_dup"}) == 1
    assert "flat_proxy" not in val_names  # collinear with top_flat_go_mask -> filtered out!


def test_build_celltype_csd_contrasts_exact_set_logic() -> None:
    """Verify Langohr-style cell-type CSD shared and set-difference masks."""
    from gocam_sd.datasets import ExpressionContrast, build_celltype_csd_contrasts

    genes = [f"G{i:03d}" for i in range(250)]

    def _mk(name: str, de_idx: list[int]) -> ExpressionContrast:
        y = np.zeros(len(genes), dtype=np.int64)
        y[de_idx] = 1
        scores = np.where(y == 1, 4.0, 0.0)
        return ExpressionContrast(
            name=name,
            domain="single_cell_immune",
            description=name,
            df=pd.DataFrame({"gene_symbol": genes, "score": scores, "p_value": [0.01] * len(genes), "y": y}),
            n_pos_samples=8,
            n_neg_samples=8,
            de_method="donor_paired_pseudobulk",
            notes="test",
        )

    sc_contrasts = [
        _mk("sc_ifnb_cd14_monocytes_donor_paired", [0, 1]),
        _mk("sc_ifnb_cd4_t_cells_donor_paired", [0, 2]),
        _mk("sc_ifnb_b_cells_donor_paired", [0, 2]),
        _mk("sc_ifnb_nk_cells_donor_paired", [0, 3]),
    ]
    csd = {c.name: c for c in build_celltype_csd_contrasts(sc_contrasts)}
    assert "csd_ifnb_pan_immune_shared" in csd
    assert "csd_ifnb_myeloid_only" in csd
    assert "csd_ifnb_lymphoid_only" in csd

    shared_pos = set(csd["csd_ifnb_pan_immune_shared"].df.loc[lambda d: d["y"] == 1, "gene_symbol"])
    myeloid_pos = set(csd["csd_ifnb_myeloid_only"].df.loc[lambda d: d["y"] == 1, "gene_symbol"])
    lymph_pos = set(csd["csd_ifnb_lymphoid_only"].df.loc[lambda d: d["y"] == 1, "gene_symbol"])

    assert shared_pos == {"G000"}
    assert myeloid_pos == {"G001"}
    assert lymph_pos == {"G002", "G003"}
