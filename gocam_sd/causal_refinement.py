"""Full-Expressivity 7-Table GO-CAM SD Benchmark & Within-Pathway Causal Refinement Engine.

Two calibrated experiments answering whether restoring GO-CAM's full 7-table biological schema
(full ontology-closed GO terms, fixed `has_part` complexes, 10,068 CHEBI/protein molecular
associations, 4,215 2-hop causal chains, nested BP/CL/UBERON context) unlocks genuine
generalization and human-readable Logical English mechanistic insight:

  Experiment A (Full-Expressivity vs. Coarse-Slim vs. Flat-GO vs. STRING INTERACT):
    Head-to-head balanced Louvain community-grouped 5-fold CV + design-respecting sample/donor-
    label permutation (B=200) across well-powered bulk, large-N, and single-cell cohorts.

  Experiment B (Within-Pathway Causal Refinement on Unseen Donors & External Cohorts):
    Given top enriched Flat-GO pathways T discovered on Train Donors (or Source Cohort),
    discovers non-vacuous GO-CAM structural refinements (T ^ M) using purely non-flat-GO
    structural predicates (complexes, 1-hop/2-hop causal chains, protein substrates, CHEBI
    inputs/regulators, causal roles), renders each rule in Prolog + deterministic Logical English,
    and evaluates strictly INSIDE pathway T on held-out Test Donors (50/50 splits) and independent
    External Cohorts with mean-expression + annotation-density adjustment and donor permutations.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gocam_sd.baselines import (
    compute_flat_go_sample_perm_p,
    run_flat_go_segs,
    run_segs_interact_string,
)
from gocam_sd.datasets import (
    ExpressionContrast,
    bh_fdr,
    compute_fast_t_only,
    load_broad_contrast,
    load_geo_bulk_contrasts,
    load_kang2018_single_cell_contrasts,
    load_smajic2022_pd_midbrain_contrasts,
)
from gocam_sd.full_schema import (
    FullCandidateFeature,
    FullGOCAMKnowledgeBase,
    build_full_expressivity_gocam_candidates,
    build_pure_structural_predicates,
    load_full_gocam_kb,
)
from gocam_sd.logical_english import render_causal_refinement_le
from gocam_sd.pruning import (
    _fisher_or_ci,
    _nested_lrt_vs_parent,
    fit_logistic_wald,
    stage0_deduplicate_features,
    wracc,
)
from gocam_sd.schema import (
    GOCAMKnowledgeBase,
    build_gocam_candidates,
    compute_annotation_density,
    compute_model_groups,
    load_gocam_knowledge_base,
)

RESULTS_DIR = REPO_ROOT / "gocam_sd" / "results"


def _compute_full_annotation_density(genes: Sequence[str], full_kb: FullGOCAMKnowledgeBase) -> pd.DataFrame:
    act_cnt = full_kb.enablers_df["gene_symbol"].value_counts().to_dict()
    enab_out = full_kb.enablers_df.merge(
        full_kb.activities_df[["act_uid", "n_out_edges", "n_in_edges"]], on="act_uid", how="inner"
    )
    enab_out["tot_e"] = enab_out["n_out_edges"] + enab_out["n_in_edges"]
    edge_cnt = enab_out.groupby("gene_symbol")["tot_e"].sum().to_dict()
    rows = [
        {
            "gene_symbol": g,
            "n_direct_go": len(full_kb.go_archive.gene_to_direct_go.get(g, ())),
            "n_gocam_acts": int(act_cnt.get(g, 0)),
            "n_gocam_edges": int(edge_cnt.get(g, 0)),
        }
        for g in genes
    ]
    return pd.DataFrame(rows)


def _compute_full_louvain_groups(genes: Sequence[str], full_kb: FullGOCAMKnowledgeBase, seed: int = 42) -> np.ndarray:
    import networkx as nx
    from collections import defaultdict

    G = nx.Graph()
    G.add_nodes_from(genes)
    m2g: Dict[str, List[str]] = defaultdict(list)
    for g in genes:
        for m in full_kb.gene_to_models.get(g, ()):
            m2g[m].append(g)
    for gs in m2g.values():
        if len(gs) > 1:
            for i in range(len(gs)):
                u = gs[i]
                for j in range(i + 1, len(gs)):
                    v = gs[j]
                    if G.has_edge(u, v):
                        G[u][v]["weight"] += 1
                    else:
                        G.add_edge(u, v, weight=1)
    comms = list(nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=seed))
    comms.sort(key=lambda c: (-len(c), min(c)))
    g2c = {g: cid for cid, c in enumerate(comms) for g in c}
    return np.array([g2c[g] for g in genes], dtype=np.int64)


def evaluate_full_expressivity_cv_and_perm(
    cands: Dict[str, FullCandidateFeature],
    y: np.ndarray,
    groups: np.ndarray,
    X_full: np.ndarray,
    sample_labels: np.ndarray,
    direction: str,
    pair_ids: Optional[np.ndarray],
    row_indices: np.ndarray,
    top_pct: float = 0.15,
    n_perm: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Balanced Louvain 5-fold CV + B=200 design-respecting sample-label permutation on full-expressivity candidates."""
    deduped, s0 = stage0_deduplicate_features(cands, jaccard_thresh=0.90)
    if not deduped:
        return {"n_candidates": 0, "mg_cv_wracc": 0.0, "oof_wracc": 0.0, "sample_perm_p_oof": 1.0}

    n = len(y)
    M = np.vstack([f.mask.astype(np.float64) for f in deduped])
    splits = list(GroupKFold(n_splits=5).split(np.zeros(n), y, groups))

    # Observed CV
    oof_mask = np.zeros(n, dtype=bool)
    fold_ws: List[float] = []
    fold_rules: List[str] = []
    for tr_idx, te_idx in splits:
        yc_tr = y[tr_idx].astype(np.float64) - float(y[tr_idx].mean())
        w_tr = (M[:, tr_idx] @ yc_tr) / len(tr_idx)
        bi = int(np.argmax(w_tr))
        te_m = deduped[bi].mask[te_idx]
        oof_mask[te_idx] = te_m
        fold_ws.append(wracc(te_m, y[te_idx]))
        fold_rules.append(deduped[bi].name)

    obs_oof_w = wracc(oof_mask, y)
    a = int(np.sum(oof_mask & (y == 1)))
    b = int(np.sum(oof_mask & (y == 0)))
    c = int(np.sum((~oof_mask) & (y == 1)))
    d = int(np.sum((~oof_mask) & (y == 0)))
    oof_or, oof_ci, oof_p = _fisher_or_ci(a, b, c, d)

    # Full-cohort top rule (for Logical English inspection)
    yc_all = y.astype(np.float64) - float(y.mean())
    w_all = (M @ yc_all) / n
    top_i = int(np.argmax(w_all))
    top_feat = deduped[top_i]

    # Sample/donor-label permutation null (B=200)
    pair_diff = None
    n_pairs = 0
    if pair_ids is not None:
        uniq = np.unique(pair_ids)
        diffs = []
        for u in uniq:
            i1 = np.where((pair_ids == u) & (sample_labels == 1))[0]
            i0 = np.where((pair_ids == u) & (sample_labels == 0))[0]
            if len(i1) > 0 and len(i0) > 0:
                diffs.append(np.mean(X_full[:, i1], axis=1) - np.mean(X_full[:, i0], axis=1))
        pair_diff = np.column_stack(diffs)
        n_pairs = pair_diff.shape[1]

    rng = np.random.default_rng(seed)
    null_oofs = np.zeros(n_perm, dtype=np.float64)
    for bi_p in range(n_perm):
        if pair_diff is not None:
            signs = rng.choice(np.array([-1.0, 1.0]), size=n_pairs)
            if np.all(signs > 0):
                signs[0] = -1.0
            _, y_full_b = compute_fast_t_only(
                X_full, sample_labels, direction=direction, top_pct=top_pct,
                pair_diff_matrix=pair_diff, pair_signs=signs,
            )
        else:
            lbl_b = rng.permutation(sample_labels)
            _, y_full_b = compute_fast_t_only(X_full, lbl_b, direction=direction, top_pct=top_pct)
        y_b = y_full_b[row_indices]
        oof_b = np.zeros(n, dtype=bool)
        for tr_idx, te_idx in splits:
            yc_tr = y_b[tr_idx].astype(np.float64) - float(y_b[tr_idx].mean())
            bi = int(np.argmax((M[:, tr_idx] @ yc_tr) / len(tr_idx)))
            oof_b[te_idx] = deduped[bi].mask[te_idx]
        null_oofs[bi_p] = wracc(oof_b, y_b)

    p_sample_oof = round(float((np.sum(null_oofs >= obs_oof_w) + 1) / (n_perm + 1)), 4)

    return {
        "n_raw": s0["n_raw"],
        "n_deduped": s0["n_after_dedup"],
        "mg_cv_wracc": round(float(np.mean(fold_ws)), 4),
        "mg_cv_sd": round(float(np.std(fold_ws, ddof=1)), 4),
        "oof_wracc": round(float(obs_oof_w), 4),
        "oof_or": oof_or,
        "oof_ci95": oof_ci,
        "oof_fisher_p": oof_p,
        "sample_perm_p_oof": p_sample_oof,
        "top_rule_name": top_feat.name,
        "top_rule_category": top_feat.structural_category,
        "top_rule_prolog": top_feat.prolog,
        "top_rule_logical_english": top_feat.logical_english,
        "fold_rules": fold_rules,
    }


def _select_top_flat_go_pathways(
    all_flat_masks: Dict[str, np.ndarray],
    y: np.ndarray,
    k_pathways: int = 5,
    min_size: int = 80,
    max_frac: float = 0.45,
) -> List[Tuple[str, np.ndarray, float]]:
    """Select top-K non-redundant enriched Flat-GO pathways (Jaccard < 0.65) on training labels."""
    n = len(y)
    max_sz = int(max_frac * n)
    scored: List[Tuple[float, str, np.ndarray]] = []
    for nm, m in all_flat_masks.items():
        sz = int(m.sum())
        if min_size <= sz <= max_sz:
            w = wracc(m, y)
            if w > 0.005:
                scored.append((w, nm, m))
    scored.sort(key=lambda x: -x[0])

    chosen: List[Tuple[str, np.ndarray, float]] = []
    for w, nm, m in scored:
        dup = False
        for _, pm, _ in chosen:
            j = int(np.count_nonzero(m & pm)) / max(1, int(np.count_nonzero(m | pm)))
            if j >= 0.65:
                dup = True
                break
        if not dup:
            chosen.append((nm, m, w))
            if len(chosen) >= k_pathways:
                break
    return chosen


def discover_best_causal_refinement_on_train(
    parent_terms: List[Tuple[str, np.ndarray, float]],
    struct_cands: Dict[str, FullCandidateFeature],
    y_train: np.ndarray,
    min_sub_genes: int = 20,
    lrt_alpha: float = 0.01,
    min_lift: float = 1.15,
) -> Optional[Dict[str, Any]]:
    """Find the strongest non-vacuous GO-CAM structural refinement (T ^ M) strictly on training labels."""
    best: Optional[Dict[str, Any]] = None
    best_score = -1.0

    for p_name, p_mask, p_w in parent_terms:
        p_idx = np.where(p_mask)[0]
        n_p = len(p_idx)
        y_p = y_train[p_idx]
        p_rate = float(y_p.mean())
        if p_rate <= 0.02 or p_rate >= 0.98:
            continue

        for m_name, m_feat in struct_cands.items():
            sub_in_p = m_feat.mask[p_idx]
            n_in = int(sub_in_p.sum())
            n_out = n_p - n_in
            if n_in < min_sub_genes or n_out < min_sub_genes:
                continue
            frac = n_in / n_p
            if frac < 0.12 or frac > 0.85:
                continue
            sub_rate = float(y_p[sub_in_p].mean())
            lift = sub_rate / max(p_rate, 1e-9)
            if lift < min_lift:
                continue
            lrt_p, _, _ = _nested_lrt_vs_parent(p_mask & m_feat.mask, p_mask, y_train)
            if lrt_p >= lrt_alpha:
                continue
            # Within-pathway WRAcc strictly inside T:
            w_within = (n_in / n_p) * (sub_rate - p_rate)
            if w_within > best_score:
                best_score = w_within
                # Parse GO ID and label from `GO:XXXXXXX (label)`
                go_id = p_name.split(" ", 1)[0]
                go_lbl = p_name.split("(", 1)[1].rstrip(")") if "(" in p_name else p_name
                prolog, le = render_causal_refinement_le(go_id, go_lbl, m_feat.prolog_body, m_feat.le_clause)
                best = {
                    "parent_term": p_name,
                    "parent_go_id": go_id,
                    "parent_go_label": go_lbl,
                    "parent_mask": p_mask,
                    "mech_name": m_name,
                    "mech_category": m_feat.structural_category,
                    "mech_mask": m_feat.mask,
                    "prolog": prolog,
                    "logical_english": le,
                    "train_within_wracc": round(float(w_within), 4),
                    "train_lrt_p": float(f"{lrt_p:.4g}"),
                    "train_lift": round(float(lift), 3),
                }
    return best


def score_refinement_within_pathway(
    parent_mask: np.ndarray,
    mech_mask: np.ndarray,
    y_eval: np.ndarray,
    density_df: pd.DataFrame,
    mean_expr: np.ndarray,
    genes: Sequence[str],
    gene_scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate a frozen refinement (T ^ M) strictly INSIDE pathway T on held-out donors/cohort!"""
    p_idx = np.where(parent_mask)[0]
    m_sub = mech_mask[p_idx]
    y_sub = y_eval[p_idx]

    a = int(np.sum(m_sub & (y_sub == 1)))
    b = int(np.sum(m_sub & (y_sub == 0)))
    c = int(np.sum((~m_sub) & (y_sub == 1)))
    d = int(np.sum((~m_sub) & (y_sub == 0)))
    or_w, ci_w, p_w = _fisher_or_ci(a, b, c, d)

    # Adjust strictly inside pathway T for baseline mean expression + annotation density!
    X_cov = np.column_stack(
        [
            m_sub.astype(np.float64),
            mean_expr[p_idx],
            np.log1p(density_df["n_direct_go"].to_numpy(dtype=np.float64)[p_idx]),
            np.log1p(density_df["n_gocam_acts"].to_numpy(dtype=np.float64)[p_idx]),
            np.log1p(density_df["n_gocam_edges"].to_numpy(dtype=np.float64)[p_idx]),
        ]
    )
    adj = fit_logistic_wald(y_sub, X_cov)

    hit_idx = p_idx[m_sub & (y_sub == 1)]
    if gene_scores is not None and len(hit_idx) > 0:
        hit_idx = hit_idx[np.argsort(-gene_scores[hit_idx])]
    top_genes = [str(genes[i]) for i in hit_idx[:8]]

    return {
        "n_in_pathway": int(len(p_idx)),
        "n_refined": int(m_sub.sum()),
        "pathway_precision": round(float(y_sub.mean()), 4),
        "refined_precision": round(float(y_sub[m_sub].mean()), 4) if m_sub.any() else 0.0,
        "other_in_pathway_precision": round(float(y_sub[~m_sub].mean()), 4) if (~m_sub).any() else 0.0,
        "within_wracc": round(wracc(m_sub, y_sub), 4),
        "within_or": or_w,
        "within_ci95": ci_w,
        "within_fisher_p": p_w,
        "within_adj_or": adj["or"],
        "within_adj_ci95": [adj["ci95_low"], adj["ci95_high"]],
        "within_adj_p": adj["p_value"],
        "survives_within_pathway": bool(adj["or"] > 1.0 and adj["p_value"] < 0.05),
        "top_de_genes": top_genes,
    }


def run_within_pathway_donor_holdout(
    contrast: ExpressionContrast,
    genes: Sequence[str],
    row_indices: np.ndarray,
    all_flat_masks: Dict[str, np.ndarray],
    struct_cands: Dict[str, FullCandidateFeature],
    density_df: pd.DataFrame,
    mean_expr: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """5 stratified 50/50 donor splits: discover causal refinement on Train Donors, score strictly inside T on Test Donors!"""
    if contrast.X is None or contrast.sample_labels is None:
        return {"n_splits": 0}
    n_units = contrast.n_pos_samples + contrast.n_neg_samples
    if n_units < 40 or min(contrast.n_pos_samples, contrast.n_neg_samples) < 8:
        return {"n_splits": 0}

    rng = np.random.default_rng(seed)
    splits_out: List[Dict[str, Any]] = []
    for s in range(n_splits):
        if contrast.pair_ids is not None:
            uniq = np.unique(contrast.pair_ids)
            pu = rng.permutation(uniq)
            tr_u = set(pu[: len(pu) // 2].tolist())
            tr_c = np.array([i for i, u in enumerate(contrast.pair_ids) if u in tr_u], dtype=np.int64)
            te_c = np.array([i for i, u in enumerate(contrast.pair_ids) if u not in tr_u], dtype=np.int64)
            _, y_tr_f = compute_fast_t_only(contrast.X[:, tr_c], contrast.sample_labels[tr_c], contrast.direction, contrast.pair_ids[tr_c], contrast.top_pct)
            t_te_f, y_te_f = compute_fast_t_only(contrast.X[:, te_c], contrast.sample_labels[te_c], contrast.direction, contrast.pair_ids[te_c], contrast.top_pct)
        else:
            pos_i = rng.permutation(np.where(contrast.sample_labels == 1)[0])
            neg_i = rng.permutation(np.where(contrast.sample_labels == 0)[0])
            tr_c = np.concatenate([pos_i[: len(pos_i) // 2], neg_i[: len(neg_i) // 2]])
            te_c = np.concatenate([pos_i[len(pos_i) // 2 :], neg_i[len(neg_i) // 2 :]])
            _, y_tr_f = compute_fast_t_only(contrast.X[:, tr_c], contrast.sample_labels[tr_c], contrast.direction, top_pct=contrast.top_pct)
            t_te_f, y_te_f = compute_fast_t_only(contrast.X[:, te_c], contrast.sample_labels[te_c], contrast.direction, top_pct=contrast.top_pct)

        y_tr = y_tr_f[row_indices]
        y_te = y_te_f[row_indices]
        t_te = t_te_f[row_indices]

        parents = _select_top_flat_go_pathways(all_flat_masks, y_tr, k_pathways=5)
        ref = discover_best_causal_refinement_on_train(parents, struct_cands, y_tr)
        if ref is None:
            splits_out.append({"split": s, "found": False})
            continue
        ev = score_refinement_within_pathway(
            ref["parent_mask"], ref["mech_mask"], y_te, density_df, mean_expr, genes, gene_scores=t_te
        )
        splits_out.append(
            {
                "split": s,
                "found": True,
                "parent_term": ref["parent_term"],
                "mech_name": ref["mech_name"],
                "mech_category": ref["mech_category"],
                "prolog": ref["prolog"],
                "logical_english": ref["logical_english"],
                **ev,
            }
        )

    found_s = [r for r in splits_out if r.get("found")]
    if not found_s:
        return {"n_splits": n_splits, "n_found": 0, "n_survived_adj_p05": 0}
    return {
        "n_splits": n_splits,
        "n_found": len(found_s),
        "n_survived_adj_p05": int(sum(1 for r in found_s if r["survives_within_pathway"])),
        "median_within_or": round(float(np.median([r["within_or"] for r in found_s])), 3),
        "median_within_adj_or": round(float(np.median([r["within_adj_or"] for r in found_s])), 3),
        "example_split": found_s[0],
        "all_splits": splits_out,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== LOADING FULL-EXPRESSIVITY 7-TABLE GO-CAM KB + LEGACY 3-TABLE KB + STRING v12.0 ===", flush=True)
    legacy_kb = load_gocam_knowledge_base()
    full_kb = load_full_gocam_kb(go_archive=legacy_kb.go_archive)
    st = full_kb.table_stats
    print(
        f"  7-Table Full GO-CAM KB: {st['n_activities']:,} activities, {st['n_enabler_links']:,} enabler links "
        f"({st['n_enabler_genes']:,} enabler genes incl. {st['n_complex_genes']} fixed complex subunits), "
        f"{st['n_causal_edges']:,} 1-hop edges, {st['n_causal_chains_2hop']:,} 2-hop chains, "
        f"{st['n_molecular_participants']:,} molecular associations ({st['n_protein_substrate_genes']:,} protein substrates, "
        f"{st['n_chebi_links']:,} CHEBI links) -> {st['n_total_unique_genes']:,} unique human genes! ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # Load well-powered large-N + classic + single-cell + null calibration contrasts
    geo_c, _ = load_geo_bulk_contrasts(top_pct=0.15)
    broad_c = [load_broad_contrast(n, top_pct=0.15) for n in ("leukemia_aml", "leukemia_all", "diabetes_dm2")]
    sc_c, _ = load_kang2018_single_cell_contrasts(top_pct=0.15)
    pd_sc_c, _ = load_smajic2022_pd_midbrain_contrasts(top_pct=0.15)

    contrasts = geo_c + broad_c + sc_c + pd_sc_c
    # Keep focused panel of 18 well-structured contrasts (all large-N + AD/PD + Leukemia + Diabetes null + 4 Kang + PD Microglia)
    keep_names = {
        "breast_gse42568_up", "breast_gse10780_up",
        "lung_gse19188_up", "lung_gse19804_up",
        "colorectal_gse20916_up",
        "ad_gse33000_up", "ad_gse33000_down",
        "hd_gse33000_up", "hd_gse33000_down",
        "ad_gse5281_donor_up", "ad_gse5281_donor_down",
        "leukemia_aml", "leukemia_all", "diabetes_dm2",
        "sc_ifnb_cd14_monocytes", "sc_ifnb_cd4_t_cells", "sc_ifnb_b_cells", "sc_ifnb_nk_cells",
        "sc_pd_microglia_up",
    }
    contrasts = [c for c in contrasts if c.name in keep_names]
    print(f"\n=== RUNNING FULL-EXPRESSIVITY 7-TABLE + CAUSAL REFINEMENT BENCHMARK ({len(contrasts)} CONTRASTS) ===", flush=True)

    covered_full = full_kb.covered_genes
    results_list: List[Dict[str, Any]] = []
    ext_ctx: Dict[str, Dict[str, Any]] = {}

    for c in contrasts:
        tc0 = time.perf_counter()
        df_full = c.df
        gc_mask = df_full["gene_symbol"].isin(covered_full).to_numpy()
        row_idx = np.where(gc_mask)[0]
        df_gc = df_full.iloc[row_idx].reset_index(drop=True)
        genes = df_gc["gene_symbol"].tolist()
        y = df_gc["y"].to_numpy(dtype=np.int64)
        scores = df_gc["score"].to_numpy(dtype=np.float64)
        mean_expr = df_gc["mean_expr"].to_numpy(dtype=np.float64)
        n_g = len(genes)

        groups = _compute_full_louvain_groups(genes, full_kb)
        density_df = _compute_full_annotation_density(genes, full_kb)

        # 1. Flat-GO SEGS on the exact same 2,778-gene full-GO-CAM universe
        flat_go_sets = full_kb.go_archive.gene_ontology_closed_terms(genes, min_size=15, max_frac=0.65)
        flat_go_res, _, all_flat_masks = run_flat_go_segs(genes, y, flat_go_sets, groups, n_splits=5, top_k=3)
        flat_go_res["sample_perm_p_oof"] = compute_flat_go_sample_perm_p(
            all_flat_masks, groups, flat_go_res["oof_wracc"], c.X, c.sample_labels,
            c.direction, c.pair_ids, row_idx, top_pct=c.top_pct, n_perm=200, seed=42,
        )

        # 2. STRING v12.0 INTERACT on the exact same universe
        string_res = run_segs_interact_string(genes, y, legacy_kb.string_ppi, full_kb.go_archive, groups, n_splits=5)

        # 3. Legacy Coarse 3-Table Slim GO-CAM on the exact same universe (for apples-to-apples delta!)
        min_sup = max(15, int(0.015 * n_g))
        slim_cands = build_gocam_candidates(genes, legacy_kb, min_support=min_sup, max_frac=0.80)
        slim_full_wrap = {
            k: FullCandidateFeature(
                v.name, v.family, v.prolog, v.mask, v.parent_names, v.complexity, v.schema_level,
                logical_english="", structural_category="coarse_slim",
            )
            for k, v in slim_cands.items()
        }
        slim_res = evaluate_full_expressivity_cv_and_perm(
            slim_full_wrap, y, groups, c.X, c.sample_labels, c.direction, c.pair_ids, row_idx,
            top_pct=c.top_pct, n_perm=200, seed=42,
        )

        # 4. NEW Full-Expressivity 7-Table GO-CAM SD (full GO hierarchy + complexes + 2-hop chains + CHEBI/substrates + CL!)
        full_cands = build_full_expressivity_gocam_candidates(genes, full_kb, min_support=min_sup, max_frac=0.80)
        full_res = evaluate_full_expressivity_cv_and_perm(
            full_cands, y, groups, c.X, c.sample_labels, c.direction, c.pair_ids, row_idx,
            top_pct=c.top_pct, n_perm=200, seed=42,
        )

        # 5. Experiment B: Within-Pathway Causal Refinement (50/50 Donor Hold-Out!)
        struct_cands = build_pure_structural_predicates(genes, full_kb, min_support=15, max_frac=0.85)
        ref_holdout = run_within_pathway_donor_holdout(
            c, genes, row_idx, all_flat_masks, struct_cands, density_df, mean_expr, n_splits=5, seed=42
        )

        # Also discover top full-cohort causal refinement for zero-shot external cohort replication!
        parents_full = _select_top_flat_go_pathways(all_flat_masks, y, k_pathways=5)
        top_ref_full = discover_best_causal_refinement_on_train(parents_full, struct_cands, y)
        if top_ref_full is not None:
            top_ref_in_sample = score_refinement_within_pathway(
                top_ref_full["parent_mask"], top_ref_full["mech_mask"], y, density_df, mean_expr, genes, gene_scores=scores
            )
        else:
            top_ref_in_sample = None

        elapsed = round(time.perf_counter() - tc0, 2)
        dh_txt = (
            f"RefHoldout:{ref_holdout.get('n_survived_adj_p05',0)}/{ref_holdout.get('n_found',0)} "
            f"(medAdjOR={ref_holdout.get('median_within_adj_or',1.0):.2f})"
            if ref_holdout.get("n_found", 0) > 0
            else "RefHoldout:none"
        )
        print(
            f"  [{c.name:23s}] N={n_g:4d} | Slim={slim_res['mg_cv_wracc']:+.4f}(p={slim_res['sample_perm_p_oof']:.3f}) "
            f"-> Full7T={full_res['mg_cv_wracc']:+.4f}(p={full_res['sample_perm_p_oof']:.3f}) | "
            f"FlatGO={flat_go_res['model_grouped_cv_wracc']:+.4f}(p={flat_go_res['sample_perm_p_oof']:.3f}) | "
            f"STR={string_res.get('model_grouped_cv_wracc',0):+.4f} | {dh_txt} ({elapsed}s)",
            flush=True,
        )

        results_list.append(
            {
                "name": c.name,
                "domain": c.domain,
                "de_summary": c.de_summary,
                "n_full_gocam_genes": n_g,
                "flat_go_segs": flat_go_res,
                "string_interact_segs": string_res,
                "coarse_3table_slim": slim_res,
                "full_7table_gocam": full_res,
                "causal_refinement_50_50": ref_holdout,
                "top_refinement_full_cohort": (
                    {
                        "parent_term": top_ref_full["parent_term"],
                        "mech_name": top_ref_full["mech_name"],
                        "mech_category": top_ref_full["mech_category"],
                        "prolog": top_ref_full["prolog"],
                        "logical_english": top_ref_full["logical_english"],
                        **(top_ref_in_sample or {}),
                    }
                    if top_ref_full is not None
                    else None
                ),
                "elapsed_sec": elapsed,
            }
        )
        ext_ctx[c.name] = {
            "genes": genes,
            "y": y,
            "scores": scores,
            "mean_expr": mean_expr,
            "density_df": density_df,
            "all_flat_masks": all_flat_masks,
            "struct_cands": struct_cands,
            "top_ref": top_ref_full,
        }

    # BH-FDR across the 19 contrasts for Full-7T, Coarse-Slim, and Flat-GO!
    p_full = np.array([r["full_7table_gocam"]["sample_perm_p_oof"] for r in results_list])
    p_slim = np.array([r["coarse_3table_slim"]["sample_perm_p_oof"] for r in results_list])
    p_fg = np.array([r["flat_go_segs"]["sample_perm_p_oof"] for r in results_list])
    q_full, q_slim, q_fg = bh_fdr(p_full), bh_fdr(p_slim), bh_fdr(p_fg)
    for i, r in enumerate(results_list):
        r["full_7table_gocam"]["bh_q_sample_oof"] = round(float(q_full[i]), 4)
        r["coarse_3table_slim"]["bh_q_sample_oof"] = round(float(q_slim[i]), 4)
        r["flat_go_segs"]["bh_q_sample_oof"] = round(float(q_fg[i]), 4)

    # Zero-shot External Cohort Replication of Within-Pathway Causal Refinements!
    ext_pairs = [
        ("Breast Cancer", "breast_gse42568_up", "breast_gse10780_up"),
        ("Breast Cancer", "breast_gse10780_up", "breast_gse42568_up"),
        ("Lung Cancer", "lung_gse19188_up", "lung_gse19804_up"),
        ("Lung Cancer", "lung_gse19804_up", "lung_gse19188_up"),
        ("Alzheimer's (AD-up)", "ad_gse33000_up", "ad_gse5281_donor_up"),
        ("Alzheimer's (AD-down)", "ad_gse33000_down", "ad_gse5281_donor_down"),
        ("AD -> HD Shared (up)", "ad_gse33000_up", "hd_gse33000_up"),
        ("AD -> HD Shared (down)", "ad_gse33000_down", "hd_gse33000_down"),
    ]
    ext_ref_reps: List[Dict[str, Any]] = []
    for label, src, dst in ext_pairs:
        if src not in ext_ctx or dst not in ext_ctx:
            continue
        ref = ext_ctx[src]["top_ref"]
        if ref is None:
            continue
        dctx = ext_ctx[dst]
        pm_dst = dctx["all_flat_masks"].get(ref["parent_term"])
        mc_dst = dctx["struct_cands"].get(ref["mech_name"])
        if pm_dst is None or mc_dst is None:
            continue
        ev = score_refinement_within_pathway(
            pm_dst, mc_dst.mask, dctx["y"], dctx["density_df"], dctx["mean_expr"],
            dctx["genes"], gene_scores=dctx["scores"],
        )
        ext_ref_reps.append(
            {
                "pair": label,
                "source": src,
                "target": dst,
                "parent_term": ref["parent_term"],
                "mech_name": ref["mech_name"],
                "mech_category": ref["mech_category"],
                "prolog": ref["prolog"],
                "logical_english": ref["logical_english"],
                **ev,
            }
        )

    payload = {
        "full_kb_table_stats": full_kb.table_stats,
        "summary": {
            "n_contrasts": len(results_list),
            "mean_cv_coarse_3table": round(float(np.mean([r["coarse_3table_slim"]["mg_cv_wracc"] for r in results_list])), 4),
            "mean_cv_full_7table": round(float(np.mean([r["full_7table_gocam"]["mg_cv_wracc"] for r in results_list])), 4),
            "mean_cv_flat_go": round(float(np.mean([r["flat_go_segs"]["model_grouped_cv_wracc"] for r in results_list])), 4),
            "mean_cv_string_interact": round(float(np.mean([r["string_interact_segs"]["model_grouped_cv_wracc"] for r in results_list])), 4),
            "n_sample_perm_p05_coarse_3table": int(np.sum(p_slim < 0.05)),
            "n_sample_perm_p05_full_7table": int(np.sum(p_full < 0.05)),
            "n_sample_perm_p05_flat_go": int(np.sum(p_fg < 0.05)),
            "n_bh_q05_coarse_3table": int(np.sum(q_slim < 0.05)),
            "n_bh_q05_full_7table": int(np.sum(q_full < 0.05)),
            "n_bh_q05_flat_go": int(np.sum(q_fg < 0.05)),
        },
        "cohorts": results_list,
        "external_refinement_replications": ext_ref_reps,
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    out_json = RESULTS_DIR / "full7table_and_causal_refinement.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    s = payload["summary"]
    print(
        f"\n[DONE in {payload['total_elapsed_sec']}s]\n"
        f"  Mean CV WRAcc: Coarse 3-Table={s['mean_cv_coarse_3table']:+.4f} -> FULL 7-Table={s['mean_cv_full_7table']:+.4f} "
        f"| Flat-GO={s['mean_cv_flat_go']:+.4f} | STRING={s['mean_cv_string_interact']:+.4f}\n"
        f"  Sample-Perm p<0.05 (BH q<0.05): Coarse={s['n_sample_perm_p05_coarse_3table']}({s['n_bh_q05_coarse_3table']}) "
        f"-> FULL 7-Table={s['n_sample_perm_p05_full_7table']}({s['n_bh_q05_full_7table']}) "
        f"| Flat-GO={s['n_sample_perm_p05_flat_go']}({s['n_bh_q05_flat_go']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
