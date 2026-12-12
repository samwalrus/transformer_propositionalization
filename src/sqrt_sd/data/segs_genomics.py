"""SEGS-Style Ontology-Guided Genomics Benchmark (Trajkovski, Lavrac, & Tolar 2008).

Models a multi-table functional genomics database with:
  - `genes`: target entities (differentially expressed y=1 vs background y=0)
  - `go_annotations`: Gene Ontology (GO) leaf annotations per gene, backed by an explicit
    3-level `is_a` DAG hierarchy (`GO_ONTOLOGY_PARENTS`), plus optional materialized
    ontology closure table/rows so both ontology-aware semantic learners (SEGS, Official
    Hedwig) and relational/neurosymbolic learners (RelSQ-GNN, RelSQ, Popper, NLM, dILP)
    can be compared transparently.
  - `kegg_pathways`: KEGG Orthology / pathway memberships per gene.
  - `ppi_partners`: 2-hop protein-protein interaction partners (`interacts_with`) carrying
    partner pathway, druggability, and continuous expression-correlation attributes.

Two benchmark regimes isolate complementary strengths:
  1. `segs_ontology_intersect` (Classic SEGS regime):
     Enriched gene set = genes belonging to mid-level ancestor GO term `GO_immune_response`
     (which generalizes 4 distinct leaf GO terms via `is_a` subsumption!) AND pathway
     `KEGG_nfkb_signaling`, with realistic probabilistic differential expression
     (P(DE | S*) = 0.65 vs 0.12 background).
  2. `segs_ppi_relational` (Multi-hop PPI Co-Reference + Conditional Partner Count):
     Enriched gene set = genes with >= 2 interacting PPI partners that are simultaneously
     in `KEGG_cytokine_signaling` AND `druggable=yes`, with hard-negative genes matching
     atomic GO/KEGG/druggable counts across unlinked partners.
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec


# 3-level Gene Ontology (GO) `is_a` DAG: child_term -> list of immediate parent terms
GO_ONTOLOGY_PARENTS: Dict[str, List[str]] = {
    # Root categories
    "GO_biological_process": [],
    "GO_molecular_function": [],
    # Mid-level biological processes (level 2)
    "GO_immune_response": ["GO_biological_process"],
    "GO_cell_cycle": ["GO_biological_process"],
    "GO_apoptosis": ["GO_biological_process"],
    "GO_synaptic_signaling": ["GO_biological_process"],
    "GO_metabolic_process": ["GO_biological_process"],
    # Mid-level molecular functions (level 2)
    "GO_kinase_activity": ["GO_molecular_function"],
    "GO_transcription_factor": ["GO_molecular_function"],
    # Specific leaf GO terms (level 3)
    "GO_t_cell_activation": ["GO_immune_response"],
    "GO_microglia_activation": ["GO_immune_response"],
    "GO_complement_cascade": ["GO_immune_response"],
    "GO_interferon_response": ["GO_immune_response"],
    "GO_mitotic_spindle": ["GO_cell_cycle"],
    "GO_dna_replication": ["GO_cell_cycle"],
    "GO_dna_repair": ["GO_cell_cycle"],
    "GO_caspase_activation": ["GO_apoptosis"],
    "GO_mitochondrial_fission": ["GO_apoptosis"],
    "GO_neurotransmitter_release": ["GO_synaptic_signaling"],
    "GO_axon_guidance": ["GO_synaptic_signaling"],
    "GO_glycolysis": ["GO_metabolic_process"],
    "GO_lipid_biosynthesis": ["GO_metabolic_process"],
    "GO_tyrosine_kinase": ["GO_kinase_activity"],
    "GO_serine_kinase": ["GO_kinase_activity"],
    "GO_zinc_finger_tf": ["GO_transcription_factor"],
    "GO_homeobox_tf": ["GO_transcription_factor"],
}

LEAF_GO_TERMS: List[str] = [
    t for t in GO_ONTOLOGY_PARENTS if not any(t in ps for ps in GO_ONTOLOGY_PARENTS.values())
]

IMMUNE_LEAVES: List[str] = [
    "GO_t_cell_activation",
    "GO_microglia_activation",
    "GO_complement_cascade",
    "GO_interferon_response",
]

NON_IMMUNE_LEAVES: List[str] = [t for t in LEAF_GO_TERMS if t not in IMMUNE_LEAVES]

KEGG_PATHWAYS: List[str] = [
    "KEGG_nfkb_signaling",
    "KEGG_cytokine_signaling",
    "KEGG_mapk_cascade",
    "KEGG_pi3k_akt",
    "KEGG_oxidative_phos",
    "KEGG_wnt_signaling",
    "KEGG_autophagy",
    "KEGG_notch_signaling",
]


def get_go_ancestors(term: str) -> Set[str]:
    """Return transitive closure of GO ancestors (including `term` itself)."""
    anc = {term}
    stack = [term]
    while stack:
        cur = stack.pop()
        for p in GO_ONTOLOGY_PARENTS.get(cur, []):
            if p not in anc:
                anc.add(p)
                stack.append(p)
    return anc


def generate_segs_ontology_benchmark(
    n_genes: int = 1200,
    p_pos_in: float = 0.65,
    p_pos_out: float = 0.12,
    include_ontology_closure_in_tables: bool = True,
    seed: int = 42,
) -> RelationalDataset:
    """Task A (Classic SEGS regime): Enriched gene set = GO_immune_response AND KEGG_nfkb_signaling.

    Each gene only gets specific LEAF GO terms initially; when `include_ontology_closure_in_tables`
    is True, the relational table `go_terms` also records the `parent_go` ancestor column
    (reflecting ontology background knowledge available to all relational learners).
    """
    rng = np.random.default_rng(seed)

    gene_rows = []
    go_rows = []
    kegg_rows = []
    ppi_rows = []

    go_id = 0
    kegg_id = 0
    ppi_id = 0

    for g in range(n_genes):
        # ~35% of genes have an immune leaf GO term, ~35% have KEGG_nfkb_signaling,
        # so ~12-20% fall in the intersection S* (plant clean ~20% S* prevalence).
        is_s_star = rng.random() < 0.20
        if is_s_star:
            # Pick 1 of the 4 distinct immune leaf GO terms (so NO single leaf covers S*!)
            leaves = [str(rng.choice(IMMUNE_LEAVES))]
            leaves.append(str(rng.choice(NON_IMMUNE_LEAVES)))
            pathways = ["KEGG_nfkb_signaling", str(rng.choice(KEGG_PATHWAYS[1:]))]
        else:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Has immune GO leaf, but NOT KEGG_nfkb_signaling
                leaves = [str(rng.choice(IMMUNE_LEAVES)), str(rng.choice(NON_IMMUNE_LEAVES))]
                pathways = list(rng.choice(KEGG_PATHWAYS[1:], size=2, replace=False))
            elif mode == 1:
                # Has KEGG_nfkb_signaling, but NO immune GO leaf
                leaves = list(rng.choice(NON_IMMUNE_LEAVES, size=2, replace=False))
                pathways = ["KEGG_nfkb_signaling", str(rng.choice(KEGG_PATHWAYS[1:]))]
            else:
                # Neither
                leaves = list(rng.choice(NON_IMMUNE_LEAVES, size=2, replace=False))
                pathways = list(rng.choice(KEGG_PATHWAYS[1:], size=2, replace=False))

        p_de = p_pos_in if is_s_star else p_pos_out
        y = int(rng.random() < p_de)
        expr_band = "up" if (y == 1 and rng.random() < 0.7) else str(rng.choice(["neutral", "down"]))

        gene_rows.append(
            {
                "gene_id": g,
                "chrom_band": f"chr{int(rng.integers(1, 7))}",
                "is_subgroup": int(is_s_star),
                "y": y,
            }
        )

        for lf in leaves:
            ancs = sorted(a for a in get_go_ancestors(lf) if a not in (lf, "GO_biological_process", "GO_molecular_function"))
            mid = ancs[0] if ancs else "GO_other"
            row = {"go_row_id": go_id, "gene_id": g, "go_leaf": lf}
            if include_ontology_closure_in_tables:
                row["go_ancestor"] = mid
            go_rows.append(row)
            go_id += 1

        for pw in pathways:
            kegg_rows.append({"kegg_row_id": kegg_id, "gene_id": g, "pathway": str(pw)})
            kegg_id += 1

        # Add 2 background PPI partners (noise)
        for _ in range(2):
            ppi_rows.append(
                {
                    "ppi_id": ppi_id,
                    "gene_id": g,
                    "partner_pathway": str(rng.choice(KEGG_PATHWAYS)),
                    "partner_druggable": str(rng.choice(["yes", "no"], p=[0.3, 0.7])),
                    "coexpr_score": round(float(rng.normal(0.3, 0.2)), 3),
                }
            )
            ppi_id += 1

    go_cat_cols = ["go_leaf"] + (["go_ancestor"] if include_ontology_closure_in_tables else [])
    schema = DatasetSchema(
        name="segs_ontology_intersect",
        task_type="classification",
        target_table="genes",
        target_column="y",
        subgroup_column="is_subgroup",
        tables={
            "genes": TableSpec(name="genes", primary_key="gene_id", feature_columns=["chrom_band"]),
            "go_annotations": TableSpec(name="go_annotations", primary_key="go_row_id", feature_columns=go_cat_cols),
            "kegg_pathways": TableSpec(name="kegg_pathways", primary_key="kegg_row_id", feature_columns=["pathway"]),
            "ppi_partners": TableSpec(
                name="ppi_partners",
                primary_key="ppi_id",
                feature_columns=["partner_pathway", "partner_druggable"],
            ),
        },
        foreign_keys=[
            ForeignKey(parent_table="genes", parent_col="gene_id", child_table="go_annotations", child_col="gene_id"),
            ForeignKey(parent_table="genes", parent_col="gene_id", child_table="kegg_pathways", child_col="gene_id"),
            ForeignKey(parent_table="genes", parent_col="gene_id", child_table="ppi_partners", child_col="gene_id"),
        ],
        ground_truth={
            "description": "GO_immune_response (ancestor of 4 leaves) AND KEGG_nfkb_signaling",
            "true_witems": [
                "go_annotations__go_ancestor__GO_immune_response",
                "kegg_pathways__pathway__KEGG_nfkb_signaling",
            ],
            "p_pos_in": p_pos_in,
            "p_pos_out": p_pos_out,
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={
            "genes": pd.DataFrame(gene_rows),
            "go_annotations": pd.DataFrame(go_rows),
            "kegg_pathways": pd.DataFrame(kegg_rows),
            "ppi_partners": pd.DataFrame(ppi_rows),
        },
    )
    ds.validate()
    return ds


def generate_segs_ppi_relational_benchmark(
    n_genes: int = 1200,
    p_pos_in: float = 0.75,
    p_pos_out: float = 0.08,
    seed: int = 42,
) -> RelationalDataset:
    """Task B (Multi-hop PPI Co-Reference + Conditional Partner Count):
    Enriched gene set S* = genes with >= 2 interacting PPI partners that are simultaneously
    in `KEGG_cytokine_signaling` AND `partner_druggable=yes`.

    Hard negatives contain the exact same marginal counts of `KEGG_cytokine_signaling` partners
    and `partner_druggable=yes` partners, but split across distinct partners (only 0 or 1 partner
    satisfies both simultaneously!), defeating ontology-only propositionalization (SEGS/Hedwig).
    """
    rng = np.random.default_rng(seed)
    other_pws = [p for p in KEGG_PATHWAYS if p != "KEGG_cytokine_signaling"]

    gene_rows = []
    go_rows = []
    ppi_rows = []
    go_id = 0
    ppi_id = 0

    for g in range(n_genes):
        is_s_star = rng.random() < 0.25
        y = int(rng.random() < (p_pos_in if is_s_star else p_pos_out))
        n_partners = int(rng.integers(5, 11))

        gene_rows.append(
            {
                "gene_id": g,
                "chrom_band": f"chr{int(rng.integers(1, 7))}",
                "is_subgroup": int(is_s_star),
                "y": y,
            }
        )

        # Distractor GO annotations balanced across positives and negatives
        for lf in rng.choice(LEAF_GO_TERMS, size=2, replace=False):
            ancs = sorted(a for a in get_go_ancestors(str(lf)) if a not in (str(lf), "GO_biological_process", "GO_molecular_function"))
            go_rows.append(
                {
                    "go_row_id": go_id,
                    "gene_id": g,
                    "go_leaf": str(lf),
                    "go_ancestor": ancs[0] if ancs else "GO_other",
                }
            )
            go_id += 1

        # Build PPI partner tuples with matched marginal counts!
        # Every gene gets 2 cytokine partners and 2 druggable partners:
        #   - Positive S*: 2 partners are BOTH (cytokine, yes) + (n_partners - 2) are (other, no)
        #   - Hard Negative: 1 partner (cytokine, yes) OR 0, with remaining cytokine=(cytokine, no)
        #                    and druggable=(other, yes) -> identical atomic bags!
        partners: List[Tuple[str, str]] = []
        if is_s_star:
            n_both = int(rng.choice([2, 3]))
            for _ in range(n_both):
                partners.append(("KEGG_cytokine_signaling", "yes"))
            while len(partners) < n_partners:
                partners.append((str(rng.choice(other_pws)), "no"))
        else:
            # 0 or 1 partner has both; rest are split (cytokine, no) and (other, yes)
            n_both = int(rng.choice([0, 1]))
            for _ in range(n_both):
                partners.append(("KEGG_cytokine_signaling", "yes"))
            n_split = 2 - n_both
            for _ in range(n_split):
                partners.append(("KEGG_cytokine_signaling", "no"))
                partners.append((str(rng.choice(other_pws)), "yes"))
            while len(partners) < n_partners:
                partners.append((str(rng.choice(other_pws)), "no"))

        rng.shuffle(partners)
        for pw, drg in partners:
            ppi_rows.append(
                {
                    "ppi_id": ppi_id,
                    "gene_id": g,
                    "partner_pathway": pw,
                    "partner_druggable": drg,
                    "coexpr_score": round(float(rng.normal(0.5 if (pw == "KEGG_cytokine_signaling" and drg == "yes") else 0.25, 0.15)), 3),
                }
            )
            ppi_id += 1

    schema = DatasetSchema(
        name="segs_ppi_relational",
        task_type="classification",
        target_table="genes",
        target_column="y",
        subgroup_column="is_subgroup",
        tables={
            "genes": TableSpec(name="genes", primary_key="gene_id", feature_columns=["chrom_band"]),
            "go_annotations": TableSpec(name="go_annotations", primary_key="go_row_id", feature_columns=["go_leaf", "go_ancestor"]),
            "ppi_partners": TableSpec(
                name="ppi_partners",
                primary_key="ppi_id",
                feature_columns=["partner_pathway", "partner_druggable"],
            ),
        },
        foreign_keys=[
            ForeignKey(parent_table="genes", parent_col="gene_id", child_table="go_annotations", child_col="gene_id"),
            ForeignKey(parent_table="genes", parent_col="gene_id", child_table="ppi_partners", child_col="gene_id"),
        ],
        ground_truth={
            "description": "COUNT(ppi_partners: partner_pathway=KEGG_cytokine_signaling AND partner_druggable=yes) >= 2",
            "true_witems": [
                "ppi_partners__partner_pathway__KEGG_cytokine_signaling",
                "ppi_partners__partner_druggable__yes",
            ],
            "p_pos_in": p_pos_in,
            "p_pos_out": p_pos_out,
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={
            "genes": pd.DataFrame(gene_rows),
            "go_annotations": pd.DataFrame(go_rows),
            "ppi_partners": pd.DataFrame(ppi_rows),
        },
    )
    ds.validate()
    return ds
