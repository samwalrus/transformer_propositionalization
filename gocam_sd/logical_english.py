"""Deterministic Logical English (Controlled Natural Language) compiler for GO-CAM Prolog rules.

Inspired by Kowalski's Logical English (LE), this module provides a 100% deterministic,
reproducible, zero-LLM translation from structured GO-CAM Prolog rule ASTs into unambiguous
human-readable English sentences while preserving:
  - Exact existential quantification and variable co-reference (`A`, `B`, `C`, `K`)
  - Official ontology labels alongside exact CURIE identifiers (GO, RO, CHEBI, CL, UBERON)
  - Exact numeric thresholds for protein complex sizes and conditional aggregates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

RO_ENGLISH: Dict[str, str] = {
    "RO:0002629": "directly positively regulates",
    "RO:0002630": "directly negatively regulates",
    "RO:0002413": "provides input for",
    "RO:0002407": "indirectly positively regulates",
    "RO:0002409": "indirectly negatively regulates",
    "RO:0002411": "is causally upstream of",
    "RO:0002304": "is causally upstream of (with positive effect)",
    "RO:0002305": "is causally upstream of (with negative effect)",
    "RO:0012010": "removes input for",
    "RO:0012009": "is constitutively upstream of",
    "RO:0002578": "directly regulates",
    "RO:0002233": "has molecular input",
    "RO:0002234": "has molecular output",
    "RO:0012001": "has small-molecule activator",
    "RO:0012002": "has small-molecule inhibitor",
}

RO_SHORT: Dict[str, str] = {
    "direct_pos_reg": "directly positively regulates (RO:0002629)",
    "direct_neg_reg": "directly negatively regulates (RO:0002630)",
    "provides_input": "provides input for (RO:0002413)",
    "indirect_pos_reg": "indirectly positively regulates (RO:0002407)",
    "indirect_neg_reg": "indirectly negatively regulates (RO:0002409)",
    "causally_upstream": "is causally upstream of (RO:0002411)",
    "upstream_pos_effect": "acts upstream with positive effect on (RO:0002304)",
    "upstream_neg_effect": "acts upstream with negative effect on (RO:0002305)",
    "removes_input": "removes input for (RO:0012010)",
    "constitutively_upstream": "is constitutively upstream of (RO:0012009)",
    "directly_regulates": "directly regulates (RO:0002578)",
}

CAUSAL_ROLE_ENGLISH: Dict[str, str] = {
    "upstream_activator": "acts as an upstream causal activator (with outgoing positive edges and zero incoming regulators)",
    "upstream_inhibitor": "acts as an upstream causal inhibitor (with outgoing negative edges and zero incoming regulators)",
    "upstream_other": "acts as an upstream causal initiator (with outgoing causal edges and zero incoming regulators)",
    "downstream_activated": "acts as a downstream activated effector (receiving positive causal input with zero outgoing edges)",
    "downstream_regulated": "acts as a downstream regulated target (receiving causal input with zero outgoing edges)",
    "causal_hub": "acts as an intermediate causal hub (both receiving incoming regulation and regulating downstream activities)",
}

MOTIF_ENGLISH: Dict[str, str] = {
    "pos_pos_cascade": "initiates a two-hop positive amplifying cascade (activity A positively regulates B, which in turn positively regulates C)",
    "neg_neg_disinhibition": "participates in a two-hop double-negative disinhibition chain (A negatively regulates B, which in turn negatively regulates C)",
    "pos_neg_inhibitory": "initiates a two-hop inhibitory cascade (A positively regulates B, which in turn negatively regulates C)",
    "neg_pos_suppression": "suppresses a positive regulator in a two-hop chain (A negatively regulates B, which positively regulates C)",
    "input_to_reg_relay": "provides metabolic or molecular input to an activity B that directly regulates a downstream activity C",
    "two_hop_upstream": "sits two causal hops upstream of a downstream molecular activity C (A -> B -> C)",
    "two_hop_downstream": "sits two causal hops downstream of an upstream regulatory activity A (A -> B -> C)",
    "in_causal_chain_mid": "acts as the middle relay node B in a two-hop causal chain (A -> B -> C)",
}


@dataclass(frozen=True)
class LogicalClauseSpec:
    """Structured AST for a GO-CAM rule supporting exact Prolog and Logical English rendering."""

    prolog: str
    logical_english: str
    structural_category: str  # "go_activity" | "complex" | "causal_edge_1hop" | "causal_chain_2hop" | "molecular_participant" | "cell_context" | "cond_agg" | "causal_refinement"


def format_term(tid: str, label_map: Optional[Dict[str, str]] = None) -> str:
    """Format an ontology CURIE cleanly as `label (CURIE)` if label is known."""
    if label_map and tid in label_map and label_map[tid]:
        return f"'{label_map[tid]}' ({tid})"
    return tid


def render_causal_refinement_le(
    parent_go_id: str,
    parent_go_label: str,
    mech_prolog_body: str,
    mech_le_clause: str,
) -> Tuple[str, str]:
    """Compose a parent Flat-GO pathway with a GO-CAM structural refinement in Prolog + Logical English."""
    prolog = f"subgroup(X) :- annotated_with(X, '{parent_go_id}'), {mech_prolog_body}."
    le = (
        f"A gene X belongs to the subgroup if X is annotated with '{parent_go_label}' ({parent_go_id}), "
        f"and {mech_le_clause}."
    )
    return prolog, le


def render_atomic_go_activity(
    slot: str,
    go_id: str,
    go_label: str,
) -> LogicalClauseSpec:
    """Render an ontology-closed GO-CAM activity annotation (MF, BP, parent BP, or CC)."""
    slot_meta = {
        "mf": ("activity_mf", "enables a molecular activity A with molecular function"),
        "bp": ("activity_bp", "enables a molecular activity A that is part of biological process"),
        "parent_bp": ("activity_parent_bp", "enables a molecular activity A nested inside super-process"),
        "cc": ("activity_cc", "enables a molecular activity A occurring in cellular component"),
    }
    pred, phrase = slot_meta[slot]
    prolog = f"subgroup(X) :- enables_activity(X, A), {pred}(A, '{go_id}')."
    le = f"A gene X belongs to the subgroup if X {phrase} '{go_label}' ({go_id})."
    return LogicalClauseSpec(prolog=prolog, logical_english=le, structural_category="go_activity")


def render_complex_rule(
    complex_go: Optional[str] = None,
    complex_label: Optional[str] = None,
    min_size: Optional[int] = None,
) -> LogicalClauseSpec:
    if complex_go:
        prolog = f"subgroup(X) :- enables_in_complex(X, A, K), complex_type(K, '{complex_go}')."
        le = (
            f"A gene X belongs to the subgroup if X is a subunit of protein complex K "
            f"of type '{complex_label or complex_go}' ({complex_go}) enabling a molecular activity A."
        )
    elif min_size is not None:
        prolog = f"subgroup(X) :- enables_in_complex(X, A, K), complex_size(K, S), S >= {min_size}."
        le = (
            f"A gene X belongs to the subgroup if X acts as a subunit of a multi-protein complex K "
            f"comprising at least {min_size} mapped subunits enabling a molecular activity A."
        )
    else:
        prolog = "subgroup(X) :- enables_in_complex(X, A, K)."
        le = "A gene X belongs to the subgroup if X enables a molecular activity A as part of a curated protein complex K."
    return LogicalClauseSpec(prolog=prolog, logical_english=le, structural_category="complex")


def render_causal_edge_1hop(
    direction: str,
    relation: Optional[str] = None,
    partner_slot: Optional[str] = None,
    partner_go: Optional[str] = None,
    partner_label: Optional[str] = None,
) -> LogicalClauseSpec:
    rel_pred = f"'{relation}'" if relation else "R"
    rel_eng = RO_SHORT.get(relation, "causally links to") if relation else "is causally linked to"

    if direction == "outgoing":
        edge_pl = f"causal_edge(A, {rel_pred}, B)"
        edge_eng = f"enables a molecular activity A that {rel_eng} a downstream activity B"
    else:
        edge_pl = f"causal_edge(B, {rel_pred}, A)"
        if relation:
            edge_eng = f"enables a molecular activity A that is regulated by an upstream activity B via '{relation}'"
        else:
            edge_eng = "enables a molecular activity A that receives directed causal input from an upstream activity B"

    if partner_slot and partner_go:
        slot_pred = {"mf": "activity_mf", "bp": "activity_bp", "cc": "activity_cc"}[partner_slot]
        slot_eng = {"mf": "with molecular function", "bp": "participating in", "cc": "occurring in"}[partner_slot]
        prolog = f"subgroup(X) :- enables_activity(X, A), {edge_pl}, {slot_pred}(B, '{partner_go}')."
        le = f"A gene X belongs to the subgroup if X {edge_eng} {slot_eng} '{partner_label or partner_go}' ({partner_go})."
    else:
        prolog = f"subgroup(X) :- enables_activity(X, A), {edge_pl}."
        le = f"A gene X belongs to the subgroup if X {edge_eng}."
    return LogicalClauseSpec(prolog=prolog, logical_english=le, structural_category="causal_edge_1hop")


def render_causal_chain_2hop(motif: str) -> LogicalClauseSpec:
    motif_prolog = {
        "pos_pos_cascade": "enables_activity(X, A), causal_edge_pos(A, B), causal_edge_pos(B, C)",
        "neg_neg_disinhibition": "enables_activity(X, A), causal_edge_neg(A, B), causal_edge_neg(B, C)",
        "pos_neg_inhibitory": "enables_activity(X, A), causal_edge_pos(A, B), causal_edge_neg(B, C)",
        "neg_pos_suppression": "enables_activity(X, A), causal_edge_neg(A, B), causal_edge_pos(B, C)",
        "input_to_reg_relay": "enables_activity(X, A), causal_edge(A, provides_input, B), causal_edge_direct_reg(B, C)",
        "two_hop_upstream": "enables_activity(X, A), causal_edge(A, _, B), causal_edge(B, _, C)",
        "two_hop_downstream": "enables_activity(X, C), causal_edge(A, _, B), causal_edge(B, _, C)",
        "in_causal_chain_mid": "enables_activity(X, B), causal_edge(A, _, B), causal_edge(B, _, C)",
    }[motif]
    prolog = f"subgroup(X) :- {motif_prolog}."
    le = f"A gene X belongs to the subgroup if X {MOTIF_ENGLISH[motif]}."
    return LogicalClauseSpec(prolog=prolog, logical_english=le, structural_category="causal_chain_2hop")


def render_molecular_participant(
    role: str,
    mol_go_or_term: Optional[str] = None,
    mol_label: Optional[str] = None,
) -> LogicalClauseSpec:
    if role == "is_protein_substrate":
        if mol_go_or_term:
            prolog = f"subgroup(X) :- molecular_input_of(X, A), activity_mf(A, '{mol_go_or_term}')."
            le = (
                f"A gene X belongs to the subgroup if the protein encoded by X serves as a molecular input "
                f"(substrate, RO:0002233) to an activity A with molecular function '{mol_label or mol_go_or_term}' ({mol_go_or_term})."
            )
        else:
            prolog = "subgroup(X) :- molecular_input_of(X, A)."
            le = (
                "A gene X belongs to the subgroup if the protein encoded by X acts as a curated molecular input "
                "(substrate, RO:0002233) of another molecular activity A."
            )
    elif role == "has_chebi_input":
        if mol_go_or_term:
            prolog = f"subgroup(X) :- enables_activity(X, A), has_input(A, '{mol_go_or_term}')."
            le = (
                f"A gene X belongs to the subgroup if X enables a molecular activity A that consumes or binds "
                f"small molecule '{mol_label or mol_go_or_term}' ({mol_go_or_term}) as input (RO:0002233)."
            )
        else:
            prolog = "subgroup(X) :- enables_activity(X, A), has_chebi_input(A, M)."
            le = (
                "A gene X belongs to the subgroup if X enables a molecular activity A that takes a curated "
                "small-molecule metabolite or ion (CHEBI) as molecular input (RO:0002233)."
            )
    elif role == "has_chebi_output":
        prolog = "subgroup(X) :- enables_activity(X, A), has_chebi_output(A, M)."
        le = (
            "A gene X belongs to the subgroup if X enables a molecular activity A that produces a curated "
            "small-molecule product (CHEBI, RO:0002234)."
        )
    elif role == "has_small_mol_reg":
        prolog = "subgroup(X) :- enables_activity(X, A), small_molecule_regulates(M, A)."
        le = (
            "A gene X belongs to the subgroup if X enables a molecular activity A that is directly activated "
            "or inhibited by a small molecule (RO:0012001 / RO:0012002)."
        )
    elif role == "has_protein_substrate":
        prolog = "subgroup(X) :- enables_activity(X, A), has_protein_input(A, Y)."
        le = (
            "A gene X belongs to the subgroup if X enables a molecular activity A that acts directly on "
            "a curated protein substrate Y (RO:0002233)."
        )
    else:
        raise ValueError(f"Unknown molecular role: {role}")
    return LogicalClauseSpec(prolog=prolog, logical_english=le, structural_category="molecular_participant")


def render_cell_context(term_id: str, term_label: str) -> LogicalClauseSpec:
    kind = "cell type" if term_id.startswith("CL:") else "anatomical structure"
    pred = "occurs_in_cell_type" if term_id.startswith("CL:") else "occurs_in_anatomy"
    prolog = f"subgroup(X) :- enables_activity(X, A), {pred}(A, '{term_id}')."
    le = f"A gene X belongs to the subgroup if X enables a molecular activity A occurring specifically in {kind} '{term_label}' ({term_id})."
    return LogicalClauseSpec(prolog=prolog, logical_english=le, structural_category="cell_context")


def render_causal_role(role: str) -> LogicalClauseSpec:
    prolog = f"subgroup(X) :- enables_activity(X, A), causal_role(A, {role})."
    le = f"A gene X belongs to the subgroup if X enables a molecular activity A that {CAUSAL_ROLE_ENGLISH[role]}."
    return LogicalClauseSpec(prolog=prolog, logical_english=le, structural_category="causal_edge_1hop")


def render_degree_aggregate(col: str, op: str, thr: float) -> LogicalClauseSpec:
    dir_txt = "outgoing causal edges" if col == "n_out_edges" else "incoming causal regulators"
    op_pl = ">=" if op == ">=" else "=<"
    op_en = f"at least {thr:g}" if op == ">=" else (f"zero" if thr == 0 else f"at most {thr:g}")
    prolog = (
        f"subgroup(X) :- findall(D, (enables_activity(X, A), {col}(A, D)), Ds), "
        f"avg_list(Ds, Avg), Avg {op_pl} {thr:.1f}."
    )
    le = f"A gene X belongs to the subgroup if its enabled GO-CAM activities have on average {op_en} {dir_txt}."
    return LogicalClauseSpec(prolog=prolog, logical_english=le, structural_category="cond_agg")


def render_multi_model_count(min_models: int) -> LogicalClauseSpec:
    prolog = f"subgroup(X) :- aggregate_all(count, M, gene_in_model(X, M)), C, C >= {min_models}."
    le = f"A gene X belongs to the subgroup if X participates across at least {min_models} distinct curated GO-CAM pathway models."
    return LogicalClauseSpec(prolog=prolog, logical_english=le, structural_category="cond_agg")
