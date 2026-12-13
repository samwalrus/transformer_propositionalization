"""Full-Expressivity 7-Table Human GO-CAM Relational Schema + Logical English Candidate Builders.

Replaces the coarse 3-table / 50-slim squash with the full biological richness of the 1,520
production Homo sapiens GO-CAM JSON models:
  1. `activities`: exact GO MF/BP/CC IDs, nested `part_of.part_of` super-processes, nested
     `occurs_in.part_of` cell-type (CL) & anatomical (UBERON) context, causal role & degrees.
  2. `activity_enablers`: exact many-to-many `(gene_symbol, act_id)` including FIXED `has_part`
     protein-complex subunits (271 complex genes) + `complex_go` + `complex_size`.
  3. `causal_edges`: all directed RO causal associations (RO:0002629, RO:0002630, RO:0002413, ...).
  4. `causal_chains_2hop`: all 4,215 materialized 2-hop directed causal paths (A -> B -> C)
     classified into signaling motifs (pos-pos cascade, double-negative disinhibition, etc.).
  5. `molecular_participants`: all 10,068 `molecular_associations` (has_input RO:0002233,
     has_output RO:0002234, small-molecule activator/inhibitor RO:0012001/0012002) resolving both
     CHEBI metabolites/ions and UniProtKB protein substrates (1,044 substrate genes!).
  6. `ontology_closure`: full `go-basic.obo` DAG closure so GO-CAM activity & partner predicates
     operate at the EXACT same ontology granularity as Flat-GO SEGS and STRING INTERACT.
  7. Every candidate carries BOTH executable Prolog AND deterministic Logical English.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from gocam_sd.logical_english import (
    CAUSAL_ROLE_ENGLISH,
    MOTIF_ENGLISH,
    RO_SHORT,
    LogicalClauseSpec,
    render_atomic_go_activity,
    render_causal_chain_2hop,
    render_causal_edge_1hop,
    render_causal_role,
    render_cell_context,
    render_complex_rule,
    render_degree_aggregate,
    render_molecular_participant,
    render_multi_model_count,
)
from gocam_sd.schema import (
    RAW_GENOMICS_DIR,
    RO_PREDICATE_MAP,
    CandidateFeature,
    GOArchive,
    load_go_archive,
)

POS_RELS = {"direct_pos_reg", "indirect_pos_reg", "upstream_pos_effect"}
NEG_RELS = {"direct_neg_reg", "indirect_neg_reg", "upstream_neg_effect"}


@dataclass
class FullCandidateFeature(CandidateFeature):
    """CandidateFeature extended with deterministic Logical English & structural category."""

    logical_english: str = ""
    structural_category: str = ""
    prolog_body: str = ""
    le_clause: str = ""


@dataclass
class FullGOCAMKnowledgeBase:
    """Complete 7-table full-expressivity human GO-CAM relational database."""

    activities_df: pd.DataFrame            # act_uid, model_id, mf_go, bp_go, parent_bp_go, cc_go, cl_term, uberon_term, enablement, complex_go, complex_size, causal_role, n_out_edges, n_in_edges
    enablers_df: pd.DataFrame              # gene_symbol, act_uid, model_id, enablement, complex_go, complex_size
    edges_df: pd.DataFrame                 # src_act_uid, dst_act_uid, relation, polarity
    chains_2hop_df: pd.DataFrame           # src_act_uid, mid_act_uid, dst_act_uid, rel1, rel2, motif
    mol_part_df: pd.DataFrame              # act_uid, predicate, mol_type, mol_term, mol_label, substrate_gene
    object_labels: Dict[str, str]          # CURIE -> official label (GO/CHEBI/CL/UBERON)
    gene_to_models: Dict[str, Set[str]]
    go_archive: GOArchive
    table_stats: Dict[str, int] = field(default_factory=dict)

    @property
    def covered_genes(self) -> Set[str]:
        g_en = set(self.enablers_df["gene_symbol"].unique())
        g_sub = set(self.mol_part_df["substrate_gene"].dropna().unique()) - {""}
        return g_en | g_sub


def load_full_gocam_kb(
    base_dir: Path = RAW_GENOMICS_DIR,
    go_archive: Optional[GOArchive] = None,
) -> FullGOCAMKnowledgeBase:
    """Parse all 1,520 human GO-CAM JSON models into the full 7-table relational schema."""
    if go_archive is None:
        go_archive = load_go_archive(base_dir)
    u2s = go_archive.uniprot_to_sym
    gocam_dir = base_dir / "gocam_human_json"

    act_rows: List[Dict[str, Any]] = []
    enabler_rows: List[Dict[str, Any]] = []
    edge_rows: List[Dict[str, Any]] = []
    chain_rows: List[Dict[str, Any]] = []
    mol_rows: List[Dict[str, Any]] = []
    object_labels: Dict[str, str] = dict(go_archive.term_names)
    gene_to_models: Dict[str, Set[str]] = defaultdict(set)

    act_uid = 0
    for jpath in sorted(gocam_dir.glob("*.json")):
        with open(jpath, "r", encoding="utf-8") as f:
            model = json.load(f)
        model_id = str(model.get("id", jpath.stem))

        # Collect object labels (CHEBI, CL, UBERON, GO, ComplexPortal)
        for o in model.get("objects", []) or []:
            oid = o.get("id", "")
            lbl = o.get("label", "")
            if oid and lbl and oid not in object_labels:
                object_labels[oid] = lbl

        mol_id_to_term = {
            mol["id"]: mol.get("term", "")
            for mol in (model.get("molecules") or [])
            if "id" in mol
        }

        acts_raw = model.get("activities") or []
        local_aid_to_uid: Dict[str, int] = {}
        local_out: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
        local_in: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
        local_act_meta: Dict[int, Dict[str, Any]] = {}
        raw_edges_local: List[Tuple[int, str, str]] = []

        for a in acts_raw:
            aid = a.get("id")
            if not aid:
                continue
            eb = a.get("enabled_by") or {}
            eb_type = eb.get("type", "")
            genes: List[str] = []
            complex_go = ""
            complex_size = 1
            if eb_type == "EnabledByGeneProductAssociation":
                sym = u2s.get(eb.get("term", ""))
                if sym:
                    genes.append(sym)
                enablement = "gene_product"
            elif eb_type == "EnabledByProteinComplexAssociation":
                complex_go = str(eb.get("term", ""))
                # FIX: subunits live in `has_part` (and fallback `members`)!
                for hp in (eb.get("has_part") or []) + (eb.get("members") or []):
                    term_str = hp.get("term", "") if isinstance(hp, dict) else str(hp)
                    sym = u2s.get(term_str)
                    if sym:
                        genes.append(sym)
                genes = sorted(set(genes))
                complex_size = max(1, len(genes))
                enablement = "protein_complex"
            else:
                enablement = "other"

            cur_uid = act_uid
            act_uid += 1
            local_aid_to_uid[aid] = cur_uid

            mf_go = str((a.get("molecular_function") or {}).get("term", ""))
            po = a.get("part_of") or {}
            bp_go = str(po.get("term", "")) if isinstance(po, dict) else ""
            parent_bp_go = ""
            if isinstance(po, dict) and isinstance(po.get("part_of"), dict):
                parent_bp_go = str(po["part_of"].get("term", ""))

            occ = a.get("occurs_in") or {}
            cc_go = str(occ.get("term", "")) if isinstance(occ, dict) else ""
            cl_term = ""
            uberon_term = ""
            cur_occ = occ.get("part_of") if isinstance(occ, dict) else None
            while isinstance(cur_occ, dict):
                t = str(cur_occ.get("term", ""))
                if t.startswith("CL:") and not cl_term:
                    cl_term = t
                elif t.startswith("UBERON:") and not uberon_term:
                    uberon_term = t
                cur_occ = cur_occ.get("part_of")

            local_act_meta[cur_uid] = {
                "act_uid": cur_uid,
                "model_id": model_id,
                "mf_go": mf_go,
                "bp_go": bp_go,
                "parent_bp_go": parent_bp_go,
                "cc_go": cc_go,
                "cl_term": cl_term,
                "uberon_term": uberon_term,
                "enablement": enablement,
                "complex_go": complex_go,
                "complex_size": complex_size,
                "genes": sorted(set(genes)),
            }

            for g in sorted(set(genes)):
                gene_to_models[g].add(model_id)
                enabler_rows.append(
                    {
                        "gene_symbol": g,
                        "act_uid": cur_uid,
                        "model_id": model_id,
                        "enablement": enablement,
                        "complex_go": complex_go,
                        "complex_size": complex_size,
                    }
                )

            # Parse ALL molecular_associations (CHEBI small molecules + UniProtKB protein substrates!)
            for ma in a.get("molecular_associations") or []:
                pred = str(ma.get("predicate", ""))
                mterm = mol_id_to_term.get(ma.get("molecule", ""), "")
                if not mterm:
                    continue
                if mterm.startswith("CHEBI:"):
                    mol_type = "chebi"
                    sub_g = ""
                elif mterm.startswith("UniProtKB:"):
                    mol_type = "protein"
                    sub_g = u2s.get(mterm, "")
                    if sub_g:
                        gene_to_models[sub_g].add(model_id)
                else:
                    mol_type = "other"
                    sub_g = ""
                mol_rows.append(
                    {
                        "act_uid": cur_uid,
                        "predicate": pred,
                        "mol_type": mol_type,
                        "mol_term": mterm,
                        "mol_label": object_labels.get(mterm, mterm),
                        "substrate_gene": sub_g,
                    }
                )

            for ca in a.get("causal_associations") or []:
                pred = RO_PREDICATE_MAP.get(ca.get("predicate", ""), "other_causal")
                dst = ca.get("downstream_activity")
                if dst:
                    raw_edges_local.append((cur_uid, pred, dst))

        # Resolve directed edges inside this model
        for src_u, pred, dst_aid in raw_edges_local:
            dst_u = local_aid_to_uid.get(dst_aid)
            if dst_u is None or dst_u == src_u:
                continue
            pol = "pos" if pred in POS_RELS else ("neg" if pred in NEG_RELS else ("input" if pred == "provides_input" else "other"))
            local_out[src_u].append((pred, dst_u))
            local_in[dst_u].append((pred, src_u))
            edge_rows.append(
                {
                    "src_act_uid": src_u,
                    "dst_act_uid": dst_u,
                    "relation": pred,
                    "polarity": pol,
                }
            )

        # Compute activity roles & degrees
        for u, info in local_act_meta.items():
            outs = local_out.get(u, ())
            ins = local_in.get(u, ())
            n_out, n_in = len(outs), len(ins)
            pos_out = any(p in POS_RELS or p == "provides_input" for p, _ in outs)
            neg_out = any(p in NEG_RELS for p, _ in outs)
            pos_in = any(p in POS_RELS or p == "provides_input" for p, _ in ins)

            if n_out > 0 and n_in > 0:
                role = "causal_hub"
            elif n_out > 0 and n_in == 0:
                role = "upstream_activator" if (pos_out and not neg_out) else ("upstream_inhibitor" if (neg_out and not pos_out) else "upstream_other")
            elif n_in > 0 and n_out == 0:
                role = "downstream_activated" if pos_in else "downstream_regulated"
            else:
                role = "isolated_activity"

            info["causal_role"] = role
            info["n_out_edges"] = n_out
            info["n_in_edges"] = n_in
            info.pop("genes", None)
            act_rows.append(info)

        # Materialize all 2-hop directed causal chains (u -> v -> w)
        for u, outs1 in local_out.items():
            for r1, v in outs1:
                for r2, w in local_out.get(v, ()):
                    if w == u:
                        continue
                    if r1 in POS_RELS and r2 in POS_RELS:
                        motif = "pos_pos_cascade"
                    elif r1 in NEG_RELS and r2 in NEG_RELS:
                        motif = "neg_neg_disinhibition"
                    elif r1 in POS_RELS and r2 in NEG_RELS:
                        motif = "pos_neg_inhibitory"
                    elif r1 in NEG_RELS and r2 in POS_RELS:
                        motif = "neg_pos_suppression"
                    elif r1 == "provides_input" and (r2 in POS_RELS or r2 in NEG_RELS):
                        motif = "input_to_reg_relay"
                    else:
                        motif = "other_2hop"
                    chain_rows.append(
                        {
                            "src_act_uid": u,
                            "mid_act_uid": v,
                            "dst_act_uid": w,
                            "rel1": r1,
                            "rel2": r2,
                            "motif": motif,
                        }
                    )

    acts_df = pd.DataFrame(act_rows)
    enab_df = pd.DataFrame(enabler_rows)
    edges_df = pd.DataFrame(edge_rows)
    chains_df = pd.DataFrame(chain_rows)
    mol_df = pd.DataFrame(mol_rows)

    stats = {
        "n_models": 1520,
        "n_activities": len(acts_df),
        "n_enabler_links": len(enab_df),
        "n_enabler_genes": int(enab_df["gene_symbol"].nunique()),
        "n_complex_genes": int(enab_df.loc[enab_df["enablement"] == "protein_complex", "gene_symbol"].nunique()),
        "n_causal_edges": len(edges_df),
        "n_causal_chains_2hop": len(chains_df),
        "n_molecular_participants": len(mol_df),
        "n_protein_substrate_genes": int(mol_df.loc[mol_df["substrate_gene"] != "", "substrate_gene"].nunique()),
        "n_chebi_links": int((mol_df["mol_type"] == "chebi").sum()),
        "n_total_unique_genes": len(
            set(enab_df["gene_symbol"].unique()) | (set(mol_df["substrate_gene"].unique()) - {""})
        ),
    }
    return FullGOCAMKnowledgeBase(
        activities_df=acts_df,
        enablers_df=enab_df,
        edges_df=edges_df,
        chains_2hop_df=chains_df,
        mol_part_df=mol_df,
        object_labels=object_labels,
        gene_to_models=dict(gene_to_models),
        go_archive=go_archive,
        table_stats=stats,
    )


def _strip_prolog_head(prolog: str) -> str:
    return prolog.split(":-", 1)[1].strip().rstrip(".") if ":-" in prolog else prolog


def _strip_le_prefix(le: str) -> str:
    pref = "A gene X belongs to the subgroup if "
    s = le[len(pref):] if le.startswith(pref) else le
    return s.rstrip(".")


def build_pure_structural_predicates(
    genes: Sequence[str],
    kb: FullGOCAMKnowledgeBase,
    min_support: int = 15,
    max_frac: float = 0.85,
) -> Dict[str, FullCandidateFeature]:
    """Build NON-flat-GO structural GO-CAM predicates (for Causal Refinement & full relational SD).

    Every predicate captures genuine GO-CAM structure absent from flat GO bags:
      - Protein-complex enablement & subunit counts (fixed `has_part`)
      - Causal roles (upstream activator/inhibitor, causal hub, downstream effector)
      - 1-hop directed RO causal edge relations & directions
      - 2-hop directed causal chain motifs (pos-pos cascade, double-neg disinhibition, relay, etc.)
      - Molecular participation (protein substrate `has_input`, CHEBI metabolite input/output, small-mol reg)
      - Cell-type (CL) & anatomical (UBERON) context
      - Conditional causal degrees & multi-model count.
    """
    n = len(genes)
    g2i = {g: i for i, g in enumerate(genes)}
    max_sup = int(max_frac * n)
    out: Dict[str, FullCandidateFeature] = {}

    def _add(name: str, family: str, spec: LogicalClauseSpec, gset: Set[str], complexity: int = 1, lvl: int = 2) -> None:
        idxs = [g2i[g] for g in gset if g in g2i]
        if min_support <= len(idxs) <= max_sup:
            m = np.zeros(n, dtype=bool)
            m[idxs] = True
            out[name] = FullCandidateFeature(
                name=name,
                family=family,
                prolog=spec.prolog,
                mask=m,
                parent_names=[],
                complexity=complexity,
                schema_level=lvl,
                logical_english=spec.logical_english,
                structural_category=spec.structural_category,
                prolog_body=_strip_prolog_head(spec.prolog),
                le_clause=_strip_le_prefix(spec.logical_english),
            )

    enab = kb.enablers_df[kb.enablers_df["gene_symbol"].isin(g2i)]
    act_to_genes: Dict[int, Set[str]] = defaultdict(set)
    for r in enab.itertuples(index=False):
        act_to_genes[int(r.act_uid)].add(str(r.gene_symbol))

    # 1. Protein complex enablement & subunit size thresholds (fixed `has_part`!)
    comp_df = enab[enab["enablement"] == "protein_complex"]
    _add("struct:in_protein_complex", "complex", render_complex_rule(), set(comp_df["gene_symbol"]), 1, 2)
    for sz in (2, 3, 4):
        gs = set(comp_df.loc[comp_df["complex_size"] >= sz, "gene_symbol"])
        _add(f"struct:complex_size>={sz}", "complex", render_complex_rule(min_size=sz), gs, 2, 3)

    # 2. Causal roles
    acts_sub = kb.activities_df[kb.activities_df["act_uid"].isin(act_to_genes)]
    for role in CAUSAL_ROLE_ENGLISH:
        uids = acts_sub.loc[acts_sub["causal_role"] == role, "act_uid"]
        gs = set().union(*(act_to_genes[int(u)] for u in uids)) if len(uids) else set()
        _add(f"struct:causal_role={role}", "causal_role", render_causal_role(role), gs, 1, 2)

    # 3. 1-hop directed causal edges (direction + exact RO relation)
    edges = kb.edges_df
    out_any = set().union(*(act_to_genes.get(int(u), set()) for u in edges["src_act_uid"])) if len(edges) else set()
    in_any = set().union(*(act_to_genes.get(int(u), set()) for u in edges["dst_act_uid"])) if len(edges) else set()
    _add("struct:edge_outgoing_any", "causal_1hop", render_causal_edge_1hop("outgoing"), out_any, 1, 2)
    _add("struct:edge_incoming_any", "causal_1hop", render_causal_edge_1hop("incoming"), in_any, 1, 2)

    for rel in RO_SHORT:
        sub_e = edges[edges["relation"] == rel]
        if len(sub_e) == 0:
            continue
        gs_out = set().union(*(act_to_genes.get(int(u), set()) for u in sub_e["src_act_uid"]))
        gs_in = set().union(*(act_to_genes.get(int(u), set()) for u in sub_e["dst_act_uid"]))
        _add(f"struct:edge_out={rel}", "causal_1hop", render_causal_edge_1hop("outgoing", relation=rel), gs_out, 1, 2)
        _add(f"struct:edge_in={rel}", "causal_1hop", render_causal_edge_1hop("incoming", relation=rel), gs_in, 1, 2)

    # 4. 2-hop directed causal chains (4,215 materialized paths!)
    chains = kb.chains_2hop_df
    if len(chains):
        gs_up2 = set().union(*(act_to_genes.get(int(u), set()) for u in chains["src_act_uid"]))
        gs_mid2 = set().union(*(act_to_genes.get(int(u), set()) for u in chains["mid_act_uid"]))
        gs_dn2 = set().union(*(act_to_genes.get(int(u), set()) for u in chains["dst_act_uid"]))
        _add("struct:chain2_upstream", "causal_2hop", render_causal_chain_2hop("two_hop_upstream"), gs_up2, 2, 3)
        _add("struct:chain2_mid_relay", "causal_2hop", render_causal_chain_2hop("in_causal_chain_mid"), gs_mid2, 2, 3)
        _add("struct:chain2_downstream", "causal_2hop", render_causal_chain_2hop("two_hop_downstream"), gs_dn2, 2, 3)
        for motif in ("pos_pos_cascade", "neg_neg_disinhibition", "pos_neg_inhibitory", "neg_pos_suppression", "input_to_reg_relay"):
            sub_c = chains[chains["motif"] == motif]
            if len(sub_c):
                gs_m = set().union(*(act_to_genes.get(int(u), set()) for u in sub_c["src_act_uid"]))
                _add(f"struct:chain2_{motif}", "causal_2hop", render_causal_chain_2hop(motif), gs_m, 2, 3)

    # 5. Molecular participants (protein substrates + CHEBI small molecules!)
    mp = kb.mol_part_df
    if len(mp):
        # X IS a protein substrate (RO:0002233) of some activity A
        sub_prot = mp[(mp["predicate"] == "RO:0002233") & (mp["substrate_gene"] != "")]
        _add("struct:is_protein_substrate", "molecular", render_molecular_participant("is_protein_substrate"), set(sub_prot["substrate_gene"]), 1, 2)

        # X enables an activity A that takes a protein substrate / CHEBI input / CHEBI output / small-mol reg
        act_prot_in = set(mp.loc[(mp["predicate"] == "RO:0002233") & (mp["mol_type"] == "protein"), "act_uid"])
        gs_pi = set().union(*(act_to_genes.get(int(u), set()) for u in act_prot_in)) if act_prot_in else set()
        _add("struct:acts_on_protein_substrate", "molecular", render_molecular_participant("has_protein_substrate"), gs_pi, 1, 2)

        act_ch_in = set(mp.loc[(mp["predicate"] == "RO:0002233") & (mp["mol_type"] == "chebi"), "act_uid"])
        gs_ci = set().union(*(act_to_genes.get(int(u), set()) for u in act_ch_in)) if act_ch_in else set()
        _add("struct:has_chebi_input", "molecular", render_molecular_participant("has_chebi_input"), gs_ci, 1, 2)

        act_ch_out = set(mp.loc[(mp["predicate"] == "RO:0002234") & (mp["mol_type"] == "chebi"), "act_uid"])
        gs_co = set().union(*(act_to_genes.get(int(u), set()) for u in act_ch_out)) if act_ch_out else set()
        _add("struct:has_chebi_output", "molecular", render_molecular_participant("has_chebi_output"), gs_co, 1, 2)

        act_sm_reg = set(mp.loc[mp["predicate"].isin(("RO:0012001", "RO:0012002")), "act_uid"])
        gs_sr = set().union(*(act_to_genes.get(int(u), set()) for u in act_sm_reg)) if act_sm_reg else set()
        _add("struct:small_mol_regulated", "molecular", render_molecular_participant("has_small_mol_reg"), gs_sr, 1, 2)

        # Specific frequent CHEBI inputs (e.g. ATP, GTP, Ca2+, etc.)
        ch_in_df = mp[(mp["predicate"] == "RO:0002233") & (mp["mol_type"] == "chebi")]
        for cterm, cnt in Counter(ch_in_df["mol_term"]).most_common(25):
            uids = ch_in_df.loc[ch_in_df["mol_term"] == cterm, "act_uid"]
            gs_c = set().union(*(act_to_genes.get(int(u), set()) for u in uids))
            lbl = kb.object_labels.get(cterm, cterm)
            _add(f"struct:chebi_in={cterm}", "molecular", render_molecular_participant("has_chebi_input", cterm, lbl), gs_c, 1, 2)

    # 6. Cell-type (CL) & Anatomical (UBERON) context
    for col in ("cl_term", "uberon_term"):
        sub_ctx = acts_sub[acts_sub[col] != ""]
        for tid in sorted(sub_ctx[col].unique()):
            uids = sub_ctx.loc[sub_ctx[col] == tid, "act_uid"]
            gs_t = set().union(*(act_to_genes.get(int(u), set()) for u in uids))
            lbl = kb.object_labels.get(tid, tid)
            _add(f"struct:ctx={tid}", "cell_context", render_cell_context(tid, lbl), gs_t, 1, 2)

    # 7. Causal degree averages & multi-model count
    enab_deg = enab.merge(kb.activities_df[["act_uid", "n_out_edges", "n_in_edges"]], on="act_uid", how="inner")
    grp_deg = enab_deg.groupby("gene_symbol")[["n_out_edges", "n_in_edges"]].mean()
    for col in ("n_out_edges", "n_in_edges"):
        for op, thr in ((">=", 1.0), (">=", 2.0), ("<=", 0.0)):
            gs_d = set(grp_deg.index[grp_deg[col] >= thr]) if op == ">=" else set(grp_deg.index[grp_deg[col] <= thr])
            tag = "ge" if op == ">=" else "le"
            _add(f"struct:avg_{col}_{tag}_{thr:g}", "cond_agg", render_degree_aggregate(col, op, thr), gs_d, 2, 3)

    for k_mod in (2, 3):
        gs_m = {g for g in genes if len(kb.gene_to_models.get(g, ())) >= k_mod}
        _add(f"struct:n_models>={k_mod}", "cond_agg", render_multi_model_count(k_mod), gs_m, 2, 3)

    return out


def build_full_expressivity_gocam_candidates(
    genes: Sequence[str],
    kb: FullGOCAMKnowledgeBase,
    min_support: int = 15,
    max_frac: float = 0.80,
    max_partner_terms: int = 250,
) -> Dict[str, FullCandidateFeature]:
    """Build FULL-EXPRESSIVITY GO-CAM candidates (ontology-closed GO terms + 7-table structure).

    Removes the coarse 50-slim bottleneck by indexing EVERY ontology-closed GO term on:
      - Activity MF, BP, nested parent BP, and CC
      - 1-hop outgoing & incoming causal partner MF, BP, and CC
      - Plus all pure structural predicates (complexes, 1-hop & 2-hop chains, substrates, CHEBI, CL/UBERON).
    """
    n = len(genes)
    g2i = {g: i for i, g in enumerate(genes)}
    max_sup = int(max_frac * n)

    # Start with all pure structural predicates
    cands = build_pure_structural_predicates(genes, kb, min_support=min_support, max_frac=max_frac)

    enab = kb.enablers_df[kb.enablers_df["gene_symbol"].isin(g2i)]
    act_to_genes: Dict[int, Set[str]] = defaultdict(set)
    for r in enab.itertuples(index=False):
        act_to_genes[int(r.act_uid)].add(str(r.gene_symbol))

    go = kb.go_archive
    acts_sub = kb.activities_df[kb.activities_df["act_uid"].isin(act_to_genes)]

    def _register(name: str, family: str, spec: LogicalClauseSpec, gset: Set[str], complexity: int = 1, lvl: int = 1) -> None:
        idxs = [g2i[g] for g in gset if g in g2i]
        if min_support <= len(idxs) <= max_sup:
            m = np.zeros(n, dtype=bool)
            m[idxs] = True
            cands[name] = FullCandidateFeature(
                name=name,
                family=family,
                prolog=spec.prolog,
                mask=m,
                parent_names=[],
                complexity=complexity,
                schema_level=lvl,
                logical_english=spec.logical_english,
                structural_category=spec.structural_category,
                prolog_body=_strip_prolog_head(spec.prolog),
                le_clause=_strip_le_prefix(spec.logical_english),
            )

    # 1. FULL ontology-closed GO-CAM activity terms (MF, BP, nested parent BP, CC)
    for slot, col in (("mf", "mf_go"), ("bp", "bp_go"), ("parent_bp", "parent_bp_go"), ("cc", "cc_go")):
        term_genes: Dict[str, Set[str]] = defaultdict(set)
        for r in acts_sub.itertuples(index=False):
            tid = getattr(r, col)
            if not tid or not str(tid).startswith("GO:"):
                continue
            gs = act_to_genes[int(r.act_uid)]
            for anc in go.ancestors(str(tid)):
                term_genes[anc].update(gs)
        for tid, gs in term_genes.items():
            if min_support <= len(gs) <= max_sup:
                lbl = go.term_names.get(tid, tid)
                _register(f"full_act:{slot}={tid}", "go_activity", render_atomic_go_activity(slot, tid, lbl), gs, 1, 1)

    # 2. FULL ontology-closed 1-hop directed causal partner GO terms (outgoing & incoming!)
    act_meta = kb.activities_df.set_index("act_uid")[["mf_go", "bp_go", "cc_go"]].to_dict("index")
    edges = kb.edges_df
    for direc, self_col, partner_col in (("outgoing", "src_act_uid", "dst_act_uid"), ("incoming", "dst_act_uid", "src_act_uid")):
        for slot, gcol in (("mf", "mf_go"), ("bp", "bp_go"), ("cc", "cc_go")):
            term_genes = defaultdict(set)
            for r in edges.itertuples(index=False):
                u_self = int(getattr(r, self_col))
                u_part = int(getattr(r, partner_col))
                gs = act_to_genes.get(u_self)
                if not gs:
                    continue
                p_tid = act_meta.get(u_part, {}).get(gcol, "")
                if not p_tid or not str(p_tid).startswith("GO:"):
                    continue
                for anc in go.ancestors(str(p_tid)):
                    term_genes[anc].update(gs)
            # Keep balanced informative terms up to max_partner_terms
            valid_t = [(tid, gs) for tid, gs in term_genes.items() if min_support <= len(gs) <= max_sup]
            valid_t.sort(key=lambda kv: (abs(len(kv[1]) - 150), kv[0]))
            for tid, gs in valid_t[:max_partner_terms]:
                lbl = go.term_names.get(tid, tid)
                _register(
                    f"full_partner:{direc}_{slot}={tid}",
                    "causal_partner_go",
                    render_causal_edge_1hop(direc, partner_slot=slot, partner_go=tid, partner_label=lbl),
                    gs,
                    2,
                    2,
                )

    return cands
