"""Real-world functional genomics datasets combining public expression with GO, Reactome, C2, and GO-CAMs.

Loads authentic downloaded biological resources from `data/raw/genomics/`:
  - Subramanian et al. (PNAS 2005) Broad GSEA datasets:
      * P53 (50 NCI-60 cancer cell lines: 17 WT vs. 33 Mutant, 10,100 genes)
      * Leukemia (48 acute leukemias: 24 AML vs. 24 ALL, 10,056 genes)
  - Standard Gene Ontology:
      * go-basic.obo (full acyclic GO DAG)
      * goa_human.gaf.gz (Homo sapiens UniProt-GOA annotations + UniProt->HGNC map)
  - Curated Pathways:
      * c2.symbols.gmt (original Subramanian et al. 2005 C2 collection)
      * ReactomePathways.gmt (current Reactome human pathways)
  - Structured GO-CAMs:
      * 1,520 production Homo sapiens GO-CAM JSON models (7,385 activities, 5,423 directed causal edges)

Constructs three comparable relational / ontological views over identical gene cohorts:
  1. `standard_go_reactome`: flat ontology-closed GO + Reactome/C2 annotations + GO DAG
  2. `gocam_structured`: 3-table relational GO-CAM schema (genes -> gocam_activities -> gocam_causal_edges)
  3. `combined_go_gocam`: unified multi-table schema combining standard GO/Reactome + structured GO-CAMs
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec

RAW_GENOMICS_DIR = Path("data/raw/genomics")

# Exact Relations Ontology (RO) predicates used in human GO-CAM causal_associations
RO_PREDICATE_MAP: Dict[str, str] = {
    "RO:0002629": "direct_pos_reg",
    "RO:0002630": "direct_neg_reg",
    "RO:0002413": "provides_input",
    "RO:0002407": "indirect_pos_reg",
    "RO:0002409": "indirect_neg_reg",
    "RO:0002411": "causally_upstream",
    "RO:0002304": "upstream_pos_effect",
    "RO:0002305": "upstream_neg_effect",
    "RO:0012010": "removes_input",
    "RO:0012009": "constitutively_upstream",
    "RO:0002578": "directly_regulates",
}

# Curated, non-overlapping GO-basic.obo slim categories (checked in specificity order!)
MF_SLIM_ORDERED: List[Tuple[str, str]] = [
    ("GO:0004672", "protein_kinase"),
    ("GO:0016301", "kinase"),
    ("GO:0004721", "phosphatase"),
    ("GO:0004842", "ubiquitin_ligase"),
    ("GO:0008233", "peptidase"),
    ("GO:0140110", "transcription_regulator"),
    ("GO:0003700", "dna_binding_tf"),
    ("GO:0004888", "transmembrane_receptor"),
    ("GO:0038023", "signaling_receptor"),
    ("GO:0048018", "receptor_ligand"),
    ("GO:0060090", "molecular_adaptor"),
    ("GO:0005215", "transporter"),
    ("GO:0016491", "oxidoreductase"),
    ("GO:0016787", "hydrolase"),
    ("GO:0016740", "transferase"),
    ("GO:0098772", "mol_func_regulator"),
    ("GO:0003824", "catalytic_other"),
    ("GO:0005488", "binding_other"),
]

BP_SLIM_ORDERED: List[Tuple[str, str]] = [
    ("GO:0006915", "apoptotic_process"),
    ("GO:0006281", "dna_repair"),
    ("GO:0006974", "dna_damage_response"),
    ("GO:0007049", "cell_cycle"),
    ("GO:0002376", "immune_system"),
    ("GO:0006954", "inflammatory_response"),
    ("GO:0016567", "protein_ubiquitination"),
    ("GO:0006914", "autophagy"),
    ("GO:0007186", "gpcr_signaling"),
    ("GO:0007166", "cell_surface_receptor_sig"),
    ("GO:0007165", "signal_transduction"),
    ("GO:0006351", "dna_templated_transcription"),
    ("GO:0006412", "translation"),
    ("GO:0016192", "vesicle_transport"),
    ("GO:0006629", "lipid_metabolism"),
    ("GO:0019538", "protein_metabolism"),
    ("GO:0009056", "catabolic_process"),
    ("GO:0009058", "biosynthetic_process"),
    ("GO:0030154", "cell_differentiation"),
    ("GO:0050896", "response_to_stimulus"),
    ("GO:0008152", "metabolic_other"),
]

CC_SLIM_ORDERED: List[Tuple[str, str]] = [
    ("GO:0005694", "chromosome"),
    ("GO:0005634", "nucleus"),
    ("GO:0005739", "mitochondrion"),
    ("GO:0005783", "endoplasmic_reticulum"),
    ("GO:0005794", "golgi_apparatus"),
    ("GO:0005764", "lysosome"),
    ("GO:0005768", "endosome"),
    ("GO:0005886", "plasma_membrane"),
    ("GO:0005576", "extracellular_region"),
    ("GO:0005829", "cytosol"),
    ("GO:0012505", "endomembrane_system"),
    ("GO:0005737", "cytoplasm"),
    ("GO:0016020", "membrane_other"),
]


def _clean_token(s: str, max_len: int = 44) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", str(s)).strip("_")
    return s[:max_len] if len(s) > max_len else s


@dataclass
class GOArchive:
    """Parsed standard Gene Ontology DAG + human GOA annotations + UniProt->Symbol map."""

    term_names: Dict[str, str]
    term_ns: Dict[str, str]
    direct_parents: Dict[str, Set[str]]
    uniprot_to_sym: Dict[str, str]
    gene_to_direct_go: Dict[str, Set[str]]
    _anc_cache: Dict[str, Set[str]]

    def ancestors(self, tid: str) -> Set[str]:
        if tid in self._anc_cache:
            return self._anc_cache[tid]
        res = {tid}
        stack = [tid]
        while stack:
            cur = stack.pop()
            for p in self.direct_parents.get(cur, ()):
                if p not in res:
                    res.add(p)
                    stack.append(p)
        self._anc_cache[tid] = res
        return res

    def map_to_slim(self, tid: Optional[str], slim_list: Sequence[Tuple[str, str]], default: str) -> str:
        if not tid or not tid.startswith("GO:"):
            return default
        anc = self.ancestors(tid)
        for go_id, label in slim_list:
            if go_id in anc:
                return label
        return default


def load_go_archive(base_dir: Path = RAW_GENOMICS_DIR) -> GOArchive:
    """Parse go-basic.obo and goa_human.gaf.gz."""
    obo_path = base_dir / "go" / "go-basic.obo"
    gaf_path = base_dir / "go" / "goa_human.gaf.gz"

    term_names: Dict[str, str] = {}
    term_ns: Dict[str, str] = {}
    direct_parents: Dict[str, Set[str]] = defaultdict(set)

    cur_id: Optional[str] = None
    cur_obs = False
    with open(obo_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == "[Term]":
                cur_id = None
                cur_obs = False
            elif line == "[Typedef]":
                cur_id = None
                cur_obs = True
            elif line.startswith("id: GO:"):
                cur_id = line[4:]
            elif cur_id is not None and not cur_obs:
                if line == "is_obsolete: true":
                    cur_obs = True
                    term_names.pop(cur_id, None)
                    term_ns.pop(cur_id, None)
                    direct_parents.pop(cur_id, None)
                elif line.startswith("name: "):
                    term_names[cur_id] = line[6:]
                elif line.startswith("namespace: "):
                    term_ns[cur_id] = line[11:]
                elif line.startswith("is_a: GO:"):
                    direct_parents[cur_id].add(line.split()[1])
                elif line.startswith("relationship: part_of GO:"):
                    direct_parents[cur_id].add(line.split()[2])

    uniprot_to_sym: Dict[str, str] = {}
    gene_to_direct_go: Dict[str, Set[str]] = defaultdict(set)
    with gzip.open(gaf_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("!"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            db, obj_id, sym, qual, go_id = parts[0], parts[1], parts[2], parts[3], parts[4]
            if db == "UniProtKB" and sym:
                uniprot_to_sym["UniProtKB:" + obj_id] = sym
            if "NOT" in qual:
                continue
            if sym and go_id in term_names:
                gene_to_direct_go[sym].add(go_id)

    return GOArchive(
        term_names=term_names,
        term_ns=term_ns,
        direct_parents=dict(direct_parents),
        uniprot_to_sym=uniprot_to_sym,
        gene_to_direct_go=dict(gene_to_direct_go),
        _anc_cache={},
    )


def load_gmt(gmt_path: Path, prefix: str = "") -> Dict[str, Set[str]]:
    sets: Dict[str, Set[str]] = {}
    with open(gmt_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            genes = {g.strip() for g in parts[2:] if g.strip()}
            if name and genes:
                key = f"{prefix}{name}" if prefix else name
                sets[key] = genes
    return sets


def load_expression_contrast(
    dataset_name: str,
    base_dir: Path = RAW_GENOMICS_DIR,
) -> pd.DataFrame:
    """Load Broad Subramanian et al. (2005) expression matrix and compute exact SNR & Welch t-test.

    Supported `dataset_name`:
      - `p53_wt`: P53 NCI-60 (17 WT vs 33 MUT), positive = WT-upregulated
      - `leukemia_aml`: Leukemia (24 AML vs 24 ALL), positive = AML-upregulated
      - `leukemia_all`: Leukemia (24 ALL vs 24 AML), positive = ALL-upregulated
    """
    if dataset_name == "p53_wt":
        gct_p = base_dir / "broad_gsea" / "P53_collapsed_symbols.gct"
        cls_p = base_dir / "broad_gsea" / "P53.cls"
        pos_cls = "WT"
    elif dataset_name == "leukemia_aml":
        gct_p = base_dir / "broad_gsea" / "Leukemia_collapsed_symbols.gct"
        cls_p = base_dir / "broad_gsea" / "Leukemia.cls"
        pos_cls = "AML"
    elif dataset_name == "leukemia_all":
        gct_p = base_dir / "broad_gsea" / "Leukemia_collapsed_symbols.gct"
        cls_p = base_dir / "broad_gsea" / "Leukemia.cls"
        pos_cls = "ALL"
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name}")

    lines = gct_p.read_text(encoding="utf-8", errors="replace").splitlines()
    genes: List[str] = []
    mat: List[List[float]] = []
    for l in lines[3:]:
        if not l.strip():
            continue
        parts = l.split("\t")
        sym = parts[0].strip()
        if not sym:
            continue
        genes.append(sym)
        mat.append([float(x) for x in parts[2:]])
    X = np.asarray(mat, dtype=np.float64)

    cls_lines = [l.strip() for l in cls_p.read_text().splitlines() if l.strip()]
    labels = cls_lines[2].split()
    pos_mask = np.array([l == pos_cls for l in labels], dtype=bool)
    neg_mask = ~pos_mask

    mu1 = X[:, pos_mask].mean(axis=1)
    mu0 = X[:, neg_mask].mean(axis=1)
    # Exact Broad GSEA minimum-SD floor (20% of |mean|)
    sd1 = np.maximum(X[:, pos_mask].std(axis=1, ddof=1), 0.2 * np.abs(mu1))
    sd0 = np.maximum(X[:, neg_mask].std(axis=1, ddof=1), 0.2 * np.abs(mu0))
    snr = (mu1 - mu0) / (sd1 + sd0 + 1e-8)
    tstat, pval = stats.ttest_ind(X[:, pos_mask], X[:, neg_mask], axis=1, equal_var=False)
    tstat = np.nan_to_num(tstat, nan=0.0)
    pval = np.nan_to_num(pval, nan=1.0)

    df = pd.DataFrame(
        {
            "gene_symbol": genes,
            "snr": snr,
            "tstat": tstat,
            "pval": pval,
            "mean_pos": mu1,
            "mean_neg": mu0,
        }
    )
    # Drop duplicate symbols keeping highest |snr|
    df["abs_snr"] = df["snr"].abs()
    df = df.sort_values("abs_snr", ascending=False).drop_duplicates("gene_symbol").drop(columns=["abs_snr"])
    df = df.sort_values("gene_symbol").reset_index(drop=True)
    return df


@dataclass
class ParsedGOCAMData:
    """Structured relational tables parsed from all 1,520 human GO-CAM JSON models."""

    n_models: int
    n_activities: int
    n_causal_edges: int
    gene_activities: Dict[str, List[Dict[str, Any]]]
    activity_edges: Dict[str, List[Dict[str, Any]]]
    model_gene_sets: Dict[str, Set[str]]
    gocam_feature_gene_sets: Dict[str, Set[str]]


def parse_human_gocams(
    go_archive: GOArchive,
    base_dir: Path = RAW_GENOMICS_DIR,
) -> ParsedGOCAMData:
    """Parse all production Homo sapiens GO-CAM JSON models into activities + directed causal edges."""
    gocam_dir = base_dir / "gocam_human_json"
    files = sorted(gocam_dir.glob("*.json"))

    gene_activities: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    activity_edges: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    model_gene_sets: Dict[str, Set[str]] = {}
    gocam_feature_gene_sets: Dict[str, Set[str]] = defaultdict(set)

    n_models = 0
    n_activities = 0
    n_causal_edges = 0

    for fp in files:
        m = json.loads(fp.read_text(encoding="utf-8"))
        n_models += 1
        mid = str(m.get("id", fp.stem)).replace("gomodel:", "")
        raw_title = str(m.get("title") or mid).replace("\n", " ").strip()
        clean_title = _clean_token(raw_title, max_len=56)

        acts_by_id: Dict[str, Dict[str, Any]] = {}
        out_edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        in_edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

        for act in m.get("activities", []):
            aid = str(act.get("id", ""))
            if not aid:
                continue
            n_activities += 1
            eb = act.get("enabled_by") or {}
            eb_type = "protein_complex" if "Complex" in str(eb.get("type", "")) else "gene_product"
            syms: List[str] = []
            t0 = eb.get("term")
            if t0 in go_archive.uniprot_to_sym:
                syms.append(go_archive.uniprot_to_sym[t0])
            for hp in eb.get("has_part") or []:
                mt = hp.get("term") if isinstance(hp, dict) else hp
                if mt in go_archive.uniprot_to_sym:
                    syms.append(go_archive.uniprot_to_sym[mt])
            syms = sorted(set(syms))

            mf_id = (act.get("molecular_function") or {}).get("term")
            bp_id = (act.get("part_of") or {}).get("term")
            cc_id = (act.get("occurs_in") or {}).get("term")

            mf_slim = go_archive.map_to_slim(mf_id, MF_SLIM_ORDERED, "mf_other")
            bp_slim = go_archive.map_to_slim(bp_id, BP_SLIM_ORDERED, "bp_other")
            cc_slim = go_archive.map_to_slim(cc_id, CC_SLIM_ORDERED, "cc_unspecified")

            acts_by_id[aid] = {
                "aid": aid,
                "model_id": mid,
                "model_title": clean_title,
                "symbols": syms,
                "enablement": eb_type,
                "mf_id": mf_id or "",
                "bp_id": bp_id or "",
                "cc_id": cc_id or "",
                "mf_slim": mf_slim,
                "bp_slim": bp_slim,
                "cc_slim": cc_slim,
            }

            for ca in act.get("causal_associations") or []:
                pred = RO_PREDICATE_MAP.get(str(ca.get("predicate", "")), "causal_other")
                tgt = str(ca.get("downstream_activity", ""))
                if tgt:
                    out_edges[aid].append((pred, tgt))
                    in_edges[tgt].append((pred, aid))
                    n_causal_edges += 1

        # Assemble model gene set and per-gene activity/edge rows
        m_genes: Set[str] = set()
        for aid, info in acts_by_id.items():
            outs = out_edges.get(aid, [])
            ins = in_edges.get(aid, [])
            out_preds = {p for p, _ in outs}
            in_preds = {p for p, _ in ins}

            if outs and ins:
                causal_role = "causal_hub"
            elif "direct_pos_reg" in out_preds or "indirect_pos_reg" in out_preds or "upstream_pos_effect" in out_preds:
                causal_role = "upstream_activator"
            elif "direct_neg_reg" in out_preds or "indirect_neg_reg" in out_preds or "upstream_neg_effect" in out_preds:
                causal_role = "upstream_inhibitor"
            elif "provides_input" in out_preds:
                causal_role = "upstream_input_provider"
            elif "direct_pos_reg" in in_preds or "indirect_pos_reg" in in_preds:
                causal_role = "downstream_activated"
            elif "direct_neg_reg" in in_preds or "indirect_neg_reg" in in_preds:
                causal_role = "downstream_inhibited"
            elif outs:
                causal_role = "upstream_other"
            elif ins:
                causal_role = "downstream_other"
            else:
                causal_role = "isolated_activity"

            act_edges_list: List[Dict[str, Any]] = []
            for pred, tgt_id in outs:
                partner = acts_by_id.get(tgt_id)
                if partner is None:
                    continue
                act_edges_list.append(
                    {
                        "direction": "outgoing_to_target",
                        "relation": pred,
                        "partner_mf": partner["mf_slim"],
                        "partner_bp": partner["bp_slim"],
                        "partner_cc": partner["cc_slim"],
                        "partner_enablement": partner["enablement"],
                    }
                )
            for pred, src_id in ins:
                partner = acts_by_id.get(src_id)
                if partner is None:
                    continue
                act_edges_list.append(
                    {
                        "direction": "incoming_from_reg",
                        "relation": pred,
                        "partner_mf": partner["mf_slim"],
                        "partner_bp": partner["bp_slim"],
                        "partner_cc": partner["cc_slim"],
                        "partner_enablement": partner["enablement"],
                    }
                )

            for sym in info["symbols"]:
                m_genes.add(sym)
                unique_aid = f"{aid}__{sym}"
                rec = {
                    "unique_aid": unique_aid,
                    "model_id": mid,
                    "enablement": info["enablement"],
                    "mf_slim": info["mf_slim"],
                    "bp_slim": info["bp_slim"],
                    "cc_slim": info["cc_slim"],
                    "causal_role": causal_role,
                    "n_out_edges": len(outs),
                    "n_in_edges": len(ins),
                    "n_total_edges": len(outs) + len(ins),
                }
                gene_activities[sym].append(rec)
                activity_edges[unique_aid] = act_edges_list

                # Populate flat GO-CAM gene sets for GSEA / SEGS / Hedwig parity!
                gocam_feature_gene_sets[f"GOCAM_MF:{info['mf_slim']}"].add(sym)
                gocam_feature_gene_sets[f"GOCAM_BP:{info['bp_slim']}"].add(sym)
                gocam_feature_gene_sets[f"GOCAM_CC:{info['cc_slim']}"].add(sym)
                gocam_feature_gene_sets[f"GOCAM_ROLE:{causal_role}"].add(sym)
                gocam_feature_gene_sets[f"GOCAM_ENABLE:{info['enablement']}"].add(sym)
                gocam_feature_gene_sets[f"GOCAM_ACT:{info['mf_slim']}_IN_{info['cc_slim']}"].add(sym)
                gocam_feature_gene_sets[f"GOCAM_ACT:{info['bp_slim']}_IN_{info['cc_slim']}"].add(sym)
                for e in act_edges_list:
                    gocam_feature_gene_sets[f"GOCAM_EDGE:{e['direction']}__{e['relation']}"].add(sym)
                    gocam_feature_gene_sets[
                        f"GOCAM_CAUSAL:{e['direction']}__{e['relation']}__{e['partner_mf']}"
                    ].add(sym)
                    gocam_feature_gene_sets[
                        f"GOCAM_CAUSAL_BP:{e['direction']}__{e['relation']}__{e['partner_bp']}"
                    ].add(sym)

        if len(m_genes) >= 3:
            model_gene_sets[f"GOCAM_MODEL:{clean_title}"] = m_genes

    return ParsedGOCAMData(
        n_models=n_models,
        n_activities=n_activities,
        n_causal_edges=n_causal_edges,
        gene_activities=dict(gene_activities),
        activity_edges=dict(activity_edges),
        model_gene_sets=model_gene_sets,
        gocam_feature_gene_sets=dict(gocam_feature_gene_sets),
    )


def build_real_genomics_benchmark(
    dataset_name: str,
    representation: str,
    *,
    go_archive: GOArchive,
    gocam_data: ParsedGOCAMData,
    c2_sets: Dict[str, Set[str]],
    reactome_sets: Dict[str, Set[str]],
    cohort_mode: str = "gocam_covered",
    top_pos_frac: Optional[float] = None,
    pval_thresh: float = 0.05,
    max_go_terms_per_gene: int = 18,
    max_activities_per_gene: int = 6,
    max_edges_per_activity: int = 4,
    base_dir: Path = RAW_GENOMICS_DIR,
) -> Tuple[RelationalDataset, pd.DataFrame, Dict[str, Set[str]]]:
    """Build a RelationalDataset + gene metadata + flat gene-set dict for GSEA/SEGS/Hedwig/RelSQ.

    Args:
      dataset_name: 'p53_wt', 'leukemia_aml', or 'leukemia_all'
      representation:
        - 'standard_go_reactome': ontology-closed GO + Reactome + C2 (1-hop annotations table)
        - 'gocam_structured': 3-table relational GO-CAM (genes -> gocam_activities -> gocam_causal_edges)
        - 'combined_go_gocam': standard GO/Reactome + structured GO-CAMs together
      cohort_mode:
        - 'gocam_covered': restrict to genes present in >=1 production human GO-CAM (~1,550 genes)
          so standard GO vs. GO-CAMs are compared on the EXACT same genes!
        - 'full_genome': all microarray genes with >=1 GO/Reactome annotation (~9,000 genes)
    """
    expr_df = load_expression_contrast(dataset_name, base_dir=base_dir)
    if cohort_mode == "gocam_covered":
        expr_df = expr_df[expr_df["gene_symbol"].isin(gocam_data.gene_activities)].reset_index(drop=True)
    elif cohort_mode == "full_genome":
        annotated = set(go_archive.gene_to_direct_go.keys()) | set(gocam_data.gene_activities.keys())
        expr_df = expr_df[expr_df["gene_symbol"].isin(annotated)].reset_index(drop=True)
    else:
        raise ValueError(f"Unknown cohort_mode: {cohort_mode}")

    # Define binary differential-expression target y strictly from expression statistics
    if top_pos_frac is not None:
        thr = float(np.quantile(expr_df["snr"].to_numpy(), 1.0 - top_pos_frac))
        y = (expr_df["snr"].to_numpy() >= thr).astype(np.int64)
    else:
        y = ((expr_df["pval"].to_numpy() < pval_thresh) & (expr_df["tstat"].to_numpy() > 0)).astype(np.int64)
        # If very sparse (<5% positives, e.g. subtle P53), use top-10% SNR as standard SD binary target
        if y.mean() < 0.05:
            thr = float(np.quantile(expr_df["snr"].to_numpy(), 0.90))
            y = (expr_df["snr"].to_numpy() >= thr).astype(np.int64)

    expr_df = expr_df.copy()
    expr_df["gene_id"] = np.arange(len(expr_df), dtype=np.int64)
    expr_df["y"] = y
    cohort_syms = set(expr_df["gene_symbol"].tolist())
    n_genes = len(expr_df)

    # Precompute ontology-closed GO terms + Reactome + C2 sets filtered to cohort
    go_term_to_genes: Dict[str, Set[str]] = defaultdict(set)
    for sym in cohort_syms:
        for direct_go in go_archive.gene_to_direct_go.get(sym, ()):
            for anc in go_archive.ancestors(direct_go):
                go_term_to_genes[anc].add(sym)

    min_sup = max(10, int(0.008 * n_genes))
    max_sup = int(0.35 * n_genes)

    informative_go: Dict[str, Set[str]] = {}
    for gid, gset in go_term_to_genes.items():
        if min_sup <= len(gset) <= max_sup and gid in go_archive.term_names:
            informative_go[gid] = gset

    # Rank GO terms by mid-level specificity (preferring support 15..250) for compact relational serialization
    go_sorted = sorted(
        informative_go.keys(),
        key=lambda t: (abs(len(informative_go[t]) - max(30, int(0.05 * n_genes))), t),
    )
    # Keep up to 400 top informative GO terms across BP/MF/CC for crisp annotations table
    keep_go_ids = set(go_sorted[:400])

    # Build flat gene_sets dict for GSEA / SEGS / Hedwig
    flat_gene_sets: Dict[str, Set[str]] = {}
    if representation in ("standard_go_reactome", "combined_go_gocam"):
        for gid in informative_go:
            nm = _clean_token(go_archive.term_names[gid], max_len=42)
            flat_gene_sets[f"{gid}__{nm}"] = informative_go[gid]
        for pname, gset in reactome_sets.items():
            ov = gset & cohort_syms
            if min_sup <= len(ov) <= max_sup:
                flat_gene_sets[f"REACTOME:{_clean_token(pname, 46)}"] = ov
        for pname, gset in c2_sets.items():
            ov = gset & cohort_syms
            if min_sup <= len(ov) <= max_sup:
                flat_gene_sets[f"C2:{_clean_token(pname, 46)}"] = ov

    if representation in ("gocam_structured", "combined_go_gocam"):
        for fname, gset in gocam_data.gocam_feature_gene_sets.items():
            ov = gset & cohort_syms
            if min_sup <= len(ov) <= max_sup:
                flat_gene_sets[fname] = ov
        for mname, gset in gocam_data.model_gene_sets.items():
            ov = gset & cohort_syms
            if max(5, min_sup // 2) <= len(ov) <= max_sup:
                flat_gene_sets[mname] = ov

    # Target table
    genes_df = expr_df[["gene_id", "gene_symbol", "y"]].copy()
    tables: Dict[str, pd.DataFrame] = {"genes": genes_df}
    table_specs: Dict[str, TableSpec] = {
        "genes": TableSpec(
            name="genes",
            primary_key="gene_id",
            feature_columns=[],
        )
    }
    fks: List[ForeignKey] = []

    # 1. Standard GO + Reactome + C2 annotations table
    if representation in ("standard_go_reactome", "combined_go_gocam"):
        # Build per-gene Reactome & C2 maps (top 300 informative pathways)
        reac_valid = [
            (f"REACTOME_{_clean_token(k, 38)}", v & cohort_syms)
            for k, v in reactome_sets.items()
            if min_sup <= len(v & cohort_syms) <= max_sup
        ]
        reac_valid.sort(key=lambda kv: (-len(kv[1]), kv[0]))
        reac_by_gene: Dict[str, List[str]] = defaultdict(list)
        for pname, gset in reac_valid[:220]:
            for g in gset:
                reac_by_gene[g].append(pname)

        c2_valid = [
            (f"C2_{_clean_token(k, 38)}", v & cohort_syms)
            for k, v in c2_sets.items()
            if min_sup <= len(v & cohort_syms) <= max_sup
        ]
        c2_by_gene: Dict[str, List[str]] = defaultdict(list)
        for pname, gset in c2_valid[:180]:
            for g in gset:
                c2_by_gene[g].append(pname)

        ann_rows: List[Dict[str, Any]] = []
        aid = 0
        for _, row in genes_df.iterrows():
            gid_int = int(row["gene_id"])
            sym = str(row["gene_symbol"])
            # Select up to max_go_terms_per_gene most informative (smallest support) GO terms in keep_go_ids
            g_terms = [
                t for t in keep_go_ids if sym in informative_go[t]
            ]
            g_terms.sort(key=lambda t: (len(informative_go[t]), t))
            for t in g_terms[:max_go_terms_per_gene]:
                ns = go_archive.term_ns.get(t, "go")[:3]
                nm = _clean_token(go_archive.term_names[t], max_len=34)
                ann_rows.append(
                    {
                        "ann_id": aid,
                        "gene_id": gid_int,
                        "term": f"{t.replace(':', '_')}_{nm}",
                        "source": f"go_{ns}",
                    }
                )
                aid += 1
            for p in reac_by_gene.get(sym, [])[:6]:
                ann_rows.append({"ann_id": aid, "gene_id": gid_int, "term": p, "source": "reactome"})
                aid += 1
            for p in c2_by_gene.get(sym, [])[:4]:
                ann_rows.append({"ann_id": aid, "gene_id": gid_int, "term": p, "source": "msigdb_c2"})
                aid += 1

        if not ann_rows:
            ann_rows.append({"ann_id": 0, "gene_id": 0, "term": "none", "source": "none"})
        tables["annotations"] = pd.DataFrame(ann_rows)
        table_specs["annotations"] = TableSpec(
            name="annotations",
            primary_key="ann_id",
            feature_columns=["term"],
        )
        fks.append(ForeignKey("annotations", "gene_id", "genes", "gene_id"))

    # 2. Structured 2-hop GO-CAM tables: genes -> gocam_activities -> gocam_causal_edges
    if representation in ("gocam_structured", "combined_go_gocam"):
        act_rows: List[Dict[str, Any]] = []
        edge_rows: List[Dict[str, Any]] = []
        act_pk = 0
        edge_pk = 0
        for _, row in genes_df.iterrows():
            gid_int = int(row["gene_id"])
            sym = str(row["gene_symbol"])
            acts = gocam_data.gene_activities.get(sym, [])
            # Prefer activities with richest causal context (highest edge count) when capping per gene
            acts_sorted = sorted(acts, key=lambda a: (-a["n_total_edges"], a["unique_aid"]))
            for a in acts_sorted[:max_activities_per_gene]:
                cur_aid = act_pk
                act_rows.append(
                    {
                        "act_id": cur_aid,
                        "gene_id": gid_int,
                        "enablement": a["enablement"],
                        "mf_slim": a["mf_slim"],
                        "bp_slim": a["bp_slim"],
                        "cc_slim": a["cc_slim"],
                        "causal_role": a["causal_role"],
                        "n_out_edges": int(a["n_out_edges"]),
                        "n_in_edges": int(a["n_in_edges"]),
                    }
                )
                act_pk += 1
                edges = gocam_data.activity_edges.get(a["unique_aid"], [])
                # Deduplicate identical edge signatures on the same activity
                seen_esig: Set[Tuple[str, str, str, str]] = set()
                kept = 0
                for e in edges:
                    esig = (e["direction"], e["relation"], e["partner_mf"], e["partner_bp"])
                    if esig in seen_esig:
                        continue
                    seen_esig.add(esig)
                    edge_rows.append(
                        {
                            "edge_id": edge_pk,
                            "act_id": cur_aid,
                            "direction": e["direction"],
                            "relation": e["relation"],
                            "partner_mf": e["partner_mf"],
                            "partner_bp": e["partner_bp"],
                            "partner_cc": e["partner_cc"],
                            "partner_enablement": e["partner_enablement"],
                        }
                    )
                    edge_pk += 1
                    kept += 1
                    if kept >= max_edges_per_activity:
                        break

        if not act_rows:
            act_rows.append(
                {
                    "act_id": 0,
                    "gene_id": 0,
                    "enablement": "none",
                    "mf_slim": "none",
                    "bp_slim": "none",
                    "cc_slim": "none",
                    "causal_role": "none",
                    "n_out_edges": 0,
                    "n_in_edges": 0,
                }
            )
        if not edge_rows:
            edge_rows.append(
                {
                    "edge_id": 0,
                    "act_id": 0,
                    "direction": "none",
                    "relation": "none",
                    "partner_mf": "none",
                    "partner_bp": "none",
                    "partner_cc": "none",
                    "partner_enablement": "none",
                }
            )

        tables["gocam_activities"] = pd.DataFrame(act_rows)
        table_specs["gocam_activities"] = TableSpec(
            name="gocam_activities",
            primary_key="act_id",
            feature_columns=["enablement", "mf_slim", "bp_slim", "cc_slim", "causal_role", "n_out_edges", "n_in_edges"],
        )
        fks.append(ForeignKey("gocam_activities", "gene_id", "genes", "gene_id"))

        tables["gocam_causal_edges"] = pd.DataFrame(edge_rows)
        table_specs["gocam_causal_edges"] = TableSpec(
            name="gocam_causal_edges",
            primary_key="edge_id",
            feature_columns=["direction", "relation", "partner_mf", "partner_bp", "partner_cc"],
        )
        fks.append(ForeignKey("gocam_causal_edges", "act_id", "gocam_activities", "act_id"))

    # Also store ontology parent DAG for SEGS & Official Hedwig 0.3.1 on standard GO!
    go_dag_sub: Dict[str, List[str]] = {}
    for gid in keep_go_ids:
        ps = [p for p in go_archive.direct_parents.get(gid, ()) if p in keep_go_ids]
        if ps:
            nm = _clean_token(go_archive.term_names[gid], max_len=34)
            go_dag_sub[f"{gid.replace(':', '_')}_{nm}"] = [
                f"{p.replace(':', '_')}_{_clean_token(go_archive.term_names[p], 34)}" for p in ps
            ]

    schema = DatasetSchema(
        name=f"{dataset_name}__{representation}__{cohort_mode}",
        task_type="classification",
        target_table="genes",
        target_column="y",
        tables=table_specs,
        foreign_keys=fks,
        ground_truth={
            "dataset_name": dataset_name,
            "representation": representation,
            "cohort_mode": cohort_mode,
            "n_genes": n_genes,
            "n_pos": int(y.sum()),
            "pos_rate": float(y.mean()),
            "go_dag_edges": go_dag_sub,
            "gocam_stats": {
                "n_models": gocam_data.n_models,
                "n_activities": gocam_data.n_activities,
                "n_causal_edges": gocam_data.n_causal_edges,
            },
        },
    )
    ds = RelationalDataset(schema=schema, tables=tables)
    return ds, expr_df, flat_gene_sets
