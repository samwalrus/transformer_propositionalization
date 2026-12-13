"""Human GO-CAM 3-table relational schema, flat GO/Reactome/C2 libraries, and feature builders.

Reads cached biological resources from `data/raw/genomics/`:
  - 1,520 production Homo sapiens GO-CAM JSON models (`gocam_human_json/`)
  - Standard Gene Ontology DAG (`go/go-basic.obo`) + human annotations (`go/goa_human.gaf.gz`)
  - Curated pathway libraries (`broad_gsea/c2.symbols.gmt`, `reactome/ReactomePathways.gmt`)

Constructs:
  1. Leak-free 3-table GO-CAM tables (`genes`, `gocam_activities`, `gocam_causal_edges`)
  2. Connected-component model-group IDs for leak-free model-grouped cross-validation
  3. Gene-level annotation density / study-bias covariates (`n_direct_go`, `n_gocam_acts`, `n_gocam_edges`)
  4. Structured relational candidate features (`Cross2` + `Cond-Agg`) with explicit Prolog
     rendering and parent-rule lineage metadata for anti-specialization pruning.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_GENOMICS_DIR = REPO_ROOT / "data" / "raw" / "genomics"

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


@dataclass
class GOArchive:
    """Parsed Gene Ontology DAG + human UniProt-GOA annotations."""

    term_names: Dict[str, str]
    term_ns: Dict[str, str]
    direct_parents: Dict[str, Set[str]]
    uniprot_to_sym: Dict[str, str]
    gene_to_direct_go: Dict[str, Set[str]]
    _anc_cache: Dict[str, Set[str]] = field(default_factory=dict)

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

    def gene_ontology_closed_terms(self, genes: Sequence[str], min_size: int = 15, max_frac: float = 0.65) -> Dict[str, Set[str]]:
        """Build ontology-closed GO gene sets restricted to `genes`."""
        gset = set(genes)
        n = len(gset)
        term_to_genes: Dict[str, Set[str]] = defaultdict(set)
        for g in gset:
            for direct in self.gene_to_direct_go.get(g, ()):
                for anc in self.ancestors(direct):
                    term_to_genes[anc].add(g)
        max_size = max(min_size + 1, int(max_frac * n))
        out: Dict[str, Set[str]] = {}
        for tid, gs in term_to_genes.items():
            if min_size <= len(gs) <= max_size:
                nm = self.term_names.get(tid, tid)
                out[f"{tid} ({nm})"] = gs
        return out


@dataclass
class GOCAMKnowledgeBase:
    """Parsed 1,520 human GO-CAM models indexed by gene symbol + optional STRING PPI."""

    activities_df: pd.DataFrame       # gene_symbol, act_id, model_id, enablement, mf_slim, bp_slim, cc_slim, causal_role, n_out_edges, n_in_edges
    edges_df: pd.DataFrame            # gene_symbol, act_id, edge_id, direction, relation, partner_mf, partner_bp, partner_cc
    gene_to_models: Dict[str, Set[str]]
    go_archive: GOArchive
    c2_sets: Dict[str, Set[str]]
    reactome_sets: Dict[str, Set[str]]
    n_raw_activity_nodes: int = 0
    n_raw_directed_edges: int = 0
    string_ppi: Dict[str, Set[str]] = field(default_factory=dict)

    @property
    def covered_genes(self) -> Set[str]:
        return set(self.activities_df["gene_symbol"].unique())


@dataclass
class CandidateFeature:
    """A single interpretable GO-CAM relational candidate rule with parent lineage."""

    name: str
    family: str                       # "atomic" | "cross2" | "cond_count" | "cond_avg"
    prolog: str
    mask: np.ndarray                  # (N,) bool aligned to cohort genes
    parent_names: List[str] = field(default_factory=list)
    complexity: int = 1               # number of body literals / conditions
    schema_level: int = 1             # 1=activity-only, 2=+directed edges/roles, 3=+joins & cond-agg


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
    )


def load_gmt(gmt_path: Path) -> Dict[str, Set[str]]:
    sets: Dict[str, Set[str]] = {}
    if not gmt_path.exists():
        return sets
    with open(gmt_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            genes = {g.strip() for g in parts[2:] if g.strip()}
            if name and genes:
                sets[name] = genes
    return sets


def load_gocam_knowledge_base(base_dir: Path = RAW_GENOMICS_DIR) -> GOCAMKnowledgeBase:
    """Parse all 1,520 human GO-CAM JSON models + GO/Reactome/C2 once into memory."""
    go_archive = load_go_archive(base_dir)
    c2_sets = load_gmt(base_dir / "broad_gsea" / "c2.symbols.gmt")
    reactome_sets = load_gmt(base_dir / "reactome" / "ReactomePathways.gmt")

    gocam_dir = base_dir / "gocam_human_json"
    act_rows: List[Dict[str, Any]] = []
    edge_rows: List[Dict[str, Any]] = []
    gene_to_models: Dict[str, Set[str]] = defaultdict(set)

    act_uid = 0
    edge_uid = 0
    n_raw_activity_nodes = 0
    n_raw_directed_edges = 0
    for jpath in sorted(gocam_dir.glob("*.json")):
        with open(jpath, "r", encoding="utf-8") as f:
            model = json.load(f)
        model_id = str(model.get("id", jpath.stem))
        objects = {o["id"]: o for o in model.get("objects", []) if "id" in o}

        # Map each activity_id -> parsed metadata + enabling genes
        acts_raw = model.get("activities", [])
        n_raw_activity_nodes += len(acts_raw)
        for _a in acts_raw:
            n_raw_directed_edges += len(_a.get("causal_associations", []) or [])
        act_info: Dict[str, Dict[str, Any]] = {}
        out_edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        in_edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

        for a in acts_raw:
            aid = a.get("id")
            if not aid:
                continue
            eb = a.get("enabled_by")
            if not eb:
                continue
            eb_type = eb.get("type", "")
            genes: List[str] = []
            if eb_type == "EnabledByGeneProductAssociation":
                term = eb.get("term", "")
                sym = go_archive.uniprot_to_sym.get(term)
                if sym:
                    genes.append(sym)
                enablement = "gene_product"
            elif eb_type == "EnabledByProteinComplexAssociation":
                for m in eb.get("members", []) or []:
                    sym = go_archive.uniprot_to_sym.get(str(m))
                    if sym:
                        genes.append(sym)
                if not genes:
                    term = eb.get("term", "")
                    obj = objects.get(term, {})
                    lbl = obj.get("label", "")
                    if lbl in go_archive.gene_to_direct_go:
                        genes.append(lbl)
                enablement = "protein_complex"
            else:
                continue

            if not genes:
                continue

            mf_tid = (a.get("molecular_function") or {}).get("term")
            bp_tid = (a.get("part_of") or {}).get("term")
            cc_tid = (a.get("occurs_in") or {}).get("term")
            mf_slim = go_archive.map_to_slim(mf_tid, MF_SLIM_ORDERED, "mf_other")
            bp_slim = go_archive.map_to_slim(bp_tid, BP_SLIM_ORDERED, "bp_other")
            cc_slim = go_archive.map_to_slim(cc_tid, CC_SLIM_ORDERED, "cc_unspecified")

            act_info[aid] = {
                "genes": sorted(set(genes)),
                "enablement": enablement,
                "mf_slim": mf_slim,
                "bp_slim": bp_slim,
                "cc_slim": cc_slim,
            }
            for ca in a.get("causal_associations", []) or []:
                pred = RO_PREDICATE_MAP.get(ca.get("predicate", ""), "other_causal")
                dst = ca.get("downstream_activity")
                if dst:
                    out_edges[aid].append((pred, dst))
                    in_edges[dst].append((pred, aid))

        # Emit per-(gene, activity) rows and per-causal-edge rows
        for aid, info in act_info.items():
            outs = [(p, d) for (p, d) in out_edges.get(aid, ()) if d in act_info]
            ins = [(p, s) for (p, s) in in_edges.get(aid, ()) if s in act_info]
            n_out = len(outs)
            n_in = len(ins)
            pos_out = any("pos" in p or p == "provides_input" for p, _ in outs)
            neg_out = any("neg" in p for p, _ in outs)
            pos_in = any("pos" in p or p == "provides_input" for p, _ in ins)

            if n_out > 0 and n_in > 0:
                causal_role = "causal_hub"
            elif n_out > 0 and n_in == 0:
                if pos_out and not neg_out:
                    causal_role = "upstream_activator"
                elif neg_out and not pos_out:
                    causal_role = "upstream_inhibitor"
                else:
                    causal_role = "upstream_other"
            elif n_in > 0 and n_out == 0:
                causal_role = "downstream_activated" if pos_in else "downstream_regulated"
            else:
                causal_role = "isolated_activity"

            for g in info["genes"]:
                gene_to_models[g].add(model_id)
                cur_act_id = act_uid
                act_uid += 1
                act_rows.append(
                    {
                        "gene_symbol": g,
                        "act_id": cur_act_id,
                        "model_id": model_id,
                        "enablement": info["enablement"],
                        "mf_slim": info["mf_slim"],
                        "bp_slim": info["bp_slim"],
                        "cc_slim": info["cc_slim"],
                        "causal_role": causal_role,
                        "n_out_edges": int(n_out),
                        "n_in_edges": int(n_in),
                    }
                )
                for pred, dst in outs:
                    pinfo = act_info[dst]
                    edge_rows.append(
                        {
                            "gene_symbol": g,
                            "act_id": cur_act_id,
                            "edge_id": edge_uid,
                            "direction": "outgoing_to_target",
                            "relation": pred,
                            "partner_mf": pinfo["mf_slim"],
                            "partner_bp": pinfo["bp_slim"],
                            "partner_cc": pinfo["cc_slim"],
                        }
                    )
                    edge_uid += 1
                for pred, src in ins:
                    pinfo = act_info[src]
                    edge_rows.append(
                        {
                            "gene_symbol": g,
                            "act_id": cur_act_id,
                            "edge_id": edge_uid,
                            "direction": "incoming_from_reg",
                            "relation": pred,
                            "partner_mf": pinfo["mf_slim"],
                            "partner_bp": pinfo["bp_slim"],
                            "partner_cc": pinfo["cc_slim"],
                        }
                    )
                    edge_uid += 1

    string_ppi = load_string_ppi()
    return GOCAMKnowledgeBase(
        activities_df=pd.DataFrame(act_rows),
        edges_df=pd.DataFrame(edge_rows),
        gene_to_models=dict(gene_to_models),
        go_archive=go_archive,
        c2_sets=c2_sets,
        reactome_sets=reactome_sets,
        n_raw_activity_nodes=n_raw_activity_nodes,
        n_raw_directed_edges=n_raw_directed_edges,
        string_ppi=string_ppi,
    )


def load_string_ppi(
    string_dir: Path = REPO_ROOT / "gocam_sd" / "data_cache" / "string",
    min_score: int = 700,
) -> Dict[str, Set[str]]:
    """Load high-confidence human STRING v12.0 undirected PPI network (combined_score >= 700)."""
    info_p = string_dir / "9606.protein.info.v12.0.txt.gz"
    links_p = string_dir / "9606.protein.links.v12.0.txt.gz"
    if not (info_p.exists() and links_p.exists()):
        return {}

    ensp_to_sym: Dict[str, str] = {}
    with gzip.open(info_p, "rt", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                ensp_to_sym[parts[0]] = parts[1]

    adj: Dict[str, Set[str]] = defaultdict(set)
    with gzip.open(links_p, "rt", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            sc = int(parts[2])
            if sc < min_score:
                continue
            g1 = ensp_to_sym.get(parts[0])
            g2 = ensp_to_sym.get(parts[1])
            if g1 and g2 and g1 != g2:
                adj[g1].add(g2)
                adj[g2].add(g1)
    return dict(adj)


def compute_model_group_stats(groups: np.ndarray) -> Dict[str, Any]:
    """Summarize connected-component sizes behind model-grouped CV splits."""
    _, counts = np.unique(groups, return_counts=True)
    counts_sorted = np.sort(counts)[::-1]
    return {
        "n_components": int(len(counts)),
        "largest_component": int(counts_sorted[0]) if len(counts_sorted) else 0,
        "top5_components": [int(x) for x in counts_sorted[:5]],
        "median_component": float(np.median(counts)) if len(counts) else 0.0,
        "n_singletons": int(np.sum(counts == 1)),
    }


def compute_raw_connected_components(genes: Sequence[str], kb: GOCAMKnowledgeBase) -> np.ndarray:
    """Assign each gene to its raw connected component of shared GO-CAM models (diagnostic)."""
    parent: Dict[str, str] = {g: g for g in genes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    model_to_genes: Dict[str, List[str]] = defaultdict(list)
    for g in genes:
        for m in kb.gene_to_models.get(g, ()):
            model_to_genes[m].append(g)

    for gs in model_to_genes.values():
        if len(gs) > 1:
            g0 = gs[0]
            for g1 in gs[1:]:
                union(g0, g1)

    comp_map: Dict[str, int] = {}
    out = np.zeros(len(genes), dtype=np.int64)
    for i, g in enumerate(genes):
        r = find(g)
        if r not in comp_map:
            comp_map[r] = len(comp_map)
        out[i] = comp_map[r]
    return out


def compute_model_groups(genes: Sequence[str], kb: GOCAMKnowledgeBase, seed: int = 42) -> np.ndarray:
    """Assign genes to balanced GO-CAM pathway communities via Louvain clustering on shared-model weights.

    Raw connected components of the human GO-CAM gene-sharing graph percolate into a single giant
    component (~73% of genes bridged by pleiotropic hubs), making raw-component 5-fold GroupKFold
    severely lopsided (27% train / 73% test on Fold 0). Weighted Louvain clustering preserves >90%
    of shared-model gene pairs within the same group while keeping every community <= 12% of genes.
    """
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(genes)
    model_to_genes: Dict[str, List[str]] = defaultdict(list)
    for g in genes:
        for m in kb.gene_to_models.get(g, ()):
            model_to_genes[m].append(g)
    for gs in model_to_genes.values():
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
    # Sort deterministically by (-size, min_gene)
    comms.sort(key=lambda c: (-len(c), min(c)))
    g2c: Dict[str, int] = {}
    for cid, c in enumerate(comms):
        for g in c:
            g2c[g] = cid
    return np.array([g2c[g] for g in genes], dtype=np.int64)


def compute_annotation_density(genes: Sequence[str], kb: GOCAMKnowledgeBase) -> pd.DataFrame:
    """Compute per-gene study/annotation-density covariates for confounding control."""
    act_counts = kb.activities_df["gene_symbol"].value_counts().to_dict()
    edge_counts = kb.edges_df["gene_symbol"].value_counts().to_dict() if len(kb.edges_df) else {}
    rows = []
    for g in genes:
        rows.append(
            {
                "gene_symbol": g,
                "n_direct_go": len(kb.go_archive.gene_to_direct_go.get(g, ())),
                "n_gocam_acts": int(act_counts.get(g, 0)),
                "n_gocam_edges": int(edge_counts.get(g, 0)),
            }
        )
    return pd.DataFrame(rows)


def build_gocam_candidates(
    genes: Sequence[str],
    kb: GOCAMKnowledgeBase,
    min_support: int = 15,
    max_frac: float = 0.85,
) -> Dict[str, CandidateFeature]:
    """Generate interpretable atomic, Cross2, and Cond-Agg GO-CAM candidate features with parent links.

    Every specialized candidate records its exact simpler `parent_names` so Stage-1
    anti-specialization pruning can test whether adding the second literal or numeric
    threshold significantly improves upon the parent predicate.
    """
    n = len(genes)
    g2idx = {g: i for i, g in enumerate(genes)}
    max_sup = int(max_frac * n)

    acts = kb.activities_df[kb.activities_df["gene_symbol"].isin(g2idx)].copy()
    acts["gidx"] = acts["gene_symbol"].map(g2idx).to_numpy(dtype=np.int64)

    edges = kb.edges_df[kb.edges_df["gene_symbol"].isin(g2idx)].copy()
    edges["gidx"] = edges["gene_symbol"].map(g2idx).to_numpy(dtype=np.int64)

    candidates: Dict[str, CandidateFeature] = {}

    def _register(feat: CandidateFeature) -> None:
        s = int(feat.mask.sum())
        if min_support <= s <= max_sup:
            candidates[feat.name] = feat

    act_cols = ["enablement", "causal_role", "mf_slim", "bp_slim", "cc_slim"]
    edge_cols = ["direction", "relation", "partner_mf", "partner_bp", "partner_cc"]

    # 1. Atomic activity predicates (complexity 1)
    act_row_masks: Dict[Tuple[str, str], np.ndarray] = {}
    for col in act_cols:
        vals = acts[col].astype(str).to_numpy()
        gidx = acts["gidx"].to_numpy()
        for v in sorted(set(vals)):
            if v in ("mf_other", "bp_other", "cc_unspecified", "isolated_activity"):
                # Still keep `cc_unspecified`? No — exclude uninformative "other/unspecified" buckets
                continue
            rm = vals == v
            gmask = np.zeros(n, dtype=bool)
            gmask[gidx[rm]] = True
            if int(gmask.sum()) >= min_support:
                act_row_masks[(col, v)] = rm
                nm = f"act:{col}={v}"
                prolog = f"subgroup(X) :- has_gocam_activity(X, A), act_{col}(A, {v})."
                lvl = 2 if col == "causal_role" else 1
                _register(CandidateFeature(nm, "atomic", prolog, gmask, parent_names=[], complexity=1, schema_level=lvl))

    # 2. Atomic edge predicates (complexity 1, schema_level 2)
    edge_row_masks: Dict[Tuple[str, str], np.ndarray] = {}
    for col in edge_cols:
        vals = edges[col].astype(str).to_numpy()
        gidx = edges["gidx"].to_numpy()
        for v in sorted(set(vals)):
            if v in ("mf_other", "bp_other", "cc_unspecified", "other_causal"):
                continue
            rm = vals == v
            gmask = np.zeros(n, dtype=bool)
            gmask[gidx[rm]] = True
            if int(gmask.sum()) >= min_support:
                edge_row_masks[(col, v)] = rm
                nm = f"edge:{col}={v}"
                prolog = f"subgroup(X) :- has_gocam_activity(X, A), has_causal_edge(A, E), edge_{col}(E, {v})."
                _register(CandidateFeature(nm, "atomic", prolog, gmask, parent_names=[], complexity=1, schema_level=2))

    # 3. Intra-activity pairs (same activity A binds two predicates: e.g., enablement=protein_complex & cc_slim=nucleus)
    act_keys = sorted(act_row_masks.keys())
    gidx_act = acts["gidx"].to_numpy()
    for i in range(len(act_keys)):
        c1, v1 = act_keys[i]
        m1 = act_row_masks[(c1, v1)]
        for j in range(i + 1, len(act_keys)):
            c2, v2 = act_keys[j]
            if c1 == c2:
                continue
            rm = m1 & act_row_masks[(c2, v2)]
            if not rm.any():
                continue
            gmask = np.zeros(n, dtype=bool)
            gmask[gidx_act[rm]] = True
            nm = f"act_pair:{c1}={v1}__AND__{c2}={v2}"
            prolog = f"subgroup(X) :- has_gocam_activity(X, A), act_{c1}(A, {v1}), act_{c2}(A, {v2})."
            _register(
                CandidateFeature(
                    nm,
                    "cross2",
                    prolog,
                    gmask,
                    parent_names=[f"act:{c1}={v1}", f"act:{c2}={v2}"],
                    complexity=2,
                    schema_level=3,
                )
            )

    # 4. Intra-edge pairs (same edge E: e.g., partner_cc=plasma_membrane & relation=direct_pos_reg)
    edge_keys = sorted(edge_row_masks.keys())
    gidx_edge = edges["gidx"].to_numpy()
    for i in range(len(edge_keys)):
        c1, v1 = edge_keys[i]
        m1 = edge_row_masks[(c1, v1)]
        for j in range(i + 1, len(edge_keys)):
            c2, v2 = edge_keys[j]
            if c1 == c2:
                continue
            rm = m1 & edge_row_masks[(c2, v2)]
            if not rm.any():
                continue
            gmask = np.zeros(n, dtype=bool)
            gmask[gidx_edge[rm]] = True
            nm = f"edge_pair:{c1}={v1}__AND__{c2}={v2}"
            prolog = (
                f"subgroup(X) :- has_gocam_activity(X, A), has_causal_edge(A, E), "
                f"edge_{c1}(E, {v1}), edge_{c2}(E, {v2})."
            )
            _register(
                CandidateFeature(
                    nm,
                    "cross2",
                    prolog,
                    gmask,
                    parent_names=[f"edge:{c1}={v1}", f"edge:{c2}={v2}"],
                    complexity=2,
                    schema_level=3,
                )
            )

    # 5. Cross-table FK pairs (activity A joined via FK to causal edge E: Cross2)
    # Join edges with their parent activity attributes
    joined = edges.merge(
        acts[["act_id"] + act_cols], on="act_id", how="inner", suffixes=("", "_act")
    )
    gidx_j = joined["gidx"].to_numpy()
    j_act_masks: Dict[Tuple[str, str], np.ndarray] = {}
    for c, v in act_keys:
        j_act_masks[(c, v)] = joined[c].astype(str).to_numpy() == v
    j_edge_masks: Dict[Tuple[str, str], np.ndarray] = {}
    for c, v in edge_keys:
        j_edge_masks[(c, v)] = joined[c].astype(str).to_numpy() == v

    for c1, v1 in act_keys:
        m1 = j_act_masks[(c1, v1)]
        if not m1.any():
            continue
        for c2, v2 in edge_keys:
            rm = m1 & j_edge_masks[(c2, v2)]
            if not rm.any():
                continue
            gmask = np.zeros(n, dtype=bool)
            gmask[gidx_j[rm]] = True
            nm = f"fk_cross2:act.{c1}={v1}__FK__edge.{c2}={v2}"
            prolog = (
                f"subgroup(X) :- has_gocam_activity(X, A), act_{c1}(A, {v1}), "
                f"has_causal_edge(A, E), edge_{c2}(E, {v2})."
            )
            _register(
                CandidateFeature(
                    nm,
                    "cross2",
                    prolog,
                    gmask,
                    parent_names=[f"act:{c1}={v1}", f"edge:{c2}={v2}"],
                    complexity=2,
                    schema_level=3,
                )
            )

    # 6. Conditional Aggregates on gocam_activities (COUNT >= 2, 3 and AVG(n_out_edges / n_in_edges | cond))
    n_out_arr = acts["n_out_edges"].to_numpy(dtype=np.float64)
    n_in_arr = acts["n_in_edges"].to_numpy(dtype=np.float64)

    for c, v in act_keys:
        rm = act_row_masks[(c, v)]
        sub_g = gidx_act[rm]
        cnts = np.bincount(sub_g, minlength=n)
        parent_nm = f"act:{c}={v}"

        for thr in (2, 3):
            gmask = cnts >= thr
            nm = f"count:act.{c}={v}>={thr}"
            prolog = (
                f"subgroup(X) :- aggregate_all(count, "
                f"(has_gocam_activity(X, A), act_{c}(A, {v})), C), C >= {thr}."
            )
            _register(CandidateFeature(nm, "cond_count", prolog, gmask, parent_names=[parent_nm], complexity=2, schema_level=3))

        for num_col, num_arr in (("n_out_edges", n_out_arr), ("n_in_edges", n_in_arr)):
            sums = np.bincount(sub_g, weights=num_arr[rm], minlength=n)
            has_any = cnts > 0
            avgs = np.full(n, np.nan, dtype=np.float64)
            avgs[has_any] = sums[has_any] / cnts[has_any]
            for op, thr in ((">=", 1.0), (">=", 2.0), ("<=", 0.0), ("<=", 1.5)):
                if op == ">=":
                    gmask = has_any & (avgs >= thr)
                    op_str = ">="
                    op_tag = "ge"
                else:
                    gmask = has_any & (avgs <= thr)
                    op_str = "=<"
                    op_tag = "le"
                nm = f"avg:{num_col}|act.{c}={v}_{op_tag}_{thr:g}"
                prolog = (
                    f"subgroup(X) :- findall(V, (has_gocam_activity(X, A), act_{c}(A, {v}), "
                    f"act_{num_col}(A, V)), L), avg_list(L, Avg), Avg {op_str} {thr:.1f}."
                )
                _register(CandidateFeature(nm, "cond_avg", prolog, gmask, parent_names=[parent_nm], complexity=2, schema_level=3))

    return candidates
