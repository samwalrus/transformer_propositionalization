"""SEGS (Trajkovski, Lavrac, & Tolar 2008) and Official Hedwig 0.3.1 (Vavpetic & Lavrac 2013)
Semantic Subgroup Discovery Baselines for Ontology-Guided Genomics Benchmarks.

Provides:
  1. `run_official_hedwig_baseline`: exports the gene annotations and explicit GO `is_a` DAG
     ontology into Official Hedwig 0.3.1's native TSV+CSV format, runs Official Hedwig's
     top-down semantic beam search with WRAcc + Fisher exact test / FDR validation on train_idx,
     and evaluates discovered ontology rules strictly out-of-sample on test_idx.
  2. `run_segs_baseline`: faithful implementation of SEGS (Search for Enriched Gene Sets,
     Trajkovski et al., JBI 2008): ontology-closed GO + KEGG + PPI-neighbor intersections
     scored by Fisher's exact test + WRAcc with Benjamini-Hochberg FDR control.
"""

from __future__ import annotations

import itertools
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.segs_genomics import GO_ONTOLOGY_PARENTS, get_go_ancestors
from sqrt_sd.metrics.subgroup import wracc


def _build_gene_term_sets(
    dataset: RelationalDataset,
    include_ontology_closure: bool = True,
) -> Tuple[List[Set[str]], List[str], np.ndarray]:
    """Collect ontology-closed GO + KEGG + PPI atomic term sets per gene."""
    genes_df = dataset.tables["genes"]
    n = len(genes_df)
    y = genes_df["y"].to_numpy(dtype=np.int64)
    gene_terms: List[Set[str]] = [set() for _ in range(n)]

    if "go_annotations" in dataset.tables:
        for row in dataset.tables["go_annotations"].itertuples(index=False):
            g = int(row.gene_id)
            lf = str(row.go_leaf)
            if include_ontology_closure:
                for anc in get_go_ancestors(lf):
                    if anc not in ("GO_biological_process", "GO_molecular_function"):
                        gene_terms[g].add(anc)
            else:
                gene_terms[g].add(lf)

    if "kegg_pathways" in dataset.tables:
        for row in dataset.tables["kegg_pathways"].itertuples(index=False):
            gene_terms[int(row.gene_id)].add(str(row.pathway))

    if "ppi_partners" in dataset.tables:
        for row in dataset.tables["ppi_partners"].itertuples(index=False):
            g = int(row.gene_id)
            gene_terms[g].add(f"INTERACTS_{row.partner_pathway}")
            gene_terms[g].add(f"INTERACTS_druggable_{row.partner_druggable}")

    all_terms = sorted({t for s in gene_terms for t in s})
    return gene_terms, all_terms, y


def run_segs_baseline(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    max_conjuncts: int = 2,
    min_support: int = 15,
    fdr_alpha: float = 0.05,
) -> Dict[str, Any]:
    """SEGS (Trajkovski, Lavrac, & Tolar 2008): ontology-closed GO x KEGG x INTERACTS
    intersection search scored by Fisher's exact test + WRAcc with BH-FDR filtering.
    """
    t0 = time.perf_counter()
    gene_terms, all_terms, y_all = _build_gene_term_sets(dataset, include_ontology_closure=True)
    n_total = len(y_all)

    # Precompute bitmasks per term over all genes
    term_masks: Dict[str, np.ndarray] = {}
    for term in all_terms:
        m = np.array([term in gene_terms[i] for i in range(n_total)], dtype=bool)
        if int(m[train_idx].sum()) >= min_support:
            term_masks[term] = m

    y_tr = y_all[train_idx]
    y_te = y_all[test_idx]
    n_tr = len(y_tr)
    n_pos_tr = int(y_tr.sum())

    # Evaluate 1-term and 2-term (and up to max_conjuncts) intersections on train_idx
    candidates: List[Tuple[Tuple[str, ...], float, float, np.ndarray]] = []
    valid_terms = sorted(term_masks.keys())

    # 1-term sets
    for term in valid_terms:
        m_tr = term_masks[term][train_idx]
        cov = int(m_tr.sum())
        if cov < min_support or cov > n_tr - 5:
            continue
        tp = int((m_tr & (y_tr == 1)).sum())
        fp = cov - tp
        fn = n_pos_tr - tp
        tn = (n_tr - n_pos_tr) - fp
        _, pval = fisher_exact([[tp, fp], [fn, tn]], alternative="greater")
        w = wracc(y_tr.astype(np.float64), m_tr.astype(np.float64))
        candidates.append(((term,), float(w), float(pval), term_masks[term]))

    # 2-term intersections (SEGS core: GO AND KEGG, GO AND INTERACTS, etc.)
    if max_conjuncts >= 2:
        for t1, t2 in itertools.combinations(valid_terms, 2):
            # Skip redundant ancestor/descendant pair
            if t1 in get_go_ancestors(t2) or t2 in get_go_ancestors(t1):
                continue
            m_both = term_masks[t1] & term_masks[t2]
            m_tr = m_both[train_idx]
            cov = int(m_tr.sum())
            if cov < min_support or cov > n_tr - 5:
                continue
            tp = int((m_tr & (y_tr == 1)).sum())
            fp = cov - tp
            fn = n_pos_tr - tp
            tn = (n_tr - n_pos_tr) - fp
            _, pval = fisher_exact([[tp, fp], [fn, tn]], alternative="greater")
            w = wracc(y_tr.astype(np.float64), m_tr.astype(np.float64))
            candidates.append(((t1, t2), float(w), float(pval), m_both))

    # Benjamini-Hochberg FDR adjustment on train_idx p-values
    candidates.sort(key=lambda c: c[2])
    m_tests = max(1, len(candidates))
    sig_cands = [
        c for rank, c in enumerate(candidates, 1) if c[2] <= (rank / m_tests) * fdr_alpha
    ]
    pool = sig_cands if sig_cands else candidates
    pool.sort(key=lambda c: (c[1], -c[2], -len(c[0])), reverse=True)

    if not pool:
        return {
            "backend": "segs_2008",
            "time_sec": round(time.perf_counter() - t0, 3),
            "num_tested_sets": len(candidates),
            "num_fdr_significant": len(sig_cands),
            "top1_test_wracc": 0.0,
            "top1_test_coverage": 0.0,
            "top1_test_fisher_p": 1.0,
            "rule": "<EMPTY>",
        }

    best_terms, best_tr_w, best_tr_p, best_mask = pool[0]
    m_te = best_mask[test_idx]
    tp_te = int((m_te & (y_te == 1)).sum())
    fp_te = int(m_te.sum()) - tp_te
    fn_te = int(y_te.sum()) - tp_te
    tn_te = int(len(y_te) - y_te.sum()) - fp_te
    _, p_te = fisher_exact([[tp_te, fp_te], [fn_te, tn_te]], alternative="greater")

    prolog_body = ", ".join(f"annotated(X, {t})" for t in best_terms)
    return {
        "backend": "segs_2008",
        "time_sec": round(time.perf_counter() - t0, 3),
        "num_tested_sets": len(candidates),
        "num_fdr_significant": len(sig_cands),
        "top1_test_wracc": float(wracc(y_te.astype(np.float64), m_te.astype(np.float64))),
        "top1_test_coverage": float(m_te.mean()),
        "top1_test_fisher_p": float(p_te),
        "rule": f"segs_enriched(X) :- {prolog_body}.",
        "terms": list(best_terms),
    }


def run_official_hedwig_baseline(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    beam: int = 8,
    depth: int = 2,
    support: float = 0.05,
    timeout_sec: int = 15,
) -> Dict[str, Any]:
    """Run Official Hedwig 0.3.1 (Vavpetic & Lavrac, 2013) directly on the GO `is_a` DAG
    and gene annotations inside an isolated subprocess with hard timeout, evaluating its
    top semantic rule strictly out-of-sample on test_idx.
    """
    import json
    import os
    import subprocess

    t0 = time.perf_counter()
    hedwig_root = Path(__file__).resolve().parents[3] / "third_party" / "hedwig"

    # Export leaf annotations (Hedwig performs ontological generalization itself via the TSV DAG!)
    gene_leaf_terms, _, y_all = _build_gene_term_sets(dataset, include_ontology_closure=False)
    gene_closed_terms, _, _ = _build_gene_term_sets(dataset, include_ontology_closure=True)
    direct_terms = sorted({t for s in gene_leaf_terms for t in s})

    de_rule_preds: List[List[str]] = []
    with tempfile.TemporaryDirectory(prefix="hedwig_segs_") as tmpdir:
        tmp = Path(tmpdir)
        ont_dir = tmp / "ontology"
        ont_dir.mkdir()

        tsv_lines = []
        for child, parents in GO_ONTOLOGY_PARENTS.items():
            p_clean = [p for p in parents if p not in ("GO_biological_process", "GO_molecular_function")]
            if p_clean:
                tsv_lines.append(f"{child}\t{'; '.join(p_clean)}")
        (ont_dir / "go_hierarchy.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

        csv_path = tmp / "train_genes.csv"
        header = "; ".join(["gene_id"] + direct_terms + ["class"])
        rows = [header]
        for idx in train_idx:
            g_terms = gene_leaf_terms[int(idx)]
            vals = ["1" if t in g_terms else "0" for t in direct_terms]
            cls = "DE" if int(y_all[int(idx)]) == 1 else "BG"
            rows.append("; ".join([f"g{int(idx)}"] + vals + [cls]))
        csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

        runner = tmp / "run_hw.py"
        runner.write_text(
            f"""import json, sys
sys.path.insert(0, {str(hedwig_root)!r})
import hedwig
kwargs = {{
    "bk_dir": {str(ont_dir)!r}, "data": {str(csv_path)!r}, "format": "csv",
    "output": None, "covered": None, "mode": "subgroups", "target": "DE",
    "score": "wracc", "negations": False, "alpha": 0.05, "adjust": "fdr",
    "FDR": 0.05, "leaves": False, "learner": "heuristic", "optimalsubclass": False,
    "uris": False, "beam": {beam}, "support": {support}, "depth": {depth},
    "nocache": True, "verbose": False,
}}
out = []
for tgt, rlist in hedwig.run(kwargs, cli=False):
    if str(tgt) == "DE":
        rlist = sorted(list(rlist), key=lambda r: float(r.score), reverse=True)
        for r in rlist:
            out.append([str(p.label).split("#")[-1].split("/")[-1] for p in r.predicates])
print("__HW__" + json.dumps(out))
""",
            encoding="utf-8",
        )
        try:
            cp = subprocess.run(
                [sys.executable, str(runner)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            for ln in cp.stdout.splitlines():
                if ln.startswith("__HW__"):
                    de_rule_preds = json.loads(ln[len("__HW__") :])
        except subprocess.TimeoutExpired:
            de_rule_preds = []

    y_te = y_all[test_idx]
    if not de_rule_preds:
        return {
            "backend": "official_hedwig_0.3.1",
            "time_sec": round(time.perf_counter() - t0, 3),
            "num_rules_found": 0,
            "top1_test_wracc": 0.0,
            "top1_test_coverage": 0.0,
            "set_union_wracc": 0.0,
            "rule": "<EMPTY>",
        }

    rule_masks_te: List[np.ndarray] = []
    rule_strs: List[str] = []
    for preds in de_rule_preds:
        m_te = np.array(
            [all(p in gene_closed_terms[int(i)] for p in preds) for i in test_idx],
            dtype=bool,
        )
        rule_masks_te.append(m_te)
        rule_strs.append("hedwig_DE(X) :- " + ", ".join(f"annotated(X, {p})" for p in preds) + ".")

    top1_m = rule_masks_te[0]
    union_m = np.logical_or.reduce(rule_masks_te)
    return {
        "backend": "official_hedwig_0.3.1",
        "time_sec": round(time.perf_counter() - t0, 3),
        "num_rules_found": len(de_rule_preds),
        "top1_test_wracc": float(wracc(y_te.astype(np.float64), top1_m.astype(np.float64))),
        "top1_test_coverage": float(top1_m.mean()),
        "set_union_wracc": float(wracc(y_te.astype(np.float64), union_m.astype(np.float64))),
        "rule": rule_strs[0],
        "all_rules": rule_strs[:5],
    }


def run_segs_on_gene_sets(
    gene_symbols: Sequence[str],
    y_all: np.ndarray,
    gene_sets: Dict[str, Set[str]],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    max_conjuncts: int = 2,
    min_support: int = 10,
    top_k_pair_pool: int = 80,
    fdr_alpha: float = 0.25,
) -> Dict[str, Any]:
    """SEGS (2008) over real ontology-closed GO / Reactome / C2 / GO-CAM gene sets.

    Evaluates all 1-term sets and pairwise intersections of the top_k_pair_pool
    highest-WRAcc training terms (strictly on train_idx), applies Fisher exact test +
    BH-FDR, and evaluates the top rule out-of-sample on test_idx.
    """
    t0 = time.perf_counter()
    y_arr = np.asarray(y_all, dtype=np.int64)
    y_tr = y_arr[train_idx]
    y_te = y_arr[test_idx]
    n_tr = len(y_tr)
    n_pos_tr = int(y_tr.sum())

    term_masks: Dict[str, np.ndarray] = {}
    for term, members in gene_sets.items():
        m = np.array([g in members for g in gene_symbols], dtype=bool)
        sup = int(m[train_idx].sum())
        if min_support <= sup <= n_tr - 5:
            term_masks[term] = m

    singles: List[Tuple[str, float, float, np.ndarray]] = []
    for term, m in term_masks.items():
        m_tr = m[train_idx]
        cov = int(m_tr.sum())
        tp = int((m_tr & (y_tr == 1)).sum())
        fp = cov - tp
        fn = n_pos_tr - tp
        tn = (n_tr - n_pos_tr) - fp
        _, pval = fisher_exact([[tp, fp], [fn, tn]], alternative="greater")
        w = float(wracc(y_tr.astype(np.float64), m_tr.astype(np.float64)))
        singles.append((term, w, float(pval), m))

    candidates: List[Tuple[Tuple[str, ...], float, float, np.ndarray]] = [
        ((t,), w, pv, m) for t, w, pv, m in singles
    ]

    if max_conjuncts >= 2 and len(singles) >= 2:
        # Pair top-WRAcc and lowest-p training terms (strictly train_idx!)
        singles_ranked = sorted(singles, key=lambda x: (-x[1], x[2]))[:top_k_pair_pool]
        for (t1, _, _, m1), (t2, _, _, m2) in itertools.combinations(singles_ranked, 2):
            m_both = m1 & m2
            m_tr = m_both[train_idx]
            cov = int(m_tr.sum())
            if cov < min_support or cov == int(m1[train_idx].sum()) or cov == int(m2[train_idx].sum()):
                continue
            tp = int((m_tr & (y_tr == 1)).sum())
            fp = cov - tp
            fn = n_pos_tr - tp
            tn = (n_tr - n_pos_tr) - fp
            _, pval = fisher_exact([[tp, fp], [fn, tn]], alternative="greater")
            w = float(wracc(y_tr.astype(np.float64), m_tr.astype(np.float64)))
            candidates.append(((t1, t2), w, float(pval), m_both))

    if not candidates:
        return {
            "backend": "segs_2008",
            "time_sec": round(time.perf_counter() - t0, 3),
            "top1_test_wracc": 0.0,
            "top1_test_coverage": 0.0,
            "top1_test_fisher_p": 1.0,
            "top1_train_fdr": 1.0,
            "rule": "<EMPTY>",
            "terms": [],
            "top5": [],
        }

    pvals = np.array([c[2] for c in candidates], dtype=np.float64)
    order = np.argsort(pvals)
    q = pvals[order] * len(pvals) / np.arange(1, len(pvals) + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    qvals = np.empty_like(pvals)
    qvals[order] = np.clip(q, 0.0, 1.0)

    scored = [(candidates[i][0], candidates[i][1], candidates[i][2], float(qvals[i]), candidates[i][3]) for i in range(len(candidates))]
    sig = [s for s in scored if s[3] <= fdr_alpha and s[1] > 0]
    pool = sig if sig else scored
    pool.sort(key=lambda s: (-s[1], s[2]))

    best_terms, best_tr_w, best_tr_p, best_tr_q, best_m = pool[0]
    te_m = best_m[test_idx]
    te_w = float(wracc(y_te.astype(np.float64), te_m.astype(np.float64)))
    a = int((te_m & (y_te == 1)).sum())
    b = int((te_m & (y_te == 0)).sum())
    c = int(((~te_m) & (y_te == 1)).sum())
    d = int(((~te_m) & (y_te == 0)).sum())
    _, te_p = fisher_exact([[a, b], [c, d]], alternative="greater")

    prolog_body = ", ".join(f"annotated(X, {t})" for t in best_terms)
    top5 = [
        {
            "terms": list(s[0]),
            "train_wracc": round(s[1], 4),
            "train_fdr": round(s[3], 4),
            "test_wracc": round(float(wracc(y_te.astype(np.float64), s[4][test_idx].astype(np.float64))), 4),
        }
        for s in pool[:5]
    ]
    return {
        "backend": "segs_2008",
        "time_sec": round(time.perf_counter() - t0, 3),
        "n_candidates": len(candidates),
        "n_fdr_sig": len(sig),
        "top1_train_wracc": float(best_tr_w),
        "top1_train_fdr": float(best_tr_q),
        "top1_test_wracc": te_w,
        "top1_test_coverage": float(te_m.mean()),
        "top1_test_fisher_p": float(te_p),
        "rule": f"segs_enriched(X) :- {prolog_body}.",
        "terms": list(best_terms),
        "top5": top5,
    }


def run_official_hedwig_on_gene_sets(
    gene_symbols: Sequence[str],
    y_all: np.ndarray,
    gene_sets: Dict[str, Set[str]],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    ontology_parents: Dict[str, List[str]] | None = None,
    max_terms: int = 80,
    beam: int = 8,
    depth: int = 2,
    support: float = 0.02,
    fdr: float = 0.25,
    timeout_sec: int = 20,
) -> Dict[str, Any]:
    """Run Official Hedwig 0.3.1 directly on real gene sets + optional GO is_a hierarchy."""
    import json
    import re
    import subprocess

    t0 = time.perf_counter()
    hedwig_root = Path(__file__).resolve().parents[3] / "third_party" / "hedwig"
    y_arr = np.asarray(y_all, dtype=np.int64)
    y_tr = y_arr[train_idx]
    y_te = y_arr[test_idx]

    # Pre-select top max_terms by training-split |WRAcc| so Hedwig's RDF graph stays fast & clean
    sanitized_to_orig: Dict[str, str] = {}
    scored_terms: List[Tuple[float, str, Set[str]]] = []
    for raw_t, members in gene_sets.items():
        m_tr = np.array([gene_symbols[i] in members for i in train_idx], dtype=bool)
        if int(m_tr.sum()) < max(8, int(support * len(train_idx))):
            continue
        w = float(wracc(y_tr.astype(np.float64), m_tr.astype(np.float64)))
        clean_t = re.sub(r"[^A-Za-z0-9_]+", "_", raw_t).strip("_")[:56]
        if not clean_t or clean_t[0].isdigit():
            clean_t = "T_" + clean_t
        if clean_t not in sanitized_to_orig:
            sanitized_to_orig[clean_t] = raw_t
            scored_terms.append((w, clean_t, members))

    scored_terms.sort(key=lambda x: -x[0])
    chosen = scored_terms[:max_terms]
    chosen_names = [c[1] for c in chosen]
    chosen_members = {c[1]: c[2] for c in chosen}

    if not chosen_names:
        return {
            "backend": "official_hedwig_0.3.1",
            "time_sec": round(time.perf_counter() - t0, 3),
            "num_rules_found": 0,
            "top1_test_wracc": 0.0,
            "top1_test_coverage": 0.0,
            "top1_test_fisher_p": 1.0,
            "rule": "<EMPTY>",
        }

    de_rule_preds: List[List[str]] = []
    with tempfile.TemporaryDirectory(prefix="hedwig_real_") as tmpdir:
        tmp = Path(tmpdir)
        ont_dir = tmp / "ontology"
        ont_dir.mkdir()

        tsv_lines: List[str] = []
        cset = set(chosen_names)
        linked_children: Set[str] = set()
        if ontology_parents:
            for child, parents in ontology_parents.items():
                c_clean = re.sub(r"[^A-Za-z0-9_]+", "_", child).strip("_")[:56]
                if c_clean in cset:
                    ps = [
                        re.sub(r"[^A-Za-z0-9_]+", "_", p).strip("_")[:56]
                        for p in parents
                    ]
                    ps = [p for p in ps if p in cset and p != c_clean]
                    if ps:
                        tsv_lines.append(f"{c_clean}\t{'; '.join(ps)}")
                        linked_children.add(c_clean)
        # Register every remaining term under its semantic namespace root so Hedwig's
        # top-down ontology beam search explores all candidate terms cleanly!
        root_members: Dict[str, Set[str]] = {}
        for clean_t in chosen_names:
            raw_t = sanitized_to_orig[clean_t]
            if raw_t.startswith("GO:"):
                rname = "ROOT_GO"
            elif raw_t.startswith("REACTOME:"):
                rname = "ROOT_REACTOME"
            elif raw_t.startswith("C2:"):
                rname = "ROOT_C2"
            elif raw_t.startswith("GOCAM_CAUSAL") or raw_t.startswith("GOCAM_EDGE"):
                rname = "ROOT_GOCAM_CAUSAL"
            elif raw_t.startswith("GOCAM_MODEL"):
                rname = "ROOT_GOCAM_MODEL"
            else:
                rname = "ROOT_GOCAM_ACT"
            root_members.setdefault(rname, set()).update(chosen_members[clean_t])
            if clean_t not in linked_children:
                tsv_lines.append(f"{clean_t}\t{rname}")
        (ont_dir / "hierarchy.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

        csv_path = tmp / "train_genes.csv"
        header = "; ".join(["gene_id"] + chosen_names + ["class"])
        rows = [header]
        for idx in train_idx:
            sym = gene_symbols[int(idx)]
            vals = ["1" if sym in chosen_members[t] else "0" for t in chosen_names]
            cls = "DE" if int(y_arr[int(idx)]) == 1 else "BG"
            rows.append("; ".join([f"g{int(idx)}"] + vals + [cls]))
        csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

        runner = tmp / "run_hw.py"
        runner.write_text(
            f"""import json, sys
sys.path.insert(0, {str(hedwig_root)!r})
import hedwig
kwargs = {{
    "bk_dir": {str(ont_dir)!r}, "data": {str(csv_path)!r}, "format": "csv",
    "output": None, "covered": None, "mode": "subgroups", "target": "DE",
    "score": "wracc", "negations": False, "alpha": 0.10, "adjust": "fdr",
    "FDR": {fdr}, "leaves": True, "learner": "heuristic", "optimalsubclass": False,
    "uris": False, "beam": {beam}, "support": {support}, "depth": {max(depth, 3)},
    "nocache": True, "verbose": False,
}}
out = []
for tgt, rlist in hedwig.run(kwargs, cli=False):
    if str(tgt) == "DE":
        rlist = sorted(list(rlist), key=lambda r: float(r.score), reverse=True)
        for r in rlist:
            out.append([str(p.label).split("#")[-1].split("/")[-1] for p in r.predicates])
print("__HW__" + json.dumps(out))
""",
            encoding="utf-8",
        )
        try:
            cp = subprocess.run(
                [sys.executable, str(runner)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            for ln in cp.stdout.splitlines():
                if ln.startswith("__HW__"):
                    de_rule_preds = json.loads(ln[len("__HW__") :])
        except subprocess.TimeoutExpired:
            de_rule_preds = []

    all_pred_members = {**chosen_members, **root_members}
    all_pred_orig = {**sanitized_to_orig, **{r: r for r in root_members}}

    valid_rules: List[Tuple[List[str], np.ndarray, str]] = []
    for preds in de_rule_preds:
        usable = [p for p in preds if p in all_pred_members]
        # Prefer concrete biological terms over pure root-only rules when available
        if not usable:
            continue
        m_te = np.array(
            [all(gene_symbols[int(i)] in all_pred_members[p] for p in usable) for i in test_idx],
            dtype=bool,
        )
        orig_names = [all_pred_orig[p] for p in usable]
        rstr = "hedwig_DE(X) :- " + ", ".join(f"annotated(X, {o})" for o in orig_names) + "."
        valid_rules.append((orig_names, m_te, rstr))
    # Prioritize rules containing at least one concrete (non-ROOT_) biological term
    concrete = [vr for vr in valid_rules if any(not o.startswith("ROOT_") for o in vr[0])]
    if concrete:
        valid_rules = concrete

    if not valid_rules:
        return {
            "backend": "official_hedwig_0.3.1",
            "time_sec": round(time.perf_counter() - t0, 3),
            "num_rules_found": 0,
            "top1_test_wracc": 0.0,
            "top1_test_coverage": 0.0,
            "top1_test_fisher_p": 1.0,
            "rule": "<EMPTY>",
            "all_rules": [],
        }

    _, top1_m, top1_str = valid_rules[0]
    a = int((top1_m & (y_te == 1)).sum())
    b = int((top1_m & (y_te == 0)).sum())
    c = int(((~top1_m) & (y_te == 1)).sum())
    d = int(((~top1_m) & (y_te == 0)).sum())
    _, te_p = fisher_exact([[a, b], [c, d]], alternative="greater")

    return {
        "backend": "official_hedwig_0.3.1",
        "time_sec": round(time.perf_counter() - t0, 3),
        "num_rules_found": len(valid_rules),
        "top1_test_wracc": float(wracc(y_te.astype(np.float64), top1_m.astype(np.float64))),
        "top1_test_coverage": float(top1_m.mean()),
        "top1_test_fisher_p": float(te_p),
        "rule": top1_str,
        "all_rules": [r[2] for r in valid_rules[:5]],
    }
