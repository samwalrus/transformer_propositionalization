"""Public bulk, large-N independent-donor, and donor-aware single-cell cohort loaders.

Every cohort returns an `ExpressionContrast` carrying:
  - `df`: gene-level summary (`gene_symbol`, `score`, `p_value`, `fdr_q`, `mean_expr`, `sd_expr`, `y`)
  - `X`: `(n_genes, n_units)` gene-by-biological-unit expression matrix (unbiasedly collapsed
         per gene by highest mean expression and averaged per donor when repeated regions/sections
         exist, so sample/donor-label permutation and 50/50 donor hold-out are strictly leak-free)
  - `sample_labels`: `(n_units,)` binary case/control vector (1 = case/stim, 0 = control)
  - `pair_ids`: optional `(n_units,)` integer pair IDs for paired-donor designs (sign-flip null)
  - `de_summary`: exact counts of genes tested, nominal one-sided p < 0.05, and BH-FDR < 0.05.

Uniform Target Definition (`y`):
  Across EVERY cohort, `y = 1` iff a gene lies in the top `top_pct` (default 15%) of directional
  t-statistics (with t > 0) among all tested genes on the platform (identical to SEGS/CSD top-k
  subgroup discovery). Genome-wide FDR-significant DE counts are reported alongside so readers
  can distinguish strongly powered cohorts from null/low-power cohorts.
"""

from __future__ import annotations

import gzip
import io
import re
import tarfile
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import io as sp_io
from scipy import sparse, stats

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_GENOMICS_DIR = REPO_ROOT / "data" / "raw" / "genomics"
COHORTS_DIR = REPO_ROOT / "gocam_sd" / "data_cache"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = q_ranked
    return out


def compute_directional_de(
    X: np.ndarray,
    labels: np.ndarray,
    direction: str = "up",
    pair_ids: Optional[np.ndarray] = None,
    top_pct: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized Welch (unpaired) or paired t-test + BH-FDR + uniform top-pct binary target `y`.

    Parameters
    ----------
    X : (G, N) float64 expression matrix (no all-NaN rows)
    labels : (N,) int binary (1 = pos/case, 0 = neg/ctrl)
    direction : "up" (pos > neg) or "down" (neg > pos)
    pair_ids : optional (N,) donor IDs when every donor has exactly one 1 and one 0 sample
    top_pct : fraction of tested genes labelled y = 1 (requires directional t > 0)

    Returns
    -------
    t_dir : (G,) directional t-statistic (>0 means enriched in target direction)
    p_two : (G,) two-sided p-value
    fdr_q : (G,) Benjamini-Hochberg FDR q-value
    y     : (G,) int64 binary target (top `top_pct` of t_dir with t_dir > 0)
    """
    lbl = np.asarray(labels, dtype=np.int8)
    if pair_ids is not None:
        pids = np.asarray(pair_ids)
        uniq = np.unique(pids)
        diffs = []
        for u in uniq:
            idx1 = np.where((pids == u) & (lbl == 1))[0]
            idx0 = np.where((pids == u) & (lbl == 0))[0]
            if len(idx1) > 0 and len(idx0) > 0:
                d = np.nanmean(X[:, idx1], axis=1) - np.nanmean(X[:, idx0], axis=1)
                diffs.append(d)
        D = np.column_stack(diffs)  # (G, n_pairs)
        n_p = D.shape[1]
        mu = np.nanmean(D, axis=1)
        sd = np.nanstd(D, axis=1, ddof=1)
        se = np.maximum(sd / np.sqrt(max(n_p, 1)), 1e-8)
        t_stat = np.nan_to_num(mu / se, nan=0.0)
        df_dof = max(1, n_p - 1)
        p_two = 2.0 * stats.t.sf(np.abs(t_stat), df=df_dof)
    else:
        X1 = X[:, lbl == 1]
        X0 = X[:, lbl == 0]
        n1 = np.sum(np.isfinite(X1), axis=1).astype(np.float64)
        n0 = np.sum(np.isfinite(X0), axis=1).astype(np.float64)
        m1 = np.nanmean(X1, axis=1)
        m0 = np.nanmean(X0, axis=1)
        v1 = np.nanvar(X1, axis=1, ddof=1)
        v0 = np.nanvar(X0, axis=1, ddof=1)
        s1 = v1 / np.maximum(n1, 1.0)
        s0 = v0 / np.maximum(n0, 1.0)
        se = np.sqrt(np.maximum(s1 + s0, 1e-12))
        t_stat = np.nan_to_num((m1 - m0) / se, nan=0.0)
        # Welch-Satterthwaite degrees of freedom
        num = (s1 + s0) ** 2
        den = (s1 ** 2) / np.maximum(n1 - 1.0, 1.0) + (s0 ** 2) / np.maximum(n0 - 1.0, 1.0)
        dof = np.clip(np.where(den > 1e-15, num / den, n1 + n0 - 2.0), 1.0, 1e6)
        p_two = 2.0 * stats.t.sf(np.abs(t_stat), df=dof)

    t_dir = t_stat if direction == "up" else -t_stat
    p_two = np.nan_to_num(p_two, nan=1.0)
    fdr_q = bh_fdr(p_two)

    thr = float(np.quantile(t_dir, 1.0 - top_pct))
    y = ((t_dir >= thr) & (t_dir > 0.0)).astype(np.int64)
    return t_dir, p_two, fdr_q, y


def compute_fast_t_only(
    X: np.ndarray,
    labels: np.ndarray,
    direction: str = "up",
    pair_ids: Optional[np.ndarray] = None,
    top_pct: float = 0.15,
    pair_diff_matrix: Optional[np.ndarray] = None,
    pair_signs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ultra-fast vectorized t-stat + top-pct binary `y` for sample-label permutations (<0.5 ms)."""
    if pair_diff_matrix is not None and pair_signs is not None:
        # Paired sign-flip permutation: D_perm = D * signs
        D = pair_diff_matrix * pair_signs[None, :]
        n_p = D.shape[1]
        mu = D.mean(axis=1)
        # Fast sample SD
        diff = D - mu[:, None]
        sd = np.sqrt(np.maximum(np.sum(diff * diff, axis=1) / max(1, n_p - 1), 1e-12))
        t_stat = mu / (sd / np.sqrt(n_p))
    else:
        lbl = labels == 1
        X1 = X[:, lbl]
        X0 = X[:, ~lbl]
        n1 = float(X1.shape[1])
        n0 = float(X0.shape[1])
        m1 = X1.mean(axis=1)
        m0 = X0.mean(axis=1)
        v1 = X1.var(axis=1, ddof=1)
        v0 = X0.var(axis=1, ddof=1)
        t_stat = (m1 - m0) / np.sqrt(np.maximum(v1 / n1 + v0 / n0, 1e-12))

    t_dir = t_stat if direction == "up" else -t_stat
    thr = float(np.quantile(t_dir, 1.0 - top_pct))
    y = ((t_dir >= thr) & (t_dir > 0.0)).astype(np.int64)
    return t_dir, y


@dataclass
class ExpressionContrast:
    """Standardized gene-level contrast + biological-unit expression matrix for resampling."""

    name: str
    domain: str
    description: str
    df: pd.DataFrame                       # gene_symbol, score, p_value, fdr_q, mean_expr, sd_expr, y
    n_pos_samples: int
    n_neg_samples: int
    de_method: str
    direction: str = "up"
    top_pct: float = 0.15
    X: Optional[np.ndarray] = None         # (n_genes, n_units) finite float64 aligned to df
    sample_labels: Optional[np.ndarray] = None  # (n_units,) int8 (1=pos, 0=neg)
    pair_ids: Optional[np.ndarray] = None       # (n_units,) int for paired designs
    de_summary: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""


def _build_contrast_from_matrix(
    name: str,
    domain: str,
    description: str,
    genes: Sequence[str],
    X: np.ndarray,
    labels: np.ndarray,
    de_method: str,
    direction: str = "up",
    pair_ids: Optional[np.ndarray] = None,
    top_pct: float = 0.15,
    notes: str = "",
) -> ExpressionContrast:
    # Impute any isolated NaNs with gene mean (label-independent!) so permutations are exact & fast
    X_clean = np.asarray(X, dtype=np.float64).copy()
    row_means = np.nanmean(X_clean, axis=1)
    row_means = np.nan_to_num(row_means, nan=0.0)
    nan_mask = ~np.isfinite(X_clean)
    if nan_mask.any():
        r_idx, c_idx = np.where(nan_mask)
        X_clean[r_idx, c_idx] = row_means[r_idx]

    mean_expr = X_clean.mean(axis=1)
    sd_expr = X_clean.std(axis=1, ddof=1) if X_clean.shape[1] > 1 else np.zeros(len(genes))
    t_dir, p_two, fdr_q, y = compute_directional_de(
        X_clean, labels, direction=direction, pair_ids=pair_ids, top_pct=top_pct
    )

    n_nom_p05_dir = int(((t_dir > 0) & (p_two < 0.05)).sum())
    n_fdr05_dir = int(((t_dir > 0) & (fdr_q < 0.05)).sum())
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())

    df = pd.DataFrame(
        {
            "gene_symbol": list(genes),
            "score": t_dir,
            "p_value": p_two,
            "fdr_q": fdr_q,
            "mean_expr": mean_expr,
            "sd_expr": sd_expr,
            "y": y,
        }
    )
    return ExpressionContrast(
        name=name,
        domain=domain,
        description=description,
        df=df,
        n_pos_samples=n_pos,
        n_neg_samples=n_neg,
        de_method=de_method,
        direction=direction,
        top_pct=top_pct,
        X=X_clean,
        sample_labels=np.asarray(labels, dtype=np.int8),
        pair_ids=np.asarray(pair_ids) if pair_ids is not None else None,
        de_summary={
            "n_genes_tested": int(len(genes)),
            "n_nom_p05_dir": n_nom_p05_dir,
            "pct_nom_p05_dir": round(100.0 * n_nom_p05_dir / max(1, len(genes)), 2),
            "n_fdr05_dir": n_fdr05_dir,
            "n_pos_units": n_pos,
            "n_neg_units": n_neg,
            "is_paired": bool(pair_ids is not None),
        },
        notes=notes,
    )


def _collapse_probes_unbiased(
    X_probes: np.ndarray,
    probe_syms: Sequence[str],
) -> Tuple[List[str], np.ndarray]:
    """Collapse multiple probes per HGNC symbol by HIGHEST MEAN EXPRESSION (100% label-free!)."""
    finite_frac = np.isfinite(X_probes).mean(axis=1)
    valid_rows = finite_frac >= 0.5
    X_v = X_probes[valid_rows, :]
    syms_v = [probe_syms[i] for i in np.where(valid_rows)[0]]
    row_means = np.nanmean(X_v, axis=1)
    row_means = np.nan_to_num(row_means, nan=-1e9)
    best_idx: Dict[str, Tuple[float, int]] = {}
    for i, sym in enumerate(syms_v):
        if not sym:
            continue
        m = float(row_means[i])
        prev = best_idx.get(sym)
        if prev is None or m > prev[0]:
            best_idx[sym] = (m, i)
    syms = sorted(best_idx.keys())
    idxs = [best_idx[s][1] for s in syms]
    return syms, X_v[idxs, :]


# ---------------------------------------------------------------------------
# 1. Broad GSEA Classic Microarray Cohorts
# ---------------------------------------------------------------------------
def _parse_gct_cls(gct_path: Path, cls_path: Path) -> Tuple[List[str], np.ndarray, List[str]]:
    with open(cls_path, "r", encoding="utf-8") as f:
        cls_lines = [ln.strip() for ln in f if ln.strip()]
    class_names = cls_lines[1].lstrip("#").strip().split()
    raw_labels = cls_lines[2].split()
    sample_labels = [
        class_names[int(tok)] if tok.isdigit() and int(tok) < len(class_names) else tok
        for tok in raw_labels
    ]
    gct = pd.read_csv(gct_path, sep="\t", skiprows=2)
    genes = gct.iloc[:, 0].astype(str).str.strip().tolist()
    X = gct.iloc[:, 2:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    return genes, X, sample_labels


def load_broad_contrast(name: str, top_pct: float = 0.15) -> ExpressionContrast:
    broad_raw = RAW_GENOMICS_DIR / "broad_gsea"
    broad_cache = COHORTS_DIR / "broad"
    specs = {
        "p53_wt": (
            broad_raw / "P53_collapsed_symbols.gct",
            broad_raw / "P53.cls",
            "WT", "MUT", "cancer",
            "NCI-60 P53 Wild-Type vs. Mutant (Subramanian 2005)",
        ),
        "leukemia_aml": (
            broad_raw / "Leukemia_collapsed_symbols.gct",
            broad_raw / "Leukemia.cls",
            "AML", "ALL", "cancer",
            "Golub Leukemia: AML vs. ALL (AML-up)",
        ),
        "leukemia_all": (
            broad_raw / "Leukemia_collapsed_symbols.gct",
            broad_raw / "Leukemia.cls",
            "ALL", "AML", "cancer",
            "Golub Leukemia: ALL vs. AML (ALL-up)",
        ),
        "diabetes_dm2": (
            broad_cache / "Diabetes_collapsed_symbols.gct",
            broad_cache / "Diabetes.cls",
            "DMT", "NGT", "metabolic",
            "Mootha Type-2 Diabetes vs. NGT Skeletal Muscle (null calibration)",
        ),
        "lung_boston": (
            broad_cache / "Lung_Boston_collapsed_symbols.gct",
            broad_cache / "Lung_Boston.cls",
            "D", "A", "cancer",
            "Bhattacharjee Lung Adenocarcinoma: Dead vs. Alive",
        ),
    }
    if name not in specs:
        raise ValueError(f"Unknown Broad cohort: {name}")
    gct_p, cls_p, pos_lbl, neg_lbl, domain, desc = specs[name]
    raw_genes, X_raw, sample_labels = _parse_gct_cls(gct_p, cls_p)
    pos_idx = [i for i, l in enumerate(sample_labels) if l == pos_lbl]
    neg_idx = [i for i, l in enumerate(sample_labels) if l == neg_lbl]
    keep = pos_idx + neg_idx
    X_sub = X_raw[:, keep]
    lbl = np.array([1] * len(pos_idx) + [0] * len(neg_idx), dtype=np.int8)

    if np.nanpercentile(X_sub, 99) > 50.0:
        X_sub = np.log2(np.maximum(X_sub, 1.0))

    genes, X_g = _collapse_probes_unbiased(X_sub, raw_genes)
    return _build_contrast_from_matrix(
        name=name,
        domain=domain,
        description=desc,
        genes=genes,
        X=X_g,
        labels=lbl,
        de_method="welch_t",
        direction="up",
        top_pct=top_pct,
    )


# ---------------------------------------------------------------------------
# 2. NCBI GEO Bulk & Large-N Independent-Donor Cohorts
# ---------------------------------------------------------------------------
def _load_geo_platform_map(annot_gz: Path) -> Dict[str, str]:
    probe_to_sym: Dict[str, str] = {}
    in_table = False
    header: List[str] = []
    sym_col = -1
    with gzip.open(annot_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_table = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_table:
                continue
            parts = line.rstrip("\n").split("\t")
            if not header:
                header = parts
                for i, h in enumerate(header):
                    if h.strip().lower() == "gene symbol":
                        sym_col = i
                        break
                continue
            if sym_col < 0 or len(parts) <= sym_col:
                continue
            pid = parts[0].strip()
            raw_sym = parts[sym_col].strip()
            if not raw_sym or raw_sym == "---":
                continue
            sym = raw_sym.split("///")[0].strip()
            if sym:
                probe_to_sym[pid] = sym
    return probe_to_sym


def _parse_geo_series_matrix(matrix_gz: Path) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    meta_rows: Dict[str, List[str]] = {}
    c1_idx = 0
    c2_idx = 0
    table_lines: List[str] = []
    in_table = False

    with gzip.open(matrix_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if line.startswith("!series_matrix_table_end"):
                break
            if in_table:
                table_lines.append(line)
            elif line.startswith("!Sample_"):
                parts = [p.strip().strip('"') for p in line.rstrip("\n").split("\t")]
                key = parts[0]
                if key == "!Sample_characteristics_ch1":
                    key = f"char_{c1_idx}"
                    c1_idx += 1
                elif key == "!Sample_characteristics_ch2":
                    key = f"ch2_{c2_idx}"
                    c2_idx += 1
                meta_rows[key] = parts[1:]

    expr_df = pd.read_csv(io.StringIO("".join(table_lines)), sep="\t", index_col=0)
    expr_df.index = expr_df.index.astype(str).str.strip().str.strip('"')
    n_samples = expr_df.shape[1]
    sample_meta: List[Dict[str, str]] = []
    for j in range(n_samples):
        rec = {k: (vals[j] if j < len(vals) else "") for k, vals in meta_rows.items()}
        sample_meta.append(rec)
    return expr_df, sample_meta


def _collapse_by_donor(
    X: np.ndarray,
    donor_keys: Sequence[str],
    labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Average repeated sections/regions per biological donor before DE (eliminates pseudoreplication)."""
    groups: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for j, (dk, lb) in enumerate(zip(donor_keys, labels)):
        groups[(dk, int(lb))].append(j)
    cols = []
    new_lbls = []
    for (dk, lb), idxs in sorted(groups.items()):
        cols.append(np.nanmean(X[:, idxs], axis=1))
        new_lbls.append(lb)
    return np.column_stack(cols), np.array(new_lbls, dtype=np.int8)


def load_geo_bulk_contrasts(
    cache_dir: Path = COHORTS_DIR / "geo",
    top_pct: float = 0.15,
) -> Tuple[List[ExpressionContrast], Dict[str, Any]]:
    """Load all GEO bulk & large-N independent-donor cohorts + GSE5281 multi-region audit."""
    gpl570 = _load_geo_platform_map(cache_dir / "GPL570.annot.gz")
    gpl4372 = _load_geo_platform_map(cache_dir / "GPL4372.annot.gz") if (cache_dir / "GPL4372.annot.gz").exists() else {}
    contrasts: List[ExpressionContrast] = []
    audits: Dict[str, Any] = {}

    def _prepare_gene_matrix(expr_df: pd.DataFrame, pmap: Dict[str, str]) -> Tuple[List[str], np.ndarray]:
        X_raw = expr_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if np.nanpercentile(X_raw, 99) > 50.0:
            X_raw = np.log2(np.maximum(X_raw, 1.0))
        syms = [pmap.get(str(pid), "") for pid in expr_df.index]
        return _collapse_probes_unbiased(X_raw, syms)

    # 1. Breast Cancer Discovery (GSE42568: 104 Tumor vs 17 Normal, GPL570)
    p = cache_dir / "GSE42568_series_matrix.txt.gz"
    if p.exists():
        edf, meta = _parse_geo_series_matrix(p)
        genes, X = _prepare_gene_matrix(edf, gpl570)
        pos = [j for j, m in enumerate(meta) if "breast cancer" in m.get("char_0", "").lower()]
        neg = [j for j, m in enumerate(meta) if "normal breast" in m.get("char_0", "").lower()]
        X_sub = X[:, pos + neg]
        lbl = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int8)
        contrasts.append(
            _build_contrast_from_matrix(
                "breast_gse42568_up", "cancer_large_n",
                "Breast Cancer Tumor vs. Normal (GSE42568, 104v17, GPL570)",
                genes, X_sub, lbl, "welch_t", "up", top_pct=top_pct,
                notes="Large-N independent donors; external replication pair with GSE10780",
            )
        )

    # 2. Breast Cancer Independent Replication (GSE10780: 185 sections -> 104 unique patients, GPL570)
    p = cache_dir / "GSE10780_series_matrix.txt.gz"
    if p.exists():
        edf, meta = _parse_geo_series_matrix(p)
        genes, X = _prepare_gene_matrix(edf, gpl570)
        pos = [j for j, m in enumerate(meta) if "invasive ductal carcinoma" in m.get("char_0", "").lower()]
        neg = [j for j, m in enumerate(meta) if "normal" in m.get("char_0", "").lower()]
        keep = pos + neg
        lbl_raw = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int8)
        # Collapse multiple sections from the same patient ID (e.g. N7369B3/B4/B5 -> N7369)
        pids = []
        for j in keep:
            t = meta[j].get("!Sample_title", f"S{j}")
            mm = re.match(r"^([NT]\d+)", t)
            pids.append(mm.group(1) if mm else t)
        X_pat, lbl_pat = _collapse_by_donor(X[:, keep], pids, lbl_raw)
        contrasts.append(
            _build_contrast_from_matrix(
                "breast_gse10780_up", "cancer_large_n",
                "Breast IDC vs. Normal (GSE10780, 32v72 patient-collapsed, GPL570)",
                genes, X_pat, lbl_pat, "donor_collapsed_welch_t", "up", top_pct=top_pct,
                notes=f"Collapsed {len(keep)} tissue sections to {len(lbl_pat)} unique patient specimens",
            )
        )

    # 3. Lung NSCLC Discovery (GSE19188: 91 Tumor vs 65 Healthy independent patients, GPL570)
    p = cache_dir / "GSE19188_series_matrix.txt.gz"
    if p.exists():
        edf, meta = _parse_geo_series_matrix(p)
        genes, X = _prepare_gene_matrix(edf, gpl570)
        pos = [j for j, m in enumerate(meta) if "tumor" in m.get("char_0", "").lower()]
        neg = [j for j, m in enumerate(meta) if "healthy" in m.get("char_0", "").lower()]
        X_sub = X[:, pos + neg]
        lbl = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int8)
        contrasts.append(
            _build_contrast_from_matrix(
                "lung_gse19188_up", "cancer_large_n",
                "NSCLC Tumor vs. Healthy Lung (GSE19188, 91v65, GPL570)",
                genes, X_sub, lbl, "welch_t", "up", top_pct=top_pct,
                notes="Large-N independent patients; external replication pair with GSE19804",
            )
        )

    # 4. Lung Adenocarcinoma Paired External Replication (GSE19804: 60 paired Tumor vs Normal, GPL570)
    p = cache_dir / "GSE19804_series_matrix.txt.gz"
    if p.exists():
        edf, meta = _parse_geo_series_matrix(p)
        genes, X = _prepare_gene_matrix(edf, gpl570)
        # Pair by trailing numeric patient ID in title ('Lung Cancer 102T' <-> 'Lung Normal 102N')
        by_pid: Dict[str, Dict[int, int]] = defaultdict(dict)
        for j, m in enumerate(meta):
            c0 = m.get("char_0", "").lower()
            t = m.get("!Sample_title", "")
            mm = re.search(r"(\d+)[NT]\b", t)
            if not mm:
                continue
            pid = mm.group(1)
            if "lung cancer" in c0:
                by_pid[pid][1] = j
            elif "normal" in c0:
                by_pid[pid][0] = j
        keep, lbls, pids = [], [], []
        for idx_p, (pid, d) in enumerate(sorted(by_pid.items())):
            if 1 in d and 0 in d:
                keep.extend([d[1], d[0]])
                lbls.extend([1, 0])
                pids.extend([idx_p, idx_p])
        contrasts.append(
            _build_contrast_from_matrix(
                "lung_gse19804_up", "cancer_large_n",
                "Paired Lung Adenocarcinoma Tumor vs. Normal (GSE19804, 60 paired donors, GPL570)",
                genes, X[:, keep], np.array(lbls, dtype=np.int8),
                "paired_donor_t", "up", pair_ids=np.array(pids, dtype=np.int64), top_pct=top_pct,
                notes="60 exact paired donors (sign-flip donor permutation null)",
            )
        )

    # 5. Colorectal Cancer Surgical Bulk (GSE20916: 36 surgical adenocarcinoma vs 17 surgical normal, GPL570)
    p = cache_dir / "GSE20916_series_matrix.txt.gz"
    if p.exists():
        edf, meta = _parse_geo_series_matrix(p)
        genes, X = _prepare_gene_matrix(edf, gpl570)
        pos = [
            j for j, m in enumerate(meta)
            if "adenocarcinoma" in m.get("char_0", "").lower() and "surgery" in m.get("char_2", "").lower()
        ]
        neg = [
            j for j, m in enumerate(meta)
            if "normal colon" in m.get("char_0", "").lower() and "surgery" in m.get("char_2", "").lower()
        ]
        X_sub = X[:, pos + neg]
        lbl = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int8)
        contrasts.append(
            _build_contrast_from_matrix(
                "colorectal_gse20916_up", "cancer",
                "Colorectal Adenocarcinoma vs. Normal Colon (GSE20916 surgical bulk, 36v17, GPL570)",
                genes, X_sub, lbl, "welch_t", "up", top_pct=top_pct,
                notes="Restricted strictly to surgical bulk specimens to prevent protocol batch confounding",
            )
        )

    # 6. Large-N Prefrontal Cortex AD & HD (GSE33000: 310 AD, 157 HD, 157 Ctrl = 624 independent donors!)
    p = cache_dir / "GSE33000_series_matrix.txt.gz"
    if p.exists() and gpl4372:
        edf, meta = _parse_geo_series_matrix(p)
        genes, X = _prepare_gene_matrix(edf, gpl4372)
        ad_idx = [j for j, m in enumerate(meta) if "alzheimer" in m.get("ch2_3", "").lower()]
        hd_idx = [j for j, m in enumerate(meta) if "huntington" in m.get("ch2_3", "").lower()]
        ct_idx = [j for j, m in enumerate(meta) if "non-demented" in m.get("ch2_3", "").lower()]
        if ad_idx and ct_idx:
            X_ad = X[:, ad_idx + ct_idx]
            lbl_ad = np.array([1] * len(ad_idx) + [0] * len(ct_idx), dtype=np.int8)
            for direc in ("up", "down"):
                contrasts.append(
                    _build_contrast_from_matrix(
                        f"ad_gse33000_{direc}", "neuro_large_n",
                        f"Alzheimer's Prefrontal Cortex vs. Control (GSE33000, 310v157 independent donors, AD-{direc})",
                        genes, X_ad, lbl_ad, "welch_t", direc, top_pct=top_pct,
                        notes="Single-region BA9 prefrontal cortex; 467 independent donors; external replication pair with GSE5281",
                    )
                )
        if hd_idx and ct_idx:
            X_hd = X[:, hd_idx + ct_idx]
            lbl_hd = np.array([1] * len(hd_idx) + [0] * len(ct_idx), dtype=np.int8)
            for direc in ("up", "down"):
                contrasts.append(
                    _build_contrast_from_matrix(
                        f"hd_gse33000_{direc}", "neuro_large_n",
                        f"Huntington's Prefrontal Cortex vs. Control (GSE33000, 157v157 independent donors, HD-{direc})",
                        genes, X_hd, lbl_hd, "welch_t", direc, top_pct=top_pct,
                        notes="Single-region BA9 prefrontal cortex; 314 independent donors",
                    )
                )

    # 7. Alzheimer's GSE5281 — DONOR-COLLAPSED across 6 brain regions (+ explicit pseudoreplication audit!)
    p = cache_dir / "GSE5281_series_matrix.txt.gz"
    if p.exists():
        edf, meta = _parse_geo_series_matrix(p)
        genes, X = _prepare_gene_matrix(edf, gpl570)
        pos = [j for j, m in enumerate(meta) if "alzheimer" in m.get("char_8", "").lower()]
        neg = [j for j, m in enumerate(meta) if "normal" in m.get("char_8", "").lower()]
        keep = pos + neg
        lbl_naive = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int8)
        # Cluster repeated brain regions per donor using (disease, sex, age)
        dkeys = [
            f"{meta[j].get('char_8','').strip().lower()}|{meta[j].get('char_9','').strip().lower()}|{meta[j].get('char_11','').strip().lower()}"
            for j in keep
        ]
        X_don, lbl_don = _collapse_by_donor(X[:, keep], dkeys, lbl_naive)
        # Audit multi-region pseudoreplication inflation!
        c_naive_up = _build_contrast_from_matrix("tmp_n", "n", "", genes, X[:, keep], lbl_naive, "naive", "up", top_pct=top_pct)
        c_don_up = _build_contrast_from_matrix(
            "ad_gse5281_donor_up", "neurodegeneration",
            "Alzheimer's Brain Donor-Collapsed (GSE5281, 30v13 donors across 6 regions, AD-up)",
            genes, X_don, lbl_don, "donor_collapsed_welch_t", "up", top_pct=top_pct,
            notes="Collapsed 161 multi-region samples into 43 unique (disease,sex,age) donor profiles",
        )
        c_don_dn = _build_contrast_from_matrix(
            "ad_gse5281_donor_down", "neurodegeneration",
            "Alzheimer's Brain Donor-Collapsed (GSE5281, 30v13 donors across 6 regions, AD-down)",
            genes, X_don, lbl_don, "donor_collapsed_welch_t", "down", top_pct=top_pct,
            notes="Collapsed 161 multi-region samples into 43 unique (disease,sex,age) donor profiles",
        )
        audits["gse5281_multiregion_audit"] = {
            "n_samples_naive": int(len(keep)),
            "n_donors_collapsed": int(len(lbl_don)),
            "n_ad_donors": int((lbl_don == 1).sum()),
            "n_ctrl_donors": int((lbl_don == 0).sum()),
            "n_fdr05_up_naive_161samples": c_naive_up.de_summary["n_fdr05_dir"],
            "n_fdr05_up_donor_43donors": c_don_up.de_summary["n_fdr05_dir"],
            "fdr05_inflation_factor": round(
                c_naive_up.de_summary["n_fdr05_dir"] / max(1, c_don_up.de_summary["n_fdr05_dir"]), 2
            ),
        }
        contrasts.extend([c_don_up, c_don_dn])

    # 8. Parkinson's Substantia Nigra Bulk (GSE7621: 16 PD vs 9 Control, GPL570)
    p = cache_dir / "GSE7621_series_matrix.txt.gz"
    if p.exists():
        edf, meta = _parse_geo_series_matrix(p)
        genes, X = _prepare_gene_matrix(edf, gpl570)
        pos = [j for j, m in enumerate(meta) if "parkinson" in m.get("char_0", "").lower()]
        neg = [j for j, m in enumerate(meta) if "control" in m.get("char_0", "").lower()]
        X_sub = X[:, pos + neg]
        lbl = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int8)
        for direc in ("down", "up"):
            contrasts.append(
                _build_contrast_from_matrix(
                    f"pd_gse7621_{direc}", "neurodegeneration",
                    f"Parkinson's Substantia Nigra PD vs. Control (GSE7621, 16v9, PD-{direc})",
                    genes, X_sub, lbl, "welch_t", direc, top_pct=top_pct,
                )
            )

    return contrasts, audits


# ---------------------------------------------------------------------------
# 3. Real Human Single-Cell RNA-seq (Kang et al. 2018, GSE96583, 8 Paired Donors)
# ---------------------------------------------------------------------------
def load_kang2018_single_cell_contrasts(
    cache_dir: Path = COHORTS_DIR / "single_cell",
    cell_types: Sequence[str] = ("CD14+ Monocytes", "CD4 T cells", "B cells", "NK cells"),
    top_pct: float = 0.15,
) -> Tuple[List[ExpressionContrast], Dict[str, Any]]:
    sc_dir = cache_dir / "gse96583"
    meta_p = sc_dir / "GSE96583_batch2.total.tsne.df.tsv.gz"
    genes_p = sc_dir / "GSE96583_batch2.genes.tsv.gz"
    raw_tar = sc_dir / "GSE96583_RAW.tar"
    if not (meta_p.exists() and genes_p.exists() and raw_tar.exists()):
        return [], {}

    meta = pd.read_csv(meta_p, sep="\t")
    meta = meta[meta["multiplets"] == "singlet"].copy()
    genes_df = pd.read_csv(genes_p, sep="\t", header=None, names=["ensg", "gene_symbol"])
    raw_syms = genes_df["gene_symbol"].astype(str).tolist()

    with tarfile.open(raw_tar, "r") as tf:
        with gzip.open(tf.extractfile("GSM2560248_2.1.mtx.gz"), "rb") as f:
            X_ctrl = sp_io.mmread(f).tocsc()
        with gzip.open(tf.extractfile("GSM2560249_2.2.mtx.gz"), "rb") as f:
            X_stim = sp_io.mmread(f).tocsc()
        with gzip.open(tf.extractfile("GSM2560248_barcodes.tsv.gz"), "rt") as f:
            bc_ctrl = [ln.strip() for ln in f if ln.strip()]
        with gzip.open(tf.extractfile("GSM2560249_barcodes.tsv.gz"), "rt") as f:
            bc_stim = [ln.strip() for ln in f if ln.strip()]

    bc2i_ctrl = {b: i for i, b in enumerate(bc_ctrl)}
    bc2i_stim = {b: i for i, b in enumerate(bc_stim)}

    donors = sorted(meta["ind"].dropna().unique().tolist())
    contrasts: List[ExpressionContrast] = []
    audit_info: Dict[str, Any] = {
        "n_total_singlets": int(len(meta)),
        "donors": [int(d) for d in donors],
        "per_cell_type_donor_audit": {},
    }

    for ct in cell_types:
        sub = meta[meta["cell"] == ct]
        sub_c = sub[sub["stim"] == "ctrl"]
        sub_s = sub[sub["stim"] == "stim"]

        pb_cols = []
        pb_lbls = []
        pb_pids = []
        valid_donors = []
        for d_idx, d in enumerate(donors):
            c_idx = [bc2i_ctrl[b] for b in sub_c[sub_c["ind"] == d].index if b in bc2i_ctrl]
            s_idx = [bc2i_stim[b] for b in sub_s[sub_s["ind"] == d].index if b in bc2i_stim]
            if len(c_idx) < 5 or len(s_idx) < 5:
                continue
            vc = np.asarray(X_ctrl[:, c_idx].sum(axis=1)).ravel().astype(np.float64)
            vs = np.asarray(X_stim[:, s_idx].sum(axis=1)).ravel().astype(np.float64)
            vc = np.log2(1.0 + 1e6 * vc / max(1.0, vc.sum()))
            vs = np.log2(1.0 + 1e6 * vs / max(1.0, vs.sum()))
            pb_cols.extend([vs, vc])
            pb_lbls.extend([1, 0])
            pb_pids.extend([d_idx, d_idx])
            valid_donors.append(int(d))

        if len(valid_donors) < 4:
            continue

        X_pb = np.column_stack(pb_cols)  # (G_raw, 2 * n_donors)
        expressed = X_pb.mean(axis=1) > 0.25
        exp_syms = [raw_syms[i] for i in np.where(expressed)[0]]
        genes, X_g = _collapse_probes_unbiased(X_pb[expressed, :], exp_syms)

        ct_slug = re.sub(r"[^a-z0-9]+", "_", ct.lower()).strip("_")
        c_pb = _build_contrast_from_matrix(
            name=f"sc_ifnb_{ct_slug}",
            domain="single_cell_immune",
            description=f"Kang 2018 scRNA-seq {ct}: IFN-beta vs. Ctrl ({len(valid_donors)} paired donors)",
            genes=genes,
            X=X_g,
            labels=np.array(pb_lbls, dtype=np.int8),
            de_method="donor_paired_pb",
            direction="up",
            pair_ids=np.array(pb_pids, dtype=np.int64),
            top_pct=top_pct,
            notes=f"{len(valid_donors)} paired lupus donors (sign-flip donor permutation null)",
        )
        contrasts.append(c_pb)

        # Record naive cell-level pseudoreplication audit for CD14+ Monocytes
        if ct == "CD14+ Monocytes":
            c_idx = [bc2i_ctrl[b] for b in sub_c.index if b in bc2i_ctrl]
            s_idx = [bc2i_stim[b] for b in sub_s.index if b in bc2i_stim]
            Xc = X_ctrl[:, c_idx].astype(np.float64)
            Xs = X_stim[:, s_idx].astype(np.float64)
            nc, ns = len(c_idx), len(s_idx)
            mu_c = np.asarray(Xc.mean(axis=1)).ravel()[expressed]
            mu_s = np.asarray(Xs.mean(axis=1)).ravel()[expressed]
            Xc2 = Xc.copy(); Xc2.data **= 2
            Xs2 = Xs.copy(); Xs2.data **= 2
            var_c = np.maximum(np.asarray(Xc2.mean(axis=1)).ravel()[expressed] - mu_c ** 2, 1e-8)
            var_s = np.maximum(np.asarray(Xs2.mean(axis=1)).ravel()[expressed] - mu_s ** 2, 1e-8)
            t_nv = (mu_s - mu_c) / np.sqrt(var_s / ns + var_c / nc)
            p_nv = 2.0 * stats.norm.sf(np.abs(t_nv))
            # Match collapsed genes
            df_nv = pd.DataFrame({"gene_symbol": exp_syms, "t": t_nv, "p": p_nv, "m": (mu_s + mu_c) * 0.5})
            df_nv = df_nv.loc[df_nv.groupby("gene_symbol")["m"].idxmax()].set_index("gene_symbol").loc[genes]
            n_nv_p05 = int(((df_nv["t"] > 0) & (df_nv["p"] < 0.05)).sum())
            n_pb_p05 = c_pb.de_summary["n_nom_p05_dir"]
            thr_nv = float(np.quantile(df_nv["t"], 1.0 - top_pct))
            y_nv = (df_nv["t"].to_numpy() >= thr_nv) & (df_nv["t"].to_numpy() > 0)
            y_pb = c_pb.df["y"].to_numpy(dtype=bool)
            audit_info["per_cell_type_donor_audit"][ct] = {
                "n_donors": len(valid_donors),
                "n_ctrl_cells": nc,
                "n_stim_cells": ns,
                "n_up_p05_naive": n_nv_p05,
                "n_up_p05_donor_pb": n_pb_p05,
                "inflation_factor": round(n_nv_p05 / max(1, n_pb_p05), 2),
                "top15pct_jaccard": round(int(np.sum(y_nv & y_pb)) / max(1, int(np.sum(y_nv | y_pb))), 3),
            }

    return contrasts, audit_info


# ---------------------------------------------------------------------------
# 4. Real Human Midbrain PD snRNA-seq (Smajic et al., Brain 2022, GSE157783, 5 PD vs 6 Ctrl)
# ---------------------------------------------------------------------------
def load_smajic2022_pd_midbrain_contrasts(
    cache_dir: Path = COHORTS_DIR / "single_cell",
    cell_types: Sequence[str] = ("Microglia", "Astrocytes", "Oligodendrocytes", "Excitatory", "Inhibitory"),
    top_pct: float = 0.15,
) -> Tuple[List[ExpressionContrast], Dict[str, Any]]:
    sc_dir = cache_dir / "gse157783"
    pb_cache = sc_dir / "pseudobulk_cache.npz"
    cell_tar = sc_dir / "cell.tar.gz"
    if not (pb_cache.exists() and cell_tar.exists()):
        return [], {}

    with tarfile.open(cell_tar, "r:gz") as tf:
        cells_df = pd.read_csv(tf.extractfile("IPDCO_hg_midbrain_cell.tsv"), sep="\t")

    donors = sorted(cells_df["patient"].astype(str).unique().tolist())
    pd_donors = [d for d in donors if d.startswith("PD")]
    ctrl_donors = [d for d in donors if not d.startswith("PD")]
    pd_i = [donors.index(d) for d in pd_donors]
    ct_i = [donors.index(d) for d in ctrl_donors]

    npz = np.load(pb_cache, allow_pickle=True)
    gene_syms = npz["gene_syms"].astype(str)
    pb_counts = npz["pb_counts"]          # (G, n_ct, n_don)
    naive_sum_pd = npz["naive_sum_pd"]
    naive_sq_pd = npz["naive_sq_pd"]
    naive_n_pd = npz["naive_n_pd"]
    naive_sum_ct = npz["naive_sum_ct"]
    naive_sq_ct = npz["naive_sq_ct"]
    naive_n_ct = npz["naive_n_ct"]

    contrasts: List[ExpressionContrast] = []
    audit_info: Dict[str, Any] = {
        "n_total_nuclei": int(len(cells_df)),
        "n_pd_donors": len(pd_donors),
        "n_ctrl_donors": len(ctrl_donors),
        "per_cell_type_donor_audit": {},
    }

    for ci, ct in enumerate(cell_types):
        mat = pb_counts[:, ci, :].astype(np.float64)
        lib = np.maximum(mat.sum(axis=0, keepdims=True), 1.0)
        log_cpm = np.log2(1.0 + 1e6 * mat / lib)
        expressed = log_cpm.mean(axis=1) > 0.25
        exp_syms = [str(gene_syms[i]) for i in np.where(expressed)[0]]
        X_sub = log_cpm[expressed, :][:, pd_i + ct_i]
        lbl = np.array([1] * len(pd_i) + [0] * len(ct_i), dtype=np.int8)
        genes, X_g = _collapse_probes_unbiased(X_sub, exp_syms)

        c_up = _build_contrast_from_matrix(
            name=f"sc_pd_{ct.lower()}_up",
            domain="single_cell_pd",
            description=f"Smajic 2022 PD Midbrain {ct}: PD vs. Ctrl ({len(pd_i)}v{len(ct_i)} donors, PD-up)",
            genes=genes,
            X=X_g,
            labels=lbl,
            de_method="donor_pseudobulk",
            direction="up",
            top_pct=top_pct,
            notes="Low-powered 5v6 case-control snRNA-seq; included for donor-pseudoreplication & permutation calibration",
        )
        # Keep Microglia as primary PD snRNA benchmark (and audit all 5 cell types for Fig 3a)
        if ct == "Microglia":
            contrasts.append(c_up)

        # Naive cell-level pseudoreplication audit
        n_pd_c = int(naive_n_pd[ci])
        n_ct_c = int(naive_n_ct[ci])
        mu_p = naive_sum_pd[expressed, ci] / max(1, n_pd_c)
        mu_c = naive_sum_ct[expressed, ci] / max(1, n_ct_c)
        var_p = np.maximum(naive_sq_pd[expressed, ci] / max(1, n_pd_c) - mu_p ** 2, 1e-8)
        var_c = np.maximum(naive_sq_ct[expressed, ci] / max(1, n_ct_c) - mu_c ** 2, 1e-8)
        t_nv = (mu_p - mu_c) / np.sqrt(var_p / max(1, n_pd_c) + var_c / max(1, n_ct_c))
        p_nv = 2.0 * stats.norm.sf(np.abs(t_nv))
        df_nv = pd.DataFrame({"gene_symbol": exp_syms, "t": t_nv, "p": p_nv, "m": (mu_p + mu_c) * 0.5})
        df_nv = df_nv.loc[df_nv.groupby("gene_symbol")["m"].idxmax()].set_index("gene_symbol").loc[genes]
        n_nv_p05 = int(((df_nv["t"] > 0) & (df_nv["p"] < 0.05)).sum())
        n_pb_p05 = c_up.de_summary["n_nom_p05_dir"]
        n_nv_fdr = int(((df_nv["t"] > 0) & (bh_fdr(df_nv["p"].to_numpy()) < 0.05)).sum())
        thr_nv = float(np.quantile(df_nv["t"], 1.0 - top_pct))
        y_nv = (df_nv["t"].to_numpy() >= thr_nv) & (df_nv["t"].to_numpy() > 0)
        y_pb = c_up.df["y"].to_numpy(dtype=bool)

        audit_info["per_cell_type_donor_audit"][ct] = {
            "n_pd_nuclei": n_pd_c,
            "n_ctrl_nuclei": n_ct_c,
            "n_genes_tested": len(genes),
            "n_up_p05_naive": n_nv_p05,
            "n_up_p05_donor_pb": n_pb_p05,
            "n_up_fdr05_naive": n_nv_fdr,
            "n_up_fdr05_donor_pb": c_up.de_summary["n_fdr05_dir"],
            "inflation_factor": round(n_nv_p05 / max(1, n_pb_p05), 2),
            "top15pct_jaccard": round(int(np.sum(y_nv & y_pb)) / max(1, int(np.sum(y_nv | y_pb))), 3),
        }

    return contrasts, audit_info
