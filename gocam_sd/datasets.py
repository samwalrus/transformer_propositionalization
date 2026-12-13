"""Downloaders and loaders for the multi-cohort bulk + donor-aware single-cell GO-CAM benchmark.

Bulk Expression Cohorts (7 datasets -> 8 contrasts):
  1. Broad GSEA P53 (NCI-60: 17 WT vs 33 MUT) — cached in `data/raw/genomics/broad_gsea/`
  2. Broad GSEA Leukemia (Golub: 24 AML vs 24 ALL, both AML-up and ALL-up) — cached
  3. Broad GSEA Diabetes (Mootha et al. 2003: DM2 vs NGT skeletal muscle)
  4. Broad GSEA Lung_Boston (Bhattacharjee et al. 2001: lung cancer)
  5. GEO GSE7621 Parkinson's Disease Substantia Nigra (Lesnick 2007, 16 PD vs 9 Ctrl, GPL570)
  6. GEO GSE5281 Alzheimer's Disease Brain (Liang 2007, 87 AD vs 74 Ctrl, GPL570)
  7. GEO GSE42568 Breast Cancer (Clarke 2013, 104 Tumor vs 17 Normal, GPL570)

Real Human Single-Cell / Single-Nucleus Cohorts (with Explicit Donor + Cell-Type Metadata):
  8. GEO GSE96583 (Kang et al., Nat Biotechnol 2018): 8 paired lupus donors x IFN-beta vs ctrl
     across immune cell types (CD14+ Mono, CD4 T, B cells, NK cells, CD8 T, FCGR3A+ Mono).
     Supports BOTH:
       - Donor-paired pseudobulk DE (blocking on donor_id, zero pseudoreplication)
       - Naive unadjusted cell-level DE (ignoring donor_id, for donor-confounding audit!)
  9. GEO GSE157783 (Smajic et al., Brain 2022): 5 idiopathic Parkinson's vs 6 control human
     midbrain donors across major brain cell types (Microglia, Astrocytes, Oligodendrocytes,
     Neurons/DaNs, OPCs) — donor-level pseudobulk DE vs naive cell-level DE!
"""

from __future__ import annotations

import gzip
import io
import os
import re
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import io as sp_io
from scipy import sparse, stats

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_GENOMICS_DIR = REPO_ROOT / "data" / "raw" / "genomics"
COHORTS_DIR = REPO_ROOT / "gocam_sd" / "data_cache"


@dataclass
class ExpressionContrast:
    """Standardized gene-level expression contrast ready for GSEA, Flat GO, and GO-CAM SD."""

    name: str
    domain: str               # "cancer" | "metabolic" | "neurodegeneration" | "single_cell_immune" | "single_cell_pd"
    description: str
    df: pd.DataFrame          # columns: gene_symbol, score (t/SNR/logFC), p_value, y (binary DE label)
    n_pos_samples: int
    n_neg_samples: int
    de_method: str            # e.g., "welch_t", "donor_paired_pseudobulk", "naive_cell_level"
    notes: str = ""


def _download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    print(f"  [download] {url} -> {dest.name}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (gocam_sd research)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
    return dest


# ---------------------------------------------------------------------------
# 1. Broad GSEA .gct + .cls loader (P53, Leukemia, Diabetes, Lung_Boston)
# ---------------------------------------------------------------------------
def _parse_gct_cls(gct_path: Path, cls_path: Path, pos_class: str) -> Tuple[pd.DataFrame, int, int]:
    with open(cls_path, "r", encoding="utf-8", errors="replace") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    class_names = lines[1].lstrip("#").strip().split()
    raw_labels = lines[2].split()
    # Handle both integer-indexed (0/1) and string-named labels
    if all(tok.isdigit() for tok in raw_labels):
        labels = [class_names[int(tok)] for tok in raw_labels]
    else:
        labels = raw_labels
    pos_mask = np.array([lbl == pos_class for lbl in labels], dtype=bool)
    neg_mask = ~pos_mask

    df = pd.read_csv(gct_path, sep="\t", skiprows=2)
    sym_col = df.columns[0]
    sample_cols = df.columns[2 : 2 + len(labels)]
    X = df[sample_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    syms = df[sym_col].astype(str).str.strip().to_numpy()

    # Collapse duplicate gene symbols by highest mean variance / mean expression
    X_pos = X[:, pos_mask]
    X_neg = X[:, neg_mask]
    m1 = np.nanmean(X_pos, axis=1)
    m0 = np.nanmean(X_neg, axis=1)
    s1 = np.nanstd(X_pos, axis=1, ddof=1)
    s0 = np.nanstd(X_neg, axis=1, ddof=1)
    # Broad GSEA SNR with standard minimum-SD floor
    s1_f = np.maximum(s1, 0.2 * np.abs(m1) + 1e-6)
    s0_f = np.maximum(s0, 0.2 * np.abs(m0) + 1e-6)
    snr = (m1 - m0) / (s1_f + s0_f)
    _, pvals = stats.ttest_ind(X_pos, X_neg, axis=1, equal_var=False, nan_policy="omit")
    pvals = np.nan_to_num(pvals, nan=1.0)

    out = pd.DataFrame({"gene_symbol": syms, "score": snr, "p_value": pvals})
    out = out[out["gene_symbol"].str.len() > 0].copy()
    out = out.loc[out.groupby("gene_symbol")["score"].apply(lambda s: s.abs().idxmax())].reset_index(drop=True)
    return out, int(pos_mask.sum()), int(neg_mask.sum())


def load_broad_contrast(name: str, top_pct: float = 0.15, p_thresh: Optional[float] = None) -> ExpressionContrast:
    broad_dir = RAW_GENOMICS_DIR / "broad_gsea"
    cache_broad = COHORTS_DIR / "broad"
    cfg = {
        "p53_wt": (broad_dir / "P53_collapsed_symbols.gct", broad_dir / "P53.cls", "WT", "cancer", "NCI-60 p53 WT vs Mutant", None),
        "leukemia_aml": (broad_dir / "Leukemia_collapsed_symbols.gct", broad_dir / "Leukemia.cls", "AML", "cancer", "Golub AML vs ALL (AML-up)", 0.05),
        "leukemia_all": (broad_dir / "Leukemia_collapsed_symbols.gct", broad_dir / "Leukemia.cls", "ALL", "cancer", "Golub ALL vs AML (ALL-up)", 0.05),
        "diabetes_dm2": (cache_broad / "Diabetes_collapsed_symbols.gct", cache_broad / "Diabetes.cls", "DMT", "metabolic", "Mootha 2003 T2D (DMT) vs NGT skeletal muscle", None),
        "lung_boston": (cache_broad / "Lung_Boston_collapsed_symbols.gct", cache_broad / "Lung_Boston.cls", "D", "cancer", "Bhattacharjee 2001 Lung Adenocarcinoma (Dead vs Alive)", None),
    }
    gct_p, cls_p, pos_cls, domain, desc, default_p = cfg[name]
    df, n1, n0 = _parse_gct_cls(gct_p, cls_p, pos_cls)
    use_p = p_thresh if p_thresh is not None else default_p
    if use_p is not None:
        df["y"] = ((df["score"] > 0) & (df["p_value"] < use_p)).astype(np.int64)
        # Fallback to top_pct if very few genes pass p < use_p
        if df["y"].mean() < 0.04:
            thr = float(np.quantile(df["score"], 1.0 - top_pct))
            df["y"] = (df["score"] >= thr).astype(np.int64)
    else:
        thr = float(np.quantile(df["score"], 1.0 - top_pct))
        df["y"] = (df["score"] >= thr).astype(np.int64)
    return ExpressionContrast(name, domain, desc, df, n1, n0, "broad_snr_welch_t")


# ---------------------------------------------------------------------------
# 2. NCBI GEO Bulk Series Matrix + GPL570 Annotation Loader (PD, AD, Breast Cancer)
# ---------------------------------------------------------------------------
def _load_gpl570_probe_to_symbol(cache_dir: Path = COHORTS_DIR / "geo") -> Dict[str, str]:
    """Load GPL570 (Affymetrix HG-U133 Plus 2.0) probe -> HGNC gene symbol map."""
    annot_gz = cache_dir / "GPL570.annot.gz"
    probe_to_sym: Dict[str, str] = {}
    in_table = False
    header: List[str] = []
    sym_idx = -1
    id_idx = 0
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
                    hl = h.lower()
                    if hl in ("gene symbol", "symbol"):
                        sym_idx = i
                    elif hl == "id":
                        id_idx = i
                continue
            if sym_idx >= 0 and len(parts) > max(id_idx, sym_idx):
                pid = parts[id_idx].strip()
                raw_sym = parts[sym_idx].strip()
                if raw_sym and raw_sym != "---":
                    # Take first canonical symbol if probe maps to "SYM1 /// SYM2"
                    sym = raw_sym.split("///")[0].strip()
                    if sym:
                        probe_to_sym[pid] = sym
    return probe_to_sym


def _parse_geo_series_matrix(matrix_gz: Path) -> Tuple[pd.DataFrame, List[Dict[str, str]]]:
    """Parse an NCBI GEO `*_series_matrix.txt.gz` into (probe_expr_df, per_sample_metadata)."""
    meta_rows: Dict[str, List[str]] = {}
    char_idx = 0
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
                    key = f"char_{char_idx}"
                    char_idx += 1
                meta_rows[key] = parts[1:]

    expr_df = pd.read_csv(io.StringIO("".join(table_lines)), sep="\t", index_col=0)
    expr_df.index = expr_df.index.astype(str).str.strip().str.strip('"')
    n_samples = expr_df.shape[1]
    sample_meta: List[Dict[str, str]] = []
    for j in range(n_samples):
        rec = {}
        for k, vals in meta_rows.items():
            rec[k] = vals[j] if j < len(vals) else ""
        sample_meta.append(rec)
    return expr_df, sample_meta


def _geo_expr_to_contrast(
    name: str,
    domain: str,
    description: str,
    matrix_gz: Path,
    probe_to_sym: Dict[str, str],
    pos_fn,
    neg_fn,
    top_pct: float = 0.15,
    p_thresh: float = 0.05,
    direction: str = "up",
    notes: str = "",
) -> ExpressionContrast:
    expr_df, sample_meta = _parse_geo_series_matrix(matrix_gz)
    pos_idx = [j for j, m in enumerate(sample_meta) if pos_fn(m)]
    neg_idx = [j for j, m in enumerate(sample_meta) if neg_fn(m)]
    if len(pos_idx) < 3 or len(neg_idx) < 3:
        raise ValueError(f"{name}: too few matched samples (pos={len(pos_idx)}, neg={len(neg_idx)})")

    X = expr_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    # Log2-transform if raw Affymetrix intensities (> 50)
    if np.nanpercentile(X, 99) > 50.0:
        X = np.log2(np.maximum(X, 1.0))

    X_pos = X[:, pos_idx]
    X_neg = X[:, neg_idx]
    t_stat, p_val = stats.ttest_ind(X_pos, X_neg, axis=1, equal_var=False, nan_policy="omit")
    t_stat = np.nan_to_num(t_stat, nan=0.0)
    p_val = np.nan_to_num(p_val, nan=1.0)
    if direction == "down":
        t_stat = -t_stat

    syms = [probe_to_sym.get(str(pid), "") for pid in expr_df.index]
    df = pd.DataFrame({"gene_symbol": syms, "score": t_stat, "p_value": p_val})
    df = df[df["gene_symbol"].str.len() > 0].copy()
    # Collapse multiple probes per gene by strongest |t|
    df = df.loc[df.groupby("gene_symbol")["score"].apply(lambda s: s.abs().idxmax())].reset_index(drop=True)

    y_p = ((df["score"] > 0) & (df["p_value"] < p_thresh)).astype(np.int64)
    if 0.05 <= y_p.mean() <= 0.35:
        df["y"] = y_p
    else:
        thr = float(np.quantile(df["score"], 1.0 - top_pct))
        df["y"] = (df["score"] >= thr).astype(np.int64)

    return ExpressionContrast(
        name=name,
        domain=domain,
        description=description,
        df=df,
        n_pos_samples=len(pos_idx),
        n_neg_samples=len(neg_idx),
        de_method="geo_welch_t",
        notes=notes,
    )


def load_geo_bulk_contrasts(cache_dir: Path = COHORTS_DIR / "geo") -> List[ExpressionContrast]:
    """Load Parkinson's (GSE7621), Alzheimer's (GSE5281), and Breast Cancer (GSE42568)."""
    probe_to_sym = _load_gpl570_probe_to_symbol(cache_dir)
    contrasts: List[ExpressionContrast] = []

    # 1. Parkinson's Disease Substantia Nigra (GSE7621: 16 PD vs 9 Control)
    p_pd = cache_dir / "GSE7621_series_matrix.txt.gz"
    if p_pd.exists():
        def _is_pd(m: Dict[str, str]) -> bool:
            return "parkinson" in m.get("char_0", "").lower()

        def _is_ctrl_pd(m: Dict[str, str]) -> bool:
            return "control" in m.get("char_0", "").lower()

        contrasts.append(
            _geo_expr_to_contrast(
                "parkinsons_gse7621_down",
                "neurodegeneration",
                "Parkinson's Substantia Nigra PD vs Control (GSE7621, PD-down)",
                p_pd,
                probe_to_sym,
                _is_pd,
                _is_ctrl_pd,
                direction="down",
            )
        )
        contrasts.append(
            _geo_expr_to_contrast(
                "parkinsons_gse7621_up",
                "neurodegeneration",
                "Parkinson's Substantia Nigra PD vs Control (GSE7621, PD-up)",
                p_pd,
                probe_to_sym,
                _is_pd,
                _is_ctrl_pd,
                direction="up",
            )
        )

    # 2. Alzheimer's Disease Brain (GSE5281: 87 AD vs 74 Control)
    p_ad = cache_dir / "GSE5281_series_matrix.txt.gz"
    if p_ad.exists():
        def _is_ad(m: Dict[str, str]) -> bool:
            return "alzheimer" in m.get("char_8", "").lower()

        def _is_ctrl_ad(m: Dict[str, str]) -> bool:
            return "normal" in m.get("char_8", "").lower()

        contrasts.append(
            _geo_expr_to_contrast(
                "alzheimers_gse5281_up",
                "neurodegeneration",
                "Alzheimer's Brain AD vs Control (GSE5281, AD-up)",
                p_ad,
                probe_to_sym,
                _is_ad,
                _is_ctrl_ad,
                direction="up",
            )
        )
        contrasts.append(
            _geo_expr_to_contrast(
                "alzheimers_gse5281_down",
                "neurodegeneration",
                "Alzheimer's Brain AD vs Control (GSE5281, AD-down)",
                p_ad,
                probe_to_sym,
                _is_ad,
                _is_ctrl_ad,
                direction="down",
            )
        )

    # 3. Breast Cancer Tumor vs Normal (GSE42568: 104 Tumor vs 17 Normal)
    p_bc = cache_dir / "GSE42568_series_matrix.txt.gz"
    if p_bc.exists():
        def _is_bc(m: Dict[str, str]) -> bool:
            return "breast cancer" in m.get("char_0", "").lower()

        def _is_norm_bc(m: Dict[str, str]) -> bool:
            return "normal breast" in m.get("char_0", "").lower()

        contrasts.append(
            _geo_expr_to_contrast(
                "breast_cancer_gse42568_up",
                "cancer",
                "Breast Cancer Tumor vs Normal (GSE42568, Tumor-up)",
                p_bc,
                probe_to_sym,
                _is_bc,
                _is_norm_bc,
                direction="up",
            )
        )

    return contrasts


# ---------------------------------------------------------------------------
# 3. Real Human Single-Cell RNA-seq (Kang 2018 GSE96583: 8 Paired Donors x IFN-beta)
#    Explicitly computes BOTH Donor-Paired Pseudobulk DE AND Naive Cell-Level DE!
# ---------------------------------------------------------------------------
def load_kang2018_single_cell_contrasts(
    cache_dir: Path = COHORTS_DIR / "single_cell",
    cell_types: Sequence[str] = ("CD14+ Monocytes", "CD4 T cells", "B cells", "NK cells"),
    top_pct: float = 0.12,
) -> Tuple[List[ExpressionContrast], Dict[str, Any]]:
    """Load Kang et al. (2018) GSE96583 batch2 (8 paired donors x ctrl/stim PBMCs).

    For each immune cell type, computes:
      1. Donor-Paired Pseudobulk DE (summing UMI counts per donor x condition -> log1p(CPM)
         -> paired within-donor t-test across the 8 independent donors — donor strictly controlled!).
      2. Naive Cell-Level DE (ignoring donor_id, treating individual cells as independent —
         to quantify donor confounding / pseudoreplication impact on GO-CAM subgroup discovery).
    """
    sc_dir = cache_dir / "gse96583"
    meta_path = sc_dir / "GSE96583_batch2.total.tsne.df.tsv.gz"
    genes_path = sc_dir / "GSE96583_batch2.genes.tsv.gz"
    raw_tar = sc_dir / "GSE96583_RAW.tar"
    if not (meta_path.exists() and genes_path.exists() and raw_tar.exists()):
        return [], {}

    # Read metadata (index = barcode, cols: ind [donor], stim [ctrl/stim], cell [cell_type], multiplets)
    meta = pd.read_csv(meta_path, sep="\t")
    # Clean singlets with valid donor and cell type
    if "multiplets" in meta.columns:
        meta = meta[meta["multiplets"].astype(str) == "singlet"].copy()
    meta = meta[meta["cell"].notna() & meta["ind"].notna()].copy()

    # Read gene symbols
    genes_df = pd.read_csv(genes_path, sep="\t", header=None)
    gene_syms = genes_df.iloc[:, 1].astype(str).to_numpy()

    # Extract batch2 ctrl (GSM2560248) and stim (GSM2560249) matrices + barcodes from RAW.tar
    ctrl_mtx = stim_mtx = None
    ctrl_bc = stim_bc = None
    with tarfile.open(raw_tar, "r") as tf:
        for member in tf.getmembers():
            nm = os.path.basename(member.name)
            if "GSM2560248" in nm and nm.endswith(".mtx.gz"):
                with gzip.open(tf.extractfile(member), "rb") as gz:
                    ctrl_mtx = sp_io.mmread(gz).tocsc()
            elif "GSM2560249" in nm and nm.endswith(".mtx.gz"):
                with gzip.open(tf.extractfile(member), "rb") as gz:
                    stim_mtx = sp_io.mmread(gz).tocsc()
            elif "GSM2560248" in nm and "barcodes" in nm:
                with gzip.open(tf.extractfile(member), "rt") as gz:
                    ctrl_bc = [ln.strip() for ln in gz]
            elif "GSM2560249" in nm and "barcodes" in nm:
                with gzip.open(tf.extractfile(member), "rt") as gz:
                    stim_bc = [ln.strip() for ln in gz]

    if ctrl_mtx is None or stim_mtx is None or ctrl_bc is None or stim_bc is None:
        return [], {}

    # Align metadata barcodes (meta index often has "-1" matching barcodes, split by stim=='ctrl'/'stim')
    ctrl_bc_map = {bc: i for i, bc in enumerate(ctrl_bc)}
    stim_bc_map = {bc: i for i, bc in enumerate(stim_bc)}

    # Match barcodes robustly (strip trailing sample suffix if any)
    def _match_barcodes(sub_meta: pd.DataFrame, bc_map: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
        col_idxs = []
        donors = []
        for idx_val, row in sub_meta.iterrows():
            bc = str(idx_val).strip()
            if bc not in bc_map and "." in bc:
                bc = bc.split(".")[0]
            if bc in bc_map:
                col_idxs.append(bc_map[bc])
                donors.append(str(row["ind"]))
        return np.array(col_idxs, dtype=np.int64), np.array(donors)

    contrasts: List[ExpressionContrast] = []
    audit_info: Dict[str, Any] = {
        "n_total_singlets": int(len(meta)),
        "donors": sorted(meta["ind"].astype(str).unique().tolist()),
        "cell_types_available": meta["cell"].value_counts().to_dict(),
        "per_cell_type_donor_audit": {},
    }

    for ct in cell_types:
        sub_ctrl = meta[(meta["cell"] == ct) & (meta["stim"] == "ctrl")]
        sub_stim = meta[(meta["cell"] == ct) & (meta["stim"] == "stim")]
        c_idx, c_don = _match_barcodes(sub_ctrl, ctrl_bc_map)
        s_idx, s_don = _match_barcodes(sub_stim, stim_bc_map)
        shared_donors = sorted(set(c_don.tolist()) & set(s_don.tolist()))
        if len(shared_donors) < 4:
            continue

        # Build donor-level pseudobulk log1p(CPM) matrix: shape (n_genes, n_donors)
        n_genes = len(gene_syms)
        n_d = len(shared_donors)
        pb_ctrl = np.zeros((n_genes, n_d), dtype=np.float64)
        pb_stim = np.zeros((n_genes, n_d), dtype=np.float64)
        for d_i, d_id in enumerate(shared_donors):
            cm = c_idx[c_don == d_id]
            sm = s_idx[s_don == d_id]
            v_c = np.asarray(ctrl_mtx[:, cm].sum(axis=1)).ravel().astype(np.float64)
            v_s = np.asarray(stim_mtx[:, sm].sum(axis=1)).ravel().astype(np.float64)
            pb_ctrl[:, d_i] = np.log1p(1e6 * v_c / max(v_c.sum(), 1.0))
            pb_stim[:, d_i] = np.log1p(1e6 * v_s / max(v_s.sum(), 1.0))

        # Keep genes expressed in >= 2 pseudobulk samples
        expressed = ((pb_ctrl > 0).sum(axis=1) + (pb_stim > 0).sum(axis=1)) >= 4
        diff = pb_stim[expressed] - pb_ctrl[expressed]
        t_paired, p_paired = stats.ttest_1samp(diff, 0.0, axis=1)
        t_paired = np.nan_to_num(t_paired, nan=0.0)
        p_paired = np.nan_to_num(p_paired, nan=1.0)
        exp_syms = gene_syms[expressed]

        df_pb = pd.DataFrame({"gene_symbol": exp_syms, "score": t_paired, "p_value": p_paired})
        df_pb = df_pb.loc[df_pb.groupby("gene_symbol")["score"].apply(lambda s: s.abs().idxmax())].reset_index(drop=True)
        thr_pb = float(np.quantile(df_pb["score"], 1.0 - top_pct))
        df_pb["y"] = ((df_pb["score"] >= thr_pb) & (df_pb["p_value"] < 0.05)).astype(np.int64)
        if df_pb["y"].mean() < 0.04:
            df_pb["y"] = (df_pb["score"] >= thr_pb).astype(np.int64)

        ct_slug = re.sub(r"[^a-z0-9]+", "_", ct.lower()).strip("_")
        contrasts.append(
            ExpressionContrast(
                name=f"sc_ifnb_{ct_slug}_donor_paired",
                domain="single_cell_immune",
                description=f"Kang 2018 scRNA-seq {ct}: IFN-beta vs Ctrl (Donor-Paired Pseudobulk, n={n_d} donors)",
                df=df_pb,
                n_pos_samples=n_d,
                n_neg_samples=n_d,
                de_method="donor_paired_pseudobulk",
                notes=f"{len(s_idx)} stim cells, {len(c_idx)} ctrl cells collapsed to {n_d} paired donors",
            )
        )

        # Also compute Naive Cell-Level DE (ignoring donor!) on CD14+ Monocytes to measure donor-confounding drift
        if ct == "CD14+ Monocytes":
            # Fast cell-level log-CPM mean/var via sparse moments (no dense allocation!)
            lib_c = np.maximum(np.asarray(ctrl_mtx[:, c_idx].sum(axis=0)).ravel(), 1.0)
            lib_s = np.maximum(np.asarray(stim_mtx[:, s_idx].sum(axis=0)).ravel(), 1.0)
            Xc = ctrl_mtx[:, c_idx].multiply(1e4 / lib_c).tocsc()
            Xs = stim_mtx[:, s_idx].multiply(1e4 / lib_s).tocsc()
            Xc.data = np.log1p(Xc.data)
            Xs.data = np.log1p(Xs.data)
            nc, ns = len(c_idx), len(s_idx)
            mu_c = np.asarray(Xc.mean(axis=1)).ravel()[expressed]
            mu_s = np.asarray(Xs.mean(axis=1)).ravel()[expressed]
            Xc2 = Xc.copy(); Xc2.data **= 2
            Xs2 = Xs.copy(); Xs2.data **= 2
            var_c = np.maximum(np.asarray(Xc2.mean(axis=1)).ravel()[expressed] - mu_c ** 2, 1e-8)
            var_s = np.maximum(np.asarray(Xs2.mean(axis=1)).ravel()[expressed] - mu_s ** 2, 1e-8)
            t_naive = (mu_s - mu_c) / np.sqrt(var_s / ns + var_c / nc)
            p_naive = 2.0 * stats.norm.sf(np.abs(t_naive))
            df_naive = pd.DataFrame({"gene_symbol": exp_syms, "score": t_naive, "p_value": p_naive})
            df_naive = df_naive.loc[df_naive.groupby("gene_symbol")["score"].apply(lambda s: s.abs().idxmax())].reset_index(drop=True)
            # Compare how many genes pass p < 0.05 under naive cell-level vs donor-paired!
            n_sig_naive = int(((df_naive["score"] > 0) & (df_naive["p_value"] < 0.05)).sum())
            n_sig_paired = int(((df_pb["score"] > 0) & (df_pb["p_value"] < 0.05)).sum())
            thr_n = float(np.quantile(df_naive["score"], 1.0 - top_pct))
            df_naive["y"] = (df_naive["score"] >= thr_n).astype(np.int64)
            # Jaccard between top-12% naive vs top-12% donor-paired genes
            g_pb = set(df_pb.loc[df_pb["y"] == 1, "gene_symbol"])
            g_nv = set(df_naive.loc[df_naive["y"] == 1, "gene_symbol"])
            audit_info["per_cell_type_donor_audit"][ct] = {
                "n_donors": n_d,
                "n_ctrl_cells": nc,
                "n_stim_cells": ns,
                "n_up_p05_naive_pseudoreplicated": n_sig_naive,
                "n_up_p05_donor_paired_pseudobulk": n_sig_paired,
                "pseudoreplication_inflation_factor": round(n_sig_naive / max(1, n_sig_paired), 2),
                "top12pct_jaccard_naive_vs_paired": round(len(g_pb & g_nv) / max(1, len(g_pb | g_nv)), 3),
            }
            contrasts.append(
                ExpressionContrast(
                    name=f"sc_ifnb_{ct_slug}_naive_unadjusted",
                    domain="single_cell_immune",
                    description=f"Kang 2018 scRNA-seq {ct}: IFN-beta vs Ctrl (Naive Cell-Level, Donor Ignored)",
                    df=df_naive,
                    n_pos_samples=ns,
                    n_neg_samples=nc,
                    de_method="naive_cell_level",
                    notes=f"Pseudoreplicated {ns} vs {nc} cells ignoring {n_d} donors",
                )
            )

    return contrasts, audit_info


# ---------------------------------------------------------------------------
# 4. Real Human Midbrain Parkinson's snRNA-seq (Smajic et al., Brain 2022, GSE157783)
#    41,435 nuclei across 11 human donors (5 Idiopathic PD vs 6 Control)
#    Streams the 123 MB UMI matrix in ONE memory-light pass and caches donor pseudobulks!
# ---------------------------------------------------------------------------
def load_smajic2022_pd_midbrain_contrasts(
    cache_dir: Path = COHORTS_DIR / "single_cell",
    cell_types: Sequence[str] = ("Microglia", "Astrocytes", "Oligodendrocytes", "Excitatory", "Inhibitory"),
    top_pct: float = 0.12,
) -> Tuple[List[ExpressionContrast], Dict[str, Any]]:
    """Load Smajic et al. (Brain, 2022) GSE157783 human midbrain PD snRNA-seq (5 PD vs 6 Ctrl).

    Computes donor-level pseudobulk DE (n=11 independent donors) per cell type AND naive
    cell-level DE (ignoring donor) on Microglia & Oligodendrocytes to audit pseudoreplication.
    """
    sc_dir = cache_dir / "gse157783"
    cell_tar = sc_dir / "cell.tar.gz"
    genes_tar = sc_dir / "genes.tar.gz"
    umi_tar = sc_dir / "UMI.tar.gz"
    gmap_path = cache_dir / "gse96583" / "GSE96583_batch2.genes.tsv.gz"
    if not (cell_tar.exists() and genes_tar.exists() and umi_tar.exists() and gmap_path.exists()):
        return [], {}

    pb_cache = sc_dir / "pseudobulk_cache.npz"
    with tarfile.open(cell_tar, "r:gz") as tf:
        cells_df = pd.read_csv(tf.extractfile("IPDCO_hg_midbrain_cell.tsv"), sep="\t")
    with tarfile.open(genes_tar, "r:gz") as tf:
        genes_df = pd.read_csv(tf.extractfile("IPDCO_hg_midbrain_genes.tsv"), sep="\t")
    gmap_df = pd.read_csv(gmap_path, sep="\t", header=None)
    ensg2sym = dict(zip(gmap_df[0].astype(str), gmap_df[1].astype(str)))

    donors = sorted(cells_df["patient"].astype(str).unique().tolist())
    pd_donors = [d for d in donors if d.startswith("PD")]
    ctrl_donors = [d for d in donors if not d.startswith("PD")]
    ct_list = list(cell_types)
    n_ct = len(ct_list)
    n_don = len(donors)

    if pb_cache.exists():
        npz = np.load(pb_cache, allow_pickle=True)
        gene_syms = npz["gene_syms"].astype(str)
        pb_counts = npz["pb_counts"]          # (n_genes, n_ct, n_don)
        naive_sum_pd = npz["naive_sum_pd"]    # (n_genes, n_ct)
        naive_sq_pd = npz["naive_sq_pd"]
        naive_n_pd = npz["naive_n_pd"]        # (n_ct,)
        naive_sum_ct = npz["naive_sum_ct"]
        naive_sq_ct = npz["naive_sq_ct"]
        naive_n_ct = npz["naive_n_ct"]
    else:
        print("  [Smajic 2022 GSE157783] Streaming 41,435 midbrain nuclei -> donor pseudobulk cache...", flush=True)
        gene_syms_all = genes_df["gene"].astype(str).map(ensg2sym).fillna("").to_numpy()
        keep_g = np.array([len(s) > 0 for s in gene_syms_all], dtype=bool)
        gene_syms = gene_syms_all[keep_g]
        n_keep = int(keep_g.sum())

        bc_to_meta = {
            str(r["barcode"]): (str(r["cell_ontology"]), str(r["patient"]))
            for _, r in cells_df.iterrows()
        }
        ct_to_i = {c: i for i, c in enumerate(ct_list)}
        don_to_i = {d: i for i, d in enumerate(donors)}

        pb_counts = np.zeros((n_keep, n_ct, n_don), dtype=np.float64)
        naive_sum_pd = np.zeros((n_keep, n_ct), dtype=np.float64)
        naive_sq_pd = np.zeros((n_keep, n_ct), dtype=np.float64)
        naive_sum_ct = np.zeros((n_keep, n_ct), dtype=np.float64)
        naive_sq_ct = np.zeros((n_keep, n_ct), dtype=np.float64)

        with tarfile.open(umi_tar, "r:gz") as tf:
            f = tf.extractfile("IPDCO_hg_midbrain_UMI.tsv")
            header_bcs = f.readline().decode("utf-8").rstrip("\n").split("\t")
            n_cols = len(header_bcs)
            # Map each cell column to (ct_idx, donor_idx, is_pd)
            col_ct = np.full(n_cols, -1, dtype=np.int16)
            col_don = np.full(n_cols, -1, dtype=np.int16)
            col_pd = np.zeros(n_cols, dtype=bool)
            for j, bc in enumerate(header_bcs):
                meta = bc_to_meta.get(bc)
                if meta is not None and meta[0] in ct_to_i:
                    col_ct[j] = ct_to_i[meta[0]]
                    col_don[j] = don_to_i[meta[1]]
                    col_pd[j] = meta[1].startswith("PD")

            # Precompute cell indices per (ct, donor) and per (ct, pd/ctrl)
            group_cols: Dict[Tuple[int, int], np.ndarray] = {}
            for ci in range(n_ct):
                for di in range(n_don):
                    idx = np.where((col_ct == ci) & (col_don == di))[0]
                    if len(idx) > 0:
                        group_cols[(ci, di)] = idx

            pd_cols = [np.where((col_ct == ci) & col_pd)[0] for ci in range(n_ct)]
            ct_cols = [np.where((col_ct == ci) & (~col_pd))[0] for ci in range(n_ct)]
            naive_n_pd = np.array([len(a) for a in pd_cols], dtype=np.int64)
            naive_n_ct = np.array([len(a) for a in ct_cols], dtype=np.int64)

            # First pass? Actually computing log1p(UMI) directly for cell-level naive stats avoids 2 passes
            # while pb_counts stores exact raw UMI sums per (gene, cell_type, donor) for exact CPM!
            out_row = 0
            for raw_idx, raw_line in enumerate(f):
                if raw_idx >= len(keep_g):
                    break
                if not keep_g[raw_idx]:
                    continue
                arr = np.fromstring(raw_line.decode("ascii"), sep="\t", dtype=np.float32)
                if len(arr) != n_cols:
                    # Fallback if leading gene column exists
                    arr = arr[-n_cols:]
                for (ci, di), idx in group_cols.items():
                    pb_counts[out_row, ci, di] = float(arr[idx].sum())
                # Log1p raw UMI cell-level moments for naive pseudoreplication audit
                log_arr = np.log1p(arr)
                for ci in range(n_ct):
                    p_i = pd_cols[ci]
                    c_i = ct_cols[ci]
                    if len(p_i) > 0:
                        v = log_arr[p_i]
                        naive_sum_pd[out_row, ci] = float(v.sum())
                        naive_sq_pd[out_row, ci] = float(np.dot(v, v))
                    if len(c_i) > 0:
                        v = log_arr[c_i]
                        naive_sum_ct[out_row, ci] = float(v.sum())
                        naive_sq_ct[out_row, ci] = float(np.dot(v, v))
                out_row += 1

        np.savez_compressed(
            pb_cache,
            gene_syms=gene_syms,
            pb_counts=pb_counts,
            naive_sum_pd=naive_sum_pd,
            naive_sq_pd=naive_sq_pd,
            naive_n_pd=naive_n_pd,
            naive_sum_ct=naive_sum_ct,
            naive_sq_ct=naive_sq_ct,
            naive_n_ct=naive_n_ct,
        )
        print(f"  [Smajic 2022 GSE157783] Cached donor pseudobulks ({n_keep} mapped genes x {n_ct} cell types x {n_don} donors)", flush=True)

    pd_d_idx = np.array([i for i, d in enumerate(donors) if d.startswith("PD")], dtype=np.int64)
    ct_d_idx = np.array([i for i, d in enumerate(donors) if not d.startswith("PD")], dtype=np.int64)

    contrasts: List[ExpressionContrast] = []
    audit_info: Dict[str, Any] = {
        "n_total_nuclei": int(len(cells_df)),
        "n_pd_donors": len(pd_donors),
        "n_ctrl_donors": len(ctrl_donors),
        "pd_donors": pd_donors,
        "ctrl_donors": ctrl_donors,
        "per_cell_type_donor_audit": {},
    }

    for ci, ct in enumerate(ct_list):
        counts_ct = pb_counts[:, ci, :]  # (n_genes, n_don)
        lib = np.maximum(counts_ct.sum(axis=0, keepdims=True), 1.0)
        cpm = np.log1p(1e6 * counts_ct / lib)
        expressed = (counts_ct > 0).sum(axis=1) >= 4
        X_pd = cpm[expressed][:, pd_d_idx]
        X_ct = cpm[expressed][:, ct_d_idx]
        t_stat, p_val = stats.ttest_ind(X_pd, X_ct, axis=1, equal_var=False)
        t_stat = np.nan_to_num(t_stat, nan=0.0)
        p_val = np.nan_to_num(p_val, nan=1.0)
        exp_syms = gene_syms[expressed]

        ct_slug = re.sub(r"[^a-z0-9]+", "_", ct.lower()).strip("_")

        for direction, sign in (("up", 1.0), ("down", -1.0)):
            sc_arr = sign * t_stat
            df_pb = pd.DataFrame({"gene_symbol": exp_syms, "score": sc_arr, "p_value": p_val})
            df_pb = df_pb.loc[df_pb.groupby("gene_symbol")["score"].apply(lambda s: s.abs().idxmax())].reset_index(drop=True)
            thr = float(np.quantile(df_pb["score"], 1.0 - top_pct))
            df_pb["y"] = (df_pb["score"] >= thr).astype(np.int64)
            contrasts.append(
                ExpressionContrast(
                    name=f"sc_pd_{ct_slug}_{direction}_donor_pb",
                    domain="single_cell_pd",
                    description=f"Smajic 2022 Human Midbrain {ct}: PD vs Ctrl ({direction.upper()}, Donor Pseudobulk, 5 PD vs 6 Ctrl)",
                    df=df_pb,
                    n_pos_samples=len(pd_donors),
                    n_neg_samples=len(ctrl_donors),
                    de_method="donor_pseudobulk",
                    notes=f"{int(naive_n_pd[ci])} PD nuclei vs {int(naive_n_ct[ci])} Ctrl nuclei collapsed to 11 donors",
                )
            )

        # Compute naive cell-level pseudoreplication audit for every cell type
        npd_c = int(naive_n_pd[ci])
        nct_c = int(naive_n_ct[ci])
        mu_p = naive_sum_pd[expressed, ci] / max(1, npd_c)
        mu_c = naive_sum_ct[expressed, ci] / max(1, nct_c)
        var_p = np.maximum(naive_sq_pd[expressed, ci] / max(1, npd_c) - mu_p ** 2, 1e-8)
        var_c = np.maximum(naive_sq_ct[expressed, ci] / max(1, nct_c) - mu_c ** 2, 1e-8)
        t_nv = (mu_p - mu_c) / np.sqrt(var_p / max(1, npd_c) + var_c / max(1, nct_c))
        p_nv = 2.0 * stats.norm.sf(np.abs(t_nv))

        n_sig_pb = int(((t_stat > 0) & (p_val < 0.05)).sum())
        n_sig_nv = int(((t_nv > 0) & (p_nv < 0.05)).sum())
        top_pb_set = set(exp_syms[t_stat >= np.quantile(t_stat, 1.0 - top_pct)])
        top_nv_set = set(exp_syms[t_nv >= np.quantile(t_nv, 1.0 - top_pct)])
        jacc = len(top_pb_set & top_nv_set) / max(1, len(top_pb_set | top_nv_set))
        audit_info["per_cell_type_donor_audit"][ct] = {
            "n_pd_nuclei": npd_c,
            "n_ctrl_nuclei": nct_c,
            "n_up_p05_naive_pseudoreplicated": n_sig_nv,
            "n_up_p05_donor_pseudobulk": n_sig_pb,
            "pseudoreplication_inflation_factor": round(n_sig_nv / max(1, n_sig_pb), 2),
            "top12pct_jaccard_naive_vs_donor_pb": round(jacc, 3),
        }

        if ct == "Microglia":
            df_nv = pd.DataFrame({"gene_symbol": exp_syms, "score": t_nv, "p_value": p_nv})
            df_nv = df_nv.loc[df_nv.groupby("gene_symbol")["score"].apply(lambda s: s.abs().idxmax())].reset_index(drop=True)
            thr_nv = float(np.quantile(df_nv["score"], 1.0 - top_pct))
            df_nv["y"] = (df_nv["score"] >= thr_nv).astype(np.int64)
            contrasts.append(
                ExpressionContrast(
                    name="sc_pd_microglia_up_naive_unadjusted",
                    domain="single_cell_pd",
                    description="Smajic 2022 Human Midbrain Microglia: PD-up (Naive Cell-Level, Donor Ignored)",
                    df=df_nv,
                    n_pos_samples=npd_c,
                    n_neg_samples=nct_c,
                    de_method="naive_cell_level",
                    notes=f"Pseudoreplicated {npd_c} vs {nct_c} microglia ignoring 11 donors (PD5 10.6x imbalance)",
                )
            )

    return contrasts, audit_info


# ---------------------------------------------------------------------------
# 5. Contrasting Subgroup Discovery (CSD, Langohr et al. 2013) Across Cell Types!
#    Builds explicit set-difference contrast targets (e.g., Monocyte-specific minus
#    Lymphoid-shared IFN-beta response; Microglia-specific minus Glia/Neuron PD response)
# ---------------------------------------------------------------------------
def build_celltype_csd_contrasts(
    existing_contrasts: Sequence[ExpressionContrast],
) -> List[ExpressionContrast]:
    """Construct Langohr et al. (2013) Contrasting Subgroup Discovery targets across cell types."""
    by_name = {c.name: c for c in existing_contrasts}
    csd_out: List[ExpressionContrast] = []

    def _make_diff_contrast(
        name: str,
        domain: str,
        description: str,
        pos_names: Sequence[str],
        exclude_names: Sequence[str],
        min_pos_hits: int = 1,
    ) -> Optional[ExpressionContrast]:
        if not all(n in by_name for n in list(pos_names) + list(exclude_names)):
            return None
        # Universe = intersection of expressed genes across all involved cell types
        dfs = [by_name[n].df.set_index("gene_symbol") for n in list(pos_names) + list(exclude_names)]
        common = sorted(set.intersection(*(set(d.index) for d in dfs)))
        if len(common) < 200:
            return None

        pos_count = np.zeros(len(common), dtype=np.int64)
        pos_score = np.zeros(len(common), dtype=np.float64)
        for pn in pos_names:
            d = by_name[pn].df.set_index("gene_symbol").loc[common]
            pos_count += d["y"].to_numpy(dtype=np.int64)
            pos_score += d["score"].to_numpy(dtype=np.float64) / len(pos_names)

        exc_any = np.zeros(len(common), dtype=bool)
        exc_score = np.zeros(len(common), dtype=np.float64)
        for en in exclude_names:
            d = by_name[en].df.set_index("gene_symbol").loc[common]
            exc_any |= d["y"].to_numpy(dtype=bool)
            exc_score = np.maximum(exc_score, d["score"].to_numpy(dtype=np.float64))

        y_csd = ((pos_count >= min_pos_hits) & (~exc_any)).astype(np.int64)
        # Contrast ranking score = pos_score - max(0, exc_score) for GSEA comparison
        contrast_score = pos_score - np.maximum(0.0, exc_score) if exclude_names else pos_score
        df_csd = pd.DataFrame(
            {
                "gene_symbol": common,
                "score": contrast_score,
                "p_value": np.where(y_csd == 1, 0.01, 0.50),
                "y": y_csd,
            }
        )
        return ExpressionContrast(
            name=name,
            domain=domain,
            description=description,
            df=df_csd,
            n_pos_samples=by_name[pos_names[0]].n_pos_samples,
            n_neg_samples=by_name[pos_names[0]].n_neg_samples,
            de_method="csd_celltype_contrast",
            notes=f"CSD set contrast: ({' & '.join(pos_names)}) MINUS ({' | '.join(exclude_names) or 'none'})",
        )

    # A. Kang 2018 Immune IFN-beta Cell-Type CSD (all donor-paired!)
    mono = "sc_ifnb_cd14_monocytes_donor_paired"
    cd4 = "sc_ifnb_cd4_t_cells_donor_paired"
    bcell = "sc_ifnb_b_cells_donor_paired"
    nk = "sc_ifnb_nk_cells_donor_paired"

    for c in (
        _make_diff_contrast(
            "csd_ifnb_pan_immune_shared",
            "csd_single_cell",
            "CSD Shared Pan-Immune IFN-beta Core (>=3 of Mono, CD4 T, B, NK; donor-paired)",
            pos_names=[mono, cd4, bcell, nk],
            exclude_names=[],
            min_pos_hits=3,
        ),
        _make_diff_contrast(
            "csd_ifnb_myeloid_only",
            "csd_single_cell",
            "CSD Myeloid-Specific IFN-beta: CD14+ Monocytes MINUS (CD4 T | B | NK)",
            pos_names=[mono],
            exclude_names=[cd4, bcell, nk],
            min_pos_hits=1,
        ),
        _make_diff_contrast(
            "csd_ifnb_lymphoid_only",
            "csd_single_cell",
            "CSD Lymphoid-Specific IFN-beta: (CD4 T | B | NK) MINUS CD14+ Monocytes",
            pos_names=[cd4, bcell, nk],
            exclude_names=[mono],
            min_pos_hits=1,
        ),
    ):
        if c is not None:
            csd_out.append(c)

    # B. Smajic 2022 Parkinson's Midbrain Cell-Type CSD (all donor pseudobulk!)
    mg_up = "sc_pd_microglia_up_donor_pb"
    ast_up = "sc_pd_astrocytes_up_donor_pb"
    oli_up = "sc_pd_oligodendrocytes_up_donor_pb"
    exc_up = "sc_pd_excitatory_up_donor_pb"
    exc_dn = "sc_pd_excitatory_down_donor_pb"
    inh_dn = "sc_pd_inhibitory_down_donor_pb"
    mg_dn = "sc_pd_microglia_down_donor_pb"
    ast_dn = "sc_pd_astrocytes_down_donor_pb"
    oli_dn = "sc_pd_oligodendrocytes_down_donor_pb"

    for c in (
        _make_diff_contrast(
            "csd_pd_microglia_only_up",
            "csd_single_cell_pd",
            "CSD PD Microglia-Specific UP: Microglia MINUS (Astrocytes | Oligodendrocytes | Excitatory)",
            pos_names=[mg_up],
            exclude_names=[ast_up, oli_up, exc_up],
            min_pos_hits=1,
        ),
        _make_diff_contrast(
            "csd_pd_astrocyte_only_up",
            "csd_single_cell_pd",
            "CSD PD Astrocyte-Specific UP: Astrocytes MINUS (Microglia | Oligodendrocytes | Excitatory)",
            pos_names=[ast_up],
            exclude_names=[mg_up, oli_up, exc_up],
            min_pos_hits=1,
        ),
        _make_diff_contrast(
            "csd_pd_neuron_only_down",
            "csd_single_cell_pd",
            "CSD PD Neuron-Specific DOWN: (Excitatory | Inhibitory) MINUS (Microglia | Astrocytes | Oligodendrocytes)",
            pos_names=[exc_dn, inh_dn],
            exclude_names=[mg_dn, ast_dn, oli_dn],
            min_pos_hits=1,
        ),
    ):
        if c is not None:
            csd_out.append(c)

    return csd_out


def download_all_cohorts(include_single_cell: bool = True) -> Dict[str, str]:
    """Download all missing Broad GSEA, NCBI GEO bulk (PD/AD/BC), and Kang 2018 single-cell files."""
    status: Dict[str, str] = {}
    broad_base = "https://data.broadinstitute.org/gsea-msigdb/gsea/dataset_files"
    files = [
        # Broad GSEA classics
        (f"{broad_base}/Diabetes_collapsed_symbols.gct", COHORTS_DIR / "broad" / "Diabetes_collapsed_symbols.gct"),
        (f"{broad_base}/Diabetes.cls", COHORTS_DIR / "broad" / "Diabetes.cls"),
        (f"{broad_base}/Lung_Boston_collapsed_symbols.gct", COHORTS_DIR / "broad" / "Lung_Boston_collapsed_symbols.gct"),
        (f"{broad_base}/Lung_Boston.cls", COHORTS_DIR / "broad" / "Lung_Boston.cls"),
        # GPL570 platform annotation (shared by GSE7621 PD, GSE5281 AD, GSE42568 Breast Cancer)
        ("https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz", COHORTS_DIR / "geo" / "GPL570.annot.gz"),
        # GEO bulk cohorts
        ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE7nnn/GSE7621/matrix/GSE7621_series_matrix.txt.gz", COHORTS_DIR / "geo" / "GSE7621_series_matrix.txt.gz"),
        ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE5nnn/GSE5281/matrix/GSE5281_series_matrix.txt.gz", COHORTS_DIR / "geo" / "GSE5281_series_matrix.txt.gz"),
        ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE42nnn/GSE42568/matrix/GSE42568_series_matrix.txt.gz", COHORTS_DIR / "geo" / "GSE42568_series_matrix.txt.gz"),
    ]
    if include_single_cell:
        files.extend(
            [
                # Kang 2018 GSE96583 (8 paired lupus donors x IFN-beta PBMCs across 7 immune cell types)
                ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_batch2.total.tsne.df.tsv.gz", COHORTS_DIR / "single_cell" / "gse96583" / "GSE96583_batch2.total.tsne.df.tsv.gz"),
                ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_batch2.genes.tsv.gz", COHORTS_DIR / "single_cell" / "gse96583" / "GSE96583_batch2.genes.tsv.gz"),
                ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/GSE96583_RAW.tar", COHORTS_DIR / "single_cell" / "gse96583" / "GSE96583_RAW.tar"),
            ]
        )

    for url, dest in files:
        try:
            _download_file(url, dest)
            status[dest.name] = f"ok ({dest.stat().st_size / 1e6:.2f} MB)"
        except Exception as e:
            status[dest.name] = f"FAILED: {e}"
    return status


if __name__ == "__main__":
    res = download_all_cohorts(include_single_cell=True)
    for k, v in res.items():
        print(f"  {k}: {v}")
