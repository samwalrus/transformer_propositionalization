"""Download real public genomics benchmarks, standard GO, Reactome, and human GO-CAMs.

Saves all raw files under `data/raw/genomics/` (gitignored):
  1. Subramanian et al. (PNAS 2005) canonical GSEA datasets from Broad Institute:
     - P53_collapsed_symbols.gct, P53.cls
     - Leukemia_collapsed_symbols.gct, Leukemia.cls
     - c2.symbols.gmt (original PNAS 2005 curated pathways)
  2. Standard Gene Ontology:
     - go-basic.obo
     - goa_human.gaf.gz (Homo sapiens GOA annotations)
  3. Reactome human pathways:
     - ReactomePathways.gmt.zip
  4. Real Human GO-CAMs (Gene Ontology Causal Activity Models, NCBITaxon:9606):
     - Queries current.geneontology.org / GO API to download human GO-CAM JSON models.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import os
import re
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

OUT_DIR = Path("data/raw/genomics")
GOCAM_DIR = OUT_DIR / "gocam_human_json"

USER_AGENT = "RelSQ-Genomics-Benchmark/1.0 (Cardiff University research)"


def _download(url: str, dest: Path, timeout: int = 60) -> bool:
    if dest.exists() and dest.stat().st_size > 100:
        print(f"[skip] {dest} ({dest.stat().st_size:,} bytes)")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"[ok]   {dest} ({len(data):,} bytes) <- {url}")
        return True
    except Exception as e:
        print(f"[fail] {url}: {e}")
        return False


def _fetch_text(url: str, timeout: int = 45) -> Optional[str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        print(f"[fail] fetch {url}: {e}")
        return None


def download_broad_gsea_benchmarks() -> None:
    base = "https://data.broadinstitute.org/gsea-msigdb/gsea/dataset_files"
    files = [
        "P53_collapsed_symbols.gct",
        "P53.cls",
        "Leukemia_collapsed_symbols.gct",
        "Leukemia.cls",
        "c2.symbols.gmt",
    ]
    for fn in files:
        _download(f"{base}/{fn}", OUT_DIR / "broad_gsea" / fn)


def download_standard_go_and_reactome() -> None:
    _download(
        "https://purl.obolibrary.org/obo/go/go-basic.obo",
        OUT_DIR / "go" / "go-basic.obo",
        timeout=120,
    )
    # Try current GOA human GAF; fallback to newer organism-folder name if relocated
    gaf_dest = OUT_DIR / "go" / "goa_human.gaf.gz"
    gaf_urls = [
        "https://current.geneontology.org/annotations/goa_human.gaf.gz",
        "https://current.geneontology.org/annotations/gaf/HUMAN-uniprot.gaf.gz",
        "https://release.geneontology.org/2024-06-17/annotations/goa_human.gaf.gz",
    ]
    for u in gaf_urls:
        if _download(u, gaf_dest, timeout=180):
            break

    # Reactome official human pathways GMT
    _download(
        "https://reactome.org/download/current/ReactomePathways.gmt.zip",
        OUT_DIR / "reactome" / "ReactomePathways.gmt.zip",
        timeout=120,
    )
    zip_path = OUT_DIR / "reactome" / "ReactomePathways.gmt.zip"
    gmt_path = OUT_DIR / "reactome" / "ReactomePathways.gmt"
    if zip_path.exists() and not gmt_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(OUT_DIR / "reactome")
            print(f"[ok]   extracted Reactome GMT: {zf.namelist()}")


def download_human_gocams() -> None:
    """Download human (NCBITaxon:9606) GO-CAM models in official LinkML/Minerva JSON format."""
    GOCAM_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(GOCAM_DIR.glob("*.json"))
    if len(existing) >= 500:
        print(f"[skip] already have {len(existing)} human GO-CAM JSON models in {GOCAM_DIR}")
        return

    # Strategy 1: Parse official index-json/index.html and json/index.html on current.geneontology.org
    idx_html = _fetch_text("https://current.geneontology.org/go-cams/index-json/index.html", timeout=45)
    models_index = None
    if idx_html:
        idx_links = re.findall(r'href="([^"]+)"', idx_html)
        print(f"[info] index-json links: {idx_links[:20]}")
        for l in idx_links:
            if l.endswith(".json") or l.endswith(".json.gz"):
                full_u = l if l.startswith("http") else "https://current.geneontology.org/go-cams/index-json/" + l.lstrip("/")
                full_u = full_u.replace("http://", "https://")
                dest = OUT_DIR / "gocam_index" / Path(l).name
                if _download(full_u, dest, timeout=120):
                    if "model" in Path(l).name.lower():
                        raw = gzip.open(dest, "rt").read() if dest.suffix == ".gz" else dest.read_text()
                        models_index = json.loads(raw)
                        print(f"[ok]   parsed {dest.name}: type={type(models_index).__name__}, len={len(models_index)}")

    json_html = _fetch_text("https://current.geneontology.org/go-cams/json/index.html", timeout=45)
    if json_html:
        j_links = re.findall(r'href="([^"]+)"', json_html)
        print(f"[info] go-cams/json links sample ({len(j_links)} total): {j_links[:15]}")
        # If there is a bulk tarball or zip, download & extract human models directly!
        for l in j_links:
            if any(l.endswith(ext) for ext in (".tar.gz", ".tgz", ".zip", ".jsonl.gz", ".json.gz")):
                full_u = l if l.startswith("http") else "https://current.geneontology.org/go-cams/json/" + l.lstrip("/")
                full_u = full_u.replace("http://", "https://")
                tar_dest = OUT_DIR / Path(l).name
                if _download(full_u, tar_dest, timeout=300):
                    if l.endswith((".tar.gz", ".tgz")):
                        print(f"[info] Extracting human models from {tar_dest}...")
                        count = 0
                        with tarfile.open(tar_dest, "r:gz") as tf:
                            for mem in tf.getmembers():
                                if not mem.isfile() or not mem.name.endswith(".json"):
                                    continue
                                fobj = tf.extractfile(mem)
                                if fobj is None:
                                    continue
                                raw = fobj.read()
                                if b"9606" in raw or b"Homo sapiens" in raw:
                                    (GOCAM_DIR / Path(mem.name).name).write_bytes(raw)
                                    count += 1
                        print(f"[ok]   extracted {count} human GO-CAM JSON models from {tar_dest.name}")
                        if count >= 100:
                            return

    # Strategy 3: Use official taxon_index.json["NCBITaxon:9606"] to fetch ALL human GO-CAM models!
    human_ids: List[str] = []
    taxon_path = OUT_DIR / "gocam_index" / "taxon_index.json"
    if taxon_path.exists():
        tidx = json.loads(taxon_path.read_text())
        for k, v in tidx.items():
            if "9606" in str(k):
                human_ids.extend(str(m).split("/")[-1].replace("gomodel:", "") for m in v)
        print(f"[info] Found {len(human_ids)} human GO-CAM model IDs in taxon_index.json")

    if not human_ids:
        print("[warn] Could not discover human GO-CAM model IDs automatically.")
        return

    human_ids = sorted(set(human_ids))

    def _fetch_one(mid: str) -> Tuple[str, bool]:
        out_f = GOCAM_DIR / f"{mid}.json"
        if out_f.exists() and out_f.stat().st_size > 100:
            return mid, True
        u = f"https://current.geneontology.org/go-cams/json/{mid}.json"
        txt = _fetch_text(u, timeout=30)
        if txt and len(txt) > 100 and txt.lstrip().startswith("{"):
            out_f.write_text(txt)
            return mid, True
        return mid, False

    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        for i, (mid, success) in enumerate(ex.map(_fetch_one, human_ids), 1):
            if success:
                ok += 1
            if i % 250 == 0 or i == len(human_ids):
                print(f"[prog] GO-CAM models: {ok}/{i} downloaded (total {len(human_ids)})")
    print(f"[done] Downloaded {ok} human GO-CAM JSON models into {GOCAM_DIR}")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    download_broad_gsea_benchmarks()
    download_standard_go_and_reactome()
    download_human_gocams()
