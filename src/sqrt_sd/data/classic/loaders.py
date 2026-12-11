"""Downloaders and canonical converters for classic relational / ILP benchmarks.

All datasets are sourced from public academic repositories associated with Lavrač, Perovšek,
and Škrlj's Wordification (`xflows/rdm`) and PropStar (`SkBlaz/PropStar`) benchmarks, and
converted into SQRT's canonical multi-table `RelationalDataset` format (`tables/*.csv` +
`schema.json`).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from sqrt_sd.data.classic.preprocessing import (
    discretize_numeric_columns,
    parse_mysql_dump,
    read_rdm_csv,
)
from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec

CLASSIC_DATASETS = (
    "trains",
    "mutagenesis_188",
    "mutagenesis_42",
    "carcinogenesis",
)

_RDM_BASE = "https://raw.githubusercontent.com/xflows/rdm/master/examples/data"
_PROPSTAR_BASE = "https://raw.githubusercontent.com/SkBlaz/PropStar/master/sql_data"


def _download_file(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "sqrt-sd/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def _clean_categorical(series: pd.Series) -> pd.Series:
    return series.fillna("missing").astype(str).str.strip().replace({"": "missing", "nan": "missing"})


def load_trains(raw_dir: Path, force_download: bool = False) -> RelationalDataset:
    """Michalski's East-West Trains (20 trains, 63 cars) from `xflows/rdm`."""
    base = raw_dir / "trains"
    trains_csv = _download_file(f"{_RDM_BASE}/trains/trains.csv", base / "trains.csv", force_download)
    cars_csv = _download_file(f"{_RDM_BASE}/trains/cars.csv", base / "cars.csv", force_download)

    trains_df = read_rdm_csv(trains_csv)
    cars_df = read_rdm_csv(cars_csv)

    trains_df["y"] = (trains_df["direction"].astype(str).str.strip().str.lower() == "east").astype(np.int64)
    car_feat_cols = ["position", "shape", "len", "sides", "roof", "wheels", "load_shape", "load_num"]
    for col in car_feat_cols:
        cars_df[col] = _clean_categorical(cars_df[col])

    schema = DatasetSchema(
        name="trains",
        task_type="classification",
        target_table="trains",
        target_column="y",
        tables={
            "trains": TableSpec(name="trains", primary_key="id", feature_columns=[]),
            "cars": TableSpec(name="cars", primary_key="id", feature_columns=car_feat_cols),
        },
        foreign_keys=[
            ForeignKey(
                child_table="cars",
                child_col="tid",
                parent_table="trains",
                parent_col="id",
                relation_name="has_car",
            )
        ],
        ground_truth={
            "source": "xflows/rdm (Michalski East-West Trains, 20 trains)",
            "positive_class": "east",
            "classic_hypothesis": "exists c: cars.len(c)=short AND cars.roof(c)!=none",
        },
    )
    ds = RelationalDataset(schema=schema, tables={"trains": trains_df, "cars": cars_df})
    ds.validate()
    return ds


def load_mutagenesis_188(
    raw_dir: Path,
    n_bins: int = 4,
    force_download: bool = False,
) -> RelationalDataset:
    """Mutagenesis 188 (188 molecules, 4,893 atoms, 5,243 bonds) from `xflows/rdm`."""
    base = raw_dir / "mutagenesis_188"
    mol_csv = _download_file(f"{_RDM_BASE}/mutagenesis/molecule.csv", base / "molecule.csv", force_download)
    atom_csv = _download_file(f"{_RDM_BASE}/mutagenesis/atom.csv", base / "atom.csv", force_download)
    bond_csv = _download_file(f"{_RDM_BASE}/mutagenesis/bond.csv", base / "bond.csv", force_download)

    mol_df = read_rdm_csv(mol_csv)
    atom_df = read_rdm_csv(atom_csv)
    bond_df = read_rdm_csv(bond_csv)

    mol_df["y"] = (mol_df["mutagenic"].astype(str).str.strip().str.lower() == "yes").astype(np.int64)
    mol_df["ind1"] = _clean_categorical(mol_df["ind1"])
    mol_df["inda"] = _clean_categorical(mol_df["inda"])
    mol_df, mol_bin_cols, mol_edges = discretize_numeric_columns(mol_df, ["logp", "lumo"], n_bins=n_bins)

    atom_df["element"] = _clean_categorical(atom_df["element"])
    atom_df["atype"] = _clean_categorical(atom_df["atype"])
    atom_df, atom_bin_cols, atom_edges = discretize_numeric_columns(atom_df, ["charge"], n_bins=n_bins)

    # Synthesize surrogate primary key for bond (composite PK in source)
    bond_df = bond_df.copy()
    bond_df.insert(0, "bond_id", np.arange(len(bond_df), dtype=np.int64))
    bond_df["btype"] = _clean_categorical(bond_df["btype"])

    schema = DatasetSchema(
        name="mutagenesis_188",
        task_type="classification",
        target_table="molecule",
        target_column="y",
        tables={
            "molecule": TableSpec(
                name="molecule",
                primary_key="molecule_id",
                feature_columns=["ind1", "inda"] + mol_bin_cols,
            ),
            "atom": TableSpec(
                name="atom",
                primary_key="atom_id",
                feature_columns=["element", "atype"] + atom_bin_cols,
            ),
            "bond": TableSpec(
                name="bond",
                primary_key="bond_id",
                feature_columns=["btype"],
            ),
        },
        foreign_keys=[
            ForeignKey(
                child_table="atom",
                child_col="molecule_id",
                parent_table="molecule",
                parent_col="molecule_id",
                relation_name="has_atom",
            ),
            ForeignKey(
                child_table="bond",
                child_col="atom1_id",
                parent_table="atom",
                parent_col="atom_id",
                relation_name="bond_atom1",
            ),
            ForeignKey(
                child_table="bond",
                child_col="atom2_id",
                parent_table="atom",
                parent_col="atom_id",
                relation_name="bond_atom2",
            ),
        ],
        ground_truth={
            "source": "xflows/rdm (Srinivasan et al. Mutagenesis 188)",
            "positive_class": "mutagenic=yes",
            "n_bins": n_bins,
            "bin_edges": {"molecule": mol_edges, "atom": atom_edges},
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={"molecule": mol_df, "atom": atom_df, "bond": bond_df},
    )
    ds.validate()
    return ds


def load_mutagenesis_42(
    raw_dir: Path,
    n_bins: int = 4,
    force_download: bool = False,
) -> RelationalDataset:
    """Mutagenesis 42 with multi-hop ring tables from `xflows/rdm`."""
    base = raw_dir / "mutagenesis_42"
    files = {}
    for fname in ("drugs.csv", "atoms.csv", "bonds.csv", "rings.csv", "ring_atom.csv", "ring_strucs.csv"):
        files[fname] = _download_file(f"{_RDM_BASE}/mutagenesis42/{fname}", base / fname, force_download)

    drugs_df = read_rdm_csv(files["drugs.csv"])
    atoms_df = read_rdm_csv(files["atoms.csv"])
    bonds_df = read_rdm_csv(files["bonds.csv"])
    rings_df = read_rdm_csv(files["rings.csv"])
    ring_atom_df = read_rdm_csv(files["ring_atom.csv"])
    ring_strucs_df = read_rdm_csv(files["ring_strucs.csv"])

    # Target label `active` (NOTE: exclude `act` continuous activity score from features to prevent leakage!)
    drugs_df["y"] = pd.to_numeric(drugs_df["active"], errors="coerce").fillna(0).astype(np.int64)
    drugs_df["ind1"] = _clean_categorical(drugs_df["ind1"])
    drugs_df["inda"] = _clean_categorical(drugs_df["inda"])
    drugs_df, drug_bin_cols, drug_edges = discretize_numeric_columns(drugs_df, ["logp", "lumo"], n_bins=n_bins)

    atoms_df["element"] = _clean_categorical(atoms_df["element"])
    atoms_df["atom_type"] = _clean_categorical(atoms_df["atom_type"])
    atoms_df, atom_bin_cols, atom_edges = discretize_numeric_columns(atoms_df, ["charge"], n_bins=n_bins)

    bonds_df["bond_type"] = _clean_categorical(bonds_df["bond_type"])

    # Join `rings` with `ring_strucs` so each ring entity carries its drug_id and ring_name cleanly
    ring_merged = rings_df.merge(
        ring_strucs_df.rename(columns={"id": "ring_struc_id", "name": "ring_name"}),
        on="ring_struc_id",
        how="left",
    )
    ring_merged["ring_name"] = _clean_categorical(ring_merged["ring_name"])

    # Give pure join table `ring_atom` a crisp structural predicate so atom <-> ring_atom <-> ring stays linked
    ring_atom_df = ring_atom_df.copy()
    ring_atom_df["membership"] = "in_ring"

    schema = DatasetSchema(
        name="mutagenesis_42",
        task_type="classification",
        target_table="drugs",
        target_column="y",
        tables={
            "drugs": TableSpec(
                name="drugs",
                primary_key="id",
                feature_columns=["ind1", "inda"] + drug_bin_cols,
            ),
            "atoms": TableSpec(
                name="atoms",
                primary_key="id",
                feature_columns=["element", "atom_type"] + atom_bin_cols,
            ),
            "bonds": TableSpec(
                name="bonds",
                primary_key="id",
                feature_columns=["bond_type"],
            ),
            "rings": TableSpec(
                name="rings",
                primary_key="id",
                feature_columns=["ring_name"],
            ),
            "ring_atom": TableSpec(
                name="ring_atom",
                primary_key="id",
                feature_columns=["membership"],
            ),
        },
        foreign_keys=[
            ForeignKey("atoms", "drug_id", "drugs", "id", "has_atom"),
            ForeignKey("bonds", "drug_id", "drugs", "id", "has_bond"),
            ForeignKey("bonds", "atom1_id", "atoms", "id", "bond_atom1"),
            ForeignKey("bonds", "atom2_id", "atoms", "id", "bond_atom2"),
            ForeignKey("rings", "drug_id", "drugs", "id", "has_ring"),
            ForeignKey("ring_atom", "ring_id", "rings", "id", "ring_contains"),
            ForeignKey("ring_atom", "atom_id", "atoms", "id", "atom_in_ring"),
        ],
        ground_truth={
            "source": "xflows/rdm (Mutagenesis 42 with structural rings)",
            "positive_class": "active=1",
            "note": "Excluded continuous `act` column from features to avoid target leakage.",
            "n_bins": n_bins,
            "bin_edges": {"drugs": drug_edges, "atoms": atom_edges},
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={
            "drugs": drugs_df,
            "atoms": atoms_df,
            "bonds": bonds_df,
            "rings": ring_merged,
            "ring_atom": ring_atom_df,
        },
    )
    ds.validate()
    return ds


def load_carcinogenesis(
    raw_dir: Path,
    n_bins: int = 4,
    force_download: bool = False,
) -> RelationalDataset:
    """Carcinogenesis / PTE (330 compounds, atoms, typed chemical bonds) from `SkBlaz/PropStar`."""
    base = raw_dir / "carcinogenesis"
    sql_path = _download_file(f"{_PROPSTAR_BASE}/cacn.sql", base / "cacn.sql", force_download)
    sql_text = sql_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_mysql_dump(sql_text)

    canc_df = parsed["canc"].copy()
    atom_df = parsed["atom"].copy()

    # Target: class in {'+', '-'} or {'1', '0'}
    cls_str = canc_df["class"].astype(str).str.strip().str.lower()
    canc_df["y"] = cls_str.isin(["+", "1", "yes", "true", "pos", "positive"]).astype(np.int64)

    atom_df["name"] = _clean_categorical(atom_df["name"])
    atom_df["atomtype"] = _clean_categorical(atom_df["atomtype"])
    # In PropStar's cacn.sql, `charge` is already pre-discretized into interval labels;
    # only quantile-bin if it is numeric.
    num_charge = pd.to_numeric(atom_df["charge"], errors="coerce")
    if num_charge.notna().mean() > 0.5:
        atom_df, atom_charge_cols, atom_edges = discretize_numeric_columns(
            atom_df, ["charge"], n_bins=n_bins
        )
    else:
        atom_df["charge"] = _clean_categorical(atom_df["charge"])
        atom_charge_cols = ["charge"]
        atom_edges = {}

    # Unify sbond_1, sbond_2, sbond_3, sbond_7 into one clean undirected `bond` table
    bond_frames: List[pd.DataFrame] = []
    for btype in ("1", "2", "3", "7"):
        tkey = f"sbond_{btype}"
        if tkey in parsed and len(parsed[tkey]) > 0:
            bdf = parsed[tkey].copy()
            rename_map: Dict[str, str] = {}
            for c in bdf.columns:
                cl = c.lower()
                if "drug" in cl:
                    rename_map[c] = "drug"
                elif cl in ("atom1", "atomid1", "atom_1", "a1", "atomid"):
                    rename_map[c] = "atom1"
                elif cl in ("atom2", "atomid2", "atom_2", "a2", "atomid_2"):
                    rename_map[c] = "atom2"
            bdf = bdf.rename(columns=rename_map)
            bdf = bdf[["drug", "atom1", "atom2"]].copy()
            # Deduplicate symmetric directed bond rows (a1, a2) and (a2, a1)
            a_lo = np.minimum(bdf["atom1"].astype(str), bdf["atom2"].astype(str))
            a_hi = np.maximum(bdf["atom1"].astype(str), bdf["atom2"].astype(str))
            bdf["atom1"] = a_lo
            bdf["atom2"] = a_hi
            bdf["bond_type"] = f"type_{btype}"
            bdf = bdf.drop_duplicates(subset=["drug", "atom1", "atom2", "bond_type"])
            bond_frames.append(bdf)

    bond_df = pd.concat(bond_frames, ignore_index=True) if bond_frames else pd.DataFrame(
        columns=["drug", "atom1", "atom2", "bond_type"]
    )
    bond_df.insert(0, "bond_id", np.arange(len(bond_df), dtype=np.int64))

    # Keep only valid FK rows referencing existing drugs/atoms
    valid_drugs = set(canc_df["drug_id"].tolist())
    atom_df = atom_df[atom_df["drug"].isin(valid_drugs)].reset_index(drop=True)
    valid_atoms = set(atom_df["atomid"].tolist())
    bond_df = bond_df[
        bond_df["drug"].isin(valid_drugs)
        & bond_df["atom1"].isin(valid_atoms)
        & bond_df["atom2"].isin(valid_atoms)
    ].reset_index(drop=True)

    schema = DatasetSchema(
        name="carcinogenesis",
        task_type="classification",
        target_table="canc",
        target_column="y",
        tables={
            "canc": TableSpec(name="canc", primary_key="drug_id", feature_columns=[]),
            "atom": TableSpec(
                name="atom",
                primary_key="atomid",
                feature_columns=["name", "atomtype"] + atom_charge_cols,
            ),
            "bond": TableSpec(
                name="bond",
                primary_key="bond_id",
                feature_columns=["bond_type"],
            ),
        },
        foreign_keys=[
            ForeignKey("atom", "drug", "canc", "drug_id", "has_atom"),
            ForeignKey("bond", "drug", "canc", "drug_id", "has_bond"),
            ForeignKey("bond", "atom1", "atom", "atomid", "bond_atom1"),
            ForeignKey("bond", "atom2", "atom", "atomid", "bond_atom2"),
        ],
        ground_truth={
            "source": "SkBlaz/PropStar (Carcinogenesis / PTE benchmark)",
            "positive_class": "class=+",
            "n_bins": n_bins,
            "bin_edges": {"atom": atom_edges},
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={"canc": canc_df, "atom": atom_df, "bond": bond_df},
    )
    ds.validate()
    return ds


def prepare_classic_dataset(
    name: str,
    raw_dir: Path | str = Path("data/raw/classic"),
    n_bins: int = 4,
    force_download: bool = False,
) -> RelationalDataset:
    """Download (if needed) and convert a named classic benchmark into a RelationalDataset."""
    rdir = Path(raw_dir)
    if name == "trains":
        return load_trains(rdir, force_download=force_download)
    if name == "mutagenesis_188":
        return load_mutagenesis_188(rdir, n_bins=n_bins, force_download=force_download)
    if name == "mutagenesis_42":
        return load_mutagenesis_42(rdir, n_bins=n_bins, force_download=force_download)
    if name == "carcinogenesis":
        return load_carcinogenesis(rdir, n_bins=n_bins, force_download=force_download)
    raise ValueError(f"Unknown classic dataset '{name}'. Available: {CLASSIC_DATASETS}")
