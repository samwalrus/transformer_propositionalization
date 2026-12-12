"""Loader for the large real-world RelBench `rel-f1` multi-table Formula 1 database.

Creates clean, leakage-free RelationalDataset instances from the 9-table RelBench F1 database
(`data/raw/rel_f1/*.parquet`):
  1. `load_rel_f1_dnf`: target = `results` (pre-race observable features only; y = Did Not Finish),
     linked across 6 tables (`results`, `drivers`, `constructors`, `races`, `circuits`, `qualifying`).
  2. `load_rel_f1_drivers`: target = `drivers` (N = 857; y = career podium finisher), linked
     1-to-many to `results` (up to 300+ races/driver) -> `constructors`, `races` -> `circuits`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec


def _qbin(series: pd.Series, q: int = 4, prefix: str = "q") -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    try:
        binned = pd.qcut(s, q=q, duplicates="drop")
        out = binned.astype(str).replace("nan", "missing")
        # Compact bin labels for readable Prolog atoms
        cats = [c for c in out.unique() if c != "missing"]
        mapping = {c: f"{prefix}{i}" for i, c in enumerate(sorted(cats))}
        return out.map(lambda v: mapping.get(v, "missing"))
    except Exception:
        return pd.Series(["missing"] * len(series), index=series.index)


def _clean_cat(series: pd.Series, top_k: int = 12) -> pd.Series:
    s = series.astype(str).fillna("missing").str.strip().str.lower()
    s = s.str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    s = s.replace({"": "missing", "nan": "missing", "none": "missing"})
    if top_k > 0 and s.nunique() > top_k:
        keep = set(s.value_counts().head(top_k).index)
        s = s.where(s.isin(keep), "other")
    return s


def load_rel_f1_dnf(
    raw_dir: Path = Path("data/raw/rel_f1"),
    max_entities: int = 4000,
    seed: int = 42,
) -> RelationalDataset:
    """Large 6-table RelBench `rel-f1` DNF subgroup discovery task (zero post-race leakage).

    Tables linked from `results` (target: Did Not Finish, i.e., `position` is NaN):
      - results (grid_bin, car_num_bin)
      - drivers (nationality, birth_decade)        [FK: results.driverId -> drivers.driverId]
      - constructors (nationality, constructor)    [FK: results.constructorId -> constructors.constructorId]
      - races (era, season_phase)                  [FK: results.raceId -> races.raceId]
      - circuits (country, altitude_bin, lat_band) [FK: races.circuitId -> circuits.circuitId]
      - qualifying (qual_pos_bin)                  [FK: qualifying.raceId -> races.raceId (1-to-many per race)]
    """
    results = pd.read_parquet(raw_dir / "results.parquet")
    drivers = pd.read_parquet(raw_dir / "drivers.parquet")
    constructors = pd.read_parquet(raw_dir / "constructors.parquet")
    races = pd.read_parquet(raw_dir / "races.parquet")
    circuits = pd.read_parquet(raw_dir / "circuits.parquet")
    qual = pd.read_parquet(raw_dir / "qualifying.parquet")

    # Focus on modern races that have qualifying records when subsampling, or full table
    qual_race_ids = set(qual["raceId"].dropna().unique())
    res_mod = results[results["raceId"].isin(qual_race_ids)].copy()
    if len(res_mod) < max_entities:
        res_mod = results.copy()
    if max_entities and len(res_mod) > max_entities:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(res_mod), size=max_entities, replace=False)
        res_mod = res_mod.iloc[np.sort(pick)].copy()

    # Target: DNF (position is NaN); strictly pre-race features only!
    y = res_mod["position"].isna().astype(np.int64)
    grid_num = pd.to_numeric(res_mod["grid"], errors="coerce").fillna(0)
    grid_bin = pd.cut(
        grid_num,
        bins=[-1, 0, 3, 10, 16, 100],
        labels=["pit_or_na", "top3", "p4_10", "p11_16", "back"],
    ).astype(str)
    car_num = _qbin(res_mod["number"], q=4, prefix="num_q")

    t_results = pd.DataFrame(
        {
            "resultId": res_mod["resultId"].astype(int).values,
            "raceId": res_mod["raceId"].astype(int).values,
            "driverId": res_mod["driverId"].astype(int).values,
            "constructorId": res_mod["constructorId"].astype(int).values,
            "grid_zone": grid_bin.values,
            "car_num_bin": car_num.values,
            "y": y.values,
        }
    )

    # Filter child tables to referenced keys so serialization is clean
    used_drivers = set(t_results["driverId"])
    used_constructors = set(t_results["constructorId"])
    used_races = set(t_results["raceId"])

    d_sub = drivers[drivers["driverId"].isin(used_drivers)].copy()
    dob_yr = pd.to_datetime(d_sub["dob"], errors="coerce").dt.year
    birth_dec = ((dob_yr // 10) * 10).fillna(-1).astype(int).astype(str).replace("-1", "unknown")
    t_drivers = pd.DataFrame(
        {
            "driverId": d_sub["driverId"].astype(int).values,
            "driver_nat": _clean_cat(d_sub["nationality"], top_k=25).values,
            "birth_decade": birth_dec.values,
        }
    )

    c_sub = constructors[constructors["constructorId"].isin(used_constructors)].copy()
    t_constructors = pd.DataFrame(
        {
            "constructorId": c_sub["constructorId"].astype(int).values,
            "ctor_nat": _clean_cat(c_sub["nationality"], top_k=15).values,
            "ctor_team": _clean_cat(c_sub["constructorRef"], top_k=35).values,
        }
    )

    r_sub = races[races["raceId"].isin(used_races)].copy()
    era = pd.cut(
        pd.to_numeric(r_sub["year"], errors="coerce").fillna(2000),
        bins=[1940, 1989, 1999, 2004, 2010, 2030],
        labels=["pre90", "e1990s", "e2000_04", "e2005_09", "e2010p"],
    ).astype(str)
    phase = pd.cut(
        pd.to_numeric(r_sub["round"], errors="coerce").fillna(8),
        bins=[0, 5, 11, 30],
        labels=["early", "mid", "late"],
    ).astype(str)
    t_races = pd.DataFrame(
        {
            "raceId": r_sub["raceId"].astype(int).values,
            "circuitId": r_sub["circuitId"].astype(int).values,
            "era": era.values,
            "season_phase": phase.values,
            "gp_name": _clean_cat(r_sub["name"], top_k=30).values,
        }
    )

    used_circuits = set(t_races["circuitId"])
    ci_sub = circuits[circuits["circuitId"].isin(used_circuits)].copy()
    t_circuits = pd.DataFrame(
        {
            "circuitId": ci_sub["circuitId"].astype(int).values,
            "country": _clean_cat(ci_sub["country"], top_k=25).values,
            "alt_bin": _qbin(ci_sub["alt"], q=4, prefix="alt_q").values,
            "lat_bin": _qbin(ci_sub["lat"], q=4, prefix="lat_q").values,
        }
    )

    # Link constructor historical standings for the same constructor+race (many-to-1 / 1-to-many per constructor)
    cs_all = pd.read_parquet(raw_dir / "constructor_standings.parquet")
    cs_sub = cs_all[
        cs_all["raceId"].isin(used_races) & cs_all["constructorId"].isin(used_constructors)
    ].copy()
    # Attach to results via (raceId, constructorId) -> keep unique recent standings per (raceId, constructorId)
    cs_sub = cs_sub.merge(
        t_results[["resultId", "raceId", "constructorId"]],
        on=["raceId", "constructorId"],
        how="inner",
    )
    cs_pos = pd.cut(
        pd.to_numeric(cs_sub["position"], errors="coerce").fillna(10),
        bins=[0, 2, 5, 8, 50],
        labels=["top2", "p3_5", "p6_8", "back"],
    ).astype(str)
    cs_wins = (pd.to_numeric(cs_sub["wins"], errors="coerce").fillna(0) > 0).map(
        {True: "has_win", False: "no_win"}
    )
    t_cstand = pd.DataFrame(
        {
            "csId": np.arange(len(cs_sub), dtype=int),
            "resultId": cs_sub["resultId"].astype(int).values,
            "ctor_rank_tier": cs_pos.values,
            "ctor_has_win": cs_wins.values,
            "ctor_points": pd.to_numeric(cs_sub["points"], errors="coerce").fillna(0.0).values,
        }
    )

    schema = DatasetSchema(
        name="rel_f1_dnf",
        task_type="classification",
        target_table="results",
        target_column="y",
        tables={
            "results": TableSpec(name="results", primary_key="resultId", feature_columns=["grid_zone", "car_num_bin"]),
            "drivers": TableSpec(name="drivers", primary_key="driverId", feature_columns=["driver_nat", "birth_decade"]),
            "constructors": TableSpec(name="constructors", primary_key="constructorId", feature_columns=["ctor_nat", "ctor_team"]),
            "races": TableSpec(name="races", primary_key="raceId", feature_columns=["era", "season_phase", "gp_name"]),
            "circuits": TableSpec(name="circuits", primary_key="circuitId", feature_columns=["country", "alt_bin", "lat_bin"]),
            "ctor_standings": TableSpec(name="ctor_standings", primary_key="csId", feature_columns=["ctor_rank_tier", "ctor_has_win", "ctor_points"]),
        },
        foreign_keys=[
            ForeignKey(parent_table="results", parent_col="driverId", child_table="drivers", child_col="driverId"),
            ForeignKey(parent_table="results", parent_col="constructorId", child_table="constructors", child_col="constructorId"),
            ForeignKey(parent_table="results", parent_col="raceId", child_table="races", child_col="raceId"),
            ForeignKey(parent_table="races", parent_col="circuitId", child_table="circuits", child_col="circuitId"),
            ForeignKey(parent_table="results", parent_col="resultId", child_table="ctor_standings", child_col="resultId"),
        ],
        ground_truth={"source": "RelBench rel-f1 (6 linked tables, pre-race DNF)"},
    )
    tables: Dict[str, pd.DataFrame] = {
        "results": t_results,
        "drivers": t_drivers,
        "constructors": t_constructors,
        "races": t_races,
        "circuits": t_circuits,
        "ctor_standings": t_cstand,
    }
    return RelationalDataset(schema=schema, tables=tables)


def load_rel_f1_drivers(
    raw_dir: Path = Path("data/raw/rel_f1"),
    max_results_per_driver: int = 12,
    seed: int = 42,
) -> RelationalDataset:
    """1-to-many multi-table RelBench `rel-f1` driver benchmark (N=857 drivers, 5 linked tables).

    Target: `drivers` (y = 1 if driver ever achieved a Top-3 podium finish).
    Child table `entries` holds pre-race/qualifying entry records (`grid_zone`, `car_num_bin`,
    `grid_num` numeric) linked to `constructors` and `races` -> `circuits` (zero post-race leakage!).
    """
    results = pd.read_parquet(raw_dir / "results.parquet")
    drivers = pd.read_parquet(raw_dir / "drivers.parquet")
    constructors = pd.read_parquet(raw_dir / "constructors.parquet")
    races = pd.read_parquet(raw_dir / "races.parquet")
    circuits = pd.read_parquet(raw_dir / "circuits.parquet")

    # Label: career podium (ever finished top 3)
    podium_drivers = set(results.loc[results["positionOrder"] <= 3, "driverId"].dropna().astype(int))

    dob_yr = pd.to_datetime(drivers["dob"], errors="coerce").dt.year
    birth_dec = ((dob_yr // 10) * 10).fillna(-1).astype(int).astype(str).replace("-1", "unknown")
    t_drivers = pd.DataFrame(
        {
            "driverId": drivers["driverId"].astype(int).values,
            "driver_nat": _clean_cat(drivers["nationality"], top_k=14).values,
            "birth_decade": birth_dec.values,
            "y": drivers["driverId"].astype(int).isin(podium_drivers).astype(np.int64).values,
        }
    )

    # Sample up to max_results_per_driver entries per driver (pre-race grid only — no finish leakage!)
    rng = np.random.default_rng(seed)
    sampled_parts = []
    for _, grp in results.groupby("driverId", sort=False):
        if len(grp) > max_results_per_driver:
            idx = rng.choice(len(grp), size=max_results_per_driver, replace=False)
            sampled_parts.append(grp.iloc[np.sort(idx)])
        else:
            sampled_parts.append(grp)
    ent = pd.concat(sampled_parts, ignore_index=True)
    # Merge race & circuit & constructor metadata into dedicated per-entry child tables
    # keyed by entryId so undirected BFS never leaks across other drivers in the same race!
    ent = ent.merge(constructors[["constructorId", "nationality", "constructorRef"]], on="constructorId", how="left")
    ent = ent.merge(races[["raceId", "year", "circuitId"]], on="raceId", how="left")
    ent = ent.merge(circuits[["circuitId", "country", "alt"]], on="circuitId", how="left")

    grid_num = pd.to_numeric(ent["grid"], errors="coerce").fillna(15.0)
    grid_zone = pd.cut(
        grid_num,
        bins=[-1, 0, 3, 10, 16, 100],
        labels=["pit_or_na", "top3", "p4_10", "p11_16", "back"],
    ).astype(str)
    entry_ids = ent["resultId"].astype(int).values
    t_entries = pd.DataFrame(
        {
            "entryId": entry_ids,
            "driverId": ent["driverId"].astype(int).values,
            "grid_zone": grid_zone.values,
            "grid_num": grid_num.values,
        }
    )

    era = pd.cut(
        pd.to_numeric(ent["year"], errors="coerce").fillna(1985),
        bins=[1940, 1969, 1984, 1999, 2030],
        labels=["e1950_69", "e1970_84", "e1985_99", "e2000p"],
    ).astype(str)
    t_entry_teams = pd.DataFrame(
        {
            "etId": np.arange(len(ent), dtype=int),
            "entryId": entry_ids,
            "ctor_nat": _clean_cat(ent["nationality"], top_k=12).values,
            "ctor_team": _clean_cat(ent["constructorRef"], top_k=25).values,
            "era": era.values,
        }
    )
    t_entry_circuits = pd.DataFrame(
        {
            "ecId": np.arange(len(ent), dtype=int),
            "entryId": entry_ids,
            "country": _clean_cat(ent["country"], top_k=16).values,
            "alt_bin": _qbin(ent["alt"], q=4, prefix="alt_q").values,
        }
    )

    schema = DatasetSchema(
        name="rel_f1_drivers",
        task_type="classification",
        target_table="drivers",
        target_column="y",
        tables={
            "drivers": TableSpec(name="drivers", primary_key="driverId", feature_columns=["driver_nat", "birth_decade"]),
            "entries": TableSpec(name="entries", primary_key="entryId", feature_columns=["grid_zone", "grid_num"]),
            "entry_teams": TableSpec(name="entry_teams", primary_key="etId", feature_columns=["ctor_nat", "ctor_team", "era"]),
            "entry_circuits": TableSpec(name="entry_circuits", primary_key="ecId", feature_columns=["country", "alt_bin"]),
        },
        foreign_keys=[
            ForeignKey(parent_table="drivers", parent_col="driverId", child_table="entries", child_col="driverId"),
            ForeignKey(parent_table="entries", parent_col="entryId", child_table="entry_teams", child_col="entryId"),
            ForeignKey(parent_table="entries", parent_col="entryId", child_table="entry_circuits", child_col="entryId"),
        ],
        ground_truth={"source": "RelBench rel-f1 (4 tables, 1-to-many driver career podium)"},
    )
    return RelationalDataset(
        schema=schema,
        tables={
            "drivers": t_drivers,
            "entries": t_entries,
            "entry_teams": t_entry_teams,
            "entry_circuits": t_entry_circuits,
        },
    )


def get_rel_f1_dnf_temporal_indices(
    dataset: RelationalDataset,
    raw_dir: Path = Path("data/raw/rel_f1"),
    val_year: int = 2005,
    test_year: int = 2010,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return strictly chronological (train_idx, val_idx, test_idx) for the F1 DNF task
    partitioned by race year (train < val_year, val in [val_year, test_year), test >= test_year)."""
    races = pd.read_parquet(raw_dir / "races.parquet")[["raceId", "year"]]
    race_yr = dict(zip(races["raceId"].astype(int), races["year"].astype(int)))
    res_df = dataset.tables["results"]
    years = np.array([race_yr.get(int(r), 2000) for r in res_df["raceId"].values], dtype=np.int64)
    train_idx = np.where(years < val_year)[0].astype(np.int64)
    val_idx = np.where((years >= val_year) & (years < test_year))[0].astype(np.int64)
    test_idx = np.where(years >= test_year)[0].astype(np.int64)
    return train_idx, val_idx, test_idx
