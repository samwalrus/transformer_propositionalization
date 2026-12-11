"""Additional classic SSD++/DSSD tabular benchmarks and non-recursive Popper/RDM relational datasets.

Datasets:
  - `breast_cancer`: Wisconsin Diagnostic Breast Cancer (SSD++ medical benchmark, via scikit-learn)
  - `tic_tac_toe`: UCI Tic-Tac-Toe Endgame (DSSD/SSD++ 3-conjunct benchmark)
  - `mushroom`: UCI Mushroom (canonical SSD++/DSSD categorical redundancy benchmark, 8,124 rows)
  - `imdb_top`: Multi-table IMDb movies/genres/directors relational DB (`xflows/rdm`)
  - `zendo2_noisy`: Popper non-recursive relational Zendo game (200 scenes, pieces + contact links, 10% noise)
"""

from __future__ import annotations

import re
import sqlite3
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer as _sk_load_breast_cancer

from sqrt_sd.data.classic.preprocessing import discretize_numeric_columns
from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec

EXTRA_DATASETS = (
    "breast_cancer",
    "tic_tac_toe",
    "mushroom",
    "imdb_top",
    "zendo2_noisy",
)

_MUSHROOM_COLS = [
    "class",
    "cap_shape",
    "cap_surface",
    "cap_color",
    "bruises",
    "odor",
    "gill_attachment",
    "gill_spacing",
    "gill_size",
    "gill_color",
    "stalk_shape",
    "stalk_root",
    "stalk_surface_above_ring",
    "stalk_surface_below_ring",
    "stalk_color_above_ring",
    "stalk_color_below_ring",
    "veil_type",
    "veil_color",
    "ring_number",
    "ring_type",
    "spore_print_color",
    "population",
    "habitat",
]

_TTT_COLS = [f"pos_{i}" for i in range(9)] + ["class"]


def _download_if_missing(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "sqrt-sd/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        dest.write_bytes(resp.read())
    return dest


def load_breast_cancer(n_bins: int = 4) -> RelationalDataset:
    """Wisconsin Diagnostic Breast Cancer (569 rows, 30 quantile-binned features — SSD++ benchmark)."""
    bunch = _sk_load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    # Sanitize feature names (no spaces/double-underscores)
    raw_feat_cols = list(bunch.feature_names)
    clean_map = {c: re.sub(r"[^a-zA-Z0-9]+", "_", c).strip("_") for c in raw_feat_cols}
    df = df.rename(columns=clean_map)
    clean_cols = [clean_map[c] for c in raw_feat_cols]

    df.insert(0, "patient_id", np.arange(len(df), dtype=np.int64))
    # Predict malignant (target == 0 in sklearn) as positive class (standard medical subgroup task)
    df["y"] = (df["target"].to_numpy() == 0).astype(np.int64)
    df, bin_cols, edges = discretize_numeric_columns(df, clean_cols, n_bins=n_bins)

    schema = DatasetSchema(
        name="breast_cancer",
        task_type="classification",
        target_table="patients",
        target_column="y",
        tables={
            "patients": TableSpec(
                name="patients",
                primary_key="patient_id",
                feature_columns=bin_cols,
            )
        },
        foreign_keys=[],
        ground_truth={
            "source": "UCI / scikit-learn WDBC (SSD++ medical subgroup benchmark)",
            "positive_class": "malignant",
            "n_bins": n_bins,
        },
    )
    ds = RelationalDataset(schema=schema, tables={"patients": df})
    ds.validate()
    return ds


def load_tic_tac_toe(raw_dir: Path, force_download: bool = False) -> RelationalDataset:
    """UCI Tic-Tac-Toe Endgame (958 rows, 9 categorical squares — DSSD/SSD++ 3-way interaction benchmark)."""
    path = _download_if_missing(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/tic-tac-toe/tic-tac-toe.data",
        raw_dir / "tic_tac_toe" / "tic-tac-toe.data",
        force=force_download,
    )
    df = pd.read_csv(path, header=None, names=_TTT_COLS)
    df.insert(0, "board_id", np.arange(len(df), dtype=np.int64))
    df["y"] = (df["class"].astype(str).str.strip().str.lower() == "positive").astype(np.int64)
    feat_cols = _TTT_COLS[:-1]
    for c in feat_cols:
        df[c] = df[c].astype(str).str.strip()

    schema = DatasetSchema(
        name="tic_tac_toe",
        task_type="classification",
        target_table="boards",
        target_column="y",
        tables={
            "boards": TableSpec(
                name="boards",
                primary_key="board_id",
                feature_columns=feat_cols,
            )
        },
        foreign_keys=[],
        ground_truth={
            "source": "UCI Tic-Tac-Toe Endgame (DSSD / SSD++ benchmark)",
            "positive_class": "x_wins (positive)",
        },
    )
    ds = RelationalDataset(schema=schema, tables={"boards": df})
    ds.validate()
    return ds


def load_mushroom(raw_dir: Path, force_download: bool = False) -> RelationalDataset:
    """UCI Mushroom (8,124 rows, 22 categorical attributes — canonical SSD++/DSSD benchmark)."""
    path = _download_if_missing(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data",
        raw_dir / "mushroom" / "agaricus-lepiota.data",
        force=force_download,
    )
    df = pd.read_csv(path, header=None, names=_MUSHROOM_COLS)
    df.insert(0, "mushroom_id", np.arange(len(df), dtype=np.int64))
    df["y"] = (df["class"].astype(str).str.strip().str.lower() == "p").astype(np.int64)
    feat_cols = [c for c in _MUSHROOM_COLS[1:] if c != "veil_type"]  # veil_type is constant
    for c in feat_cols:
        df[c] = df[c].astype(str).str.strip().replace({"?": "missing"})

    schema = DatasetSchema(
        name="mushroom",
        task_type="classification",
        target_table="mushrooms",
        target_column="y",
        tables={
            "mushrooms": TableSpec(
                name="mushrooms",
                primary_key="mushroom_id",
                feature_columns=feat_cols,
            )
        },
        foreign_keys=[],
        ground_truth={
            "source": "UCI Mushroom (SSD++ / DSSD canonical categorical benchmark)",
            "positive_class": "poisonous (p)",
        },
    )
    ds = RelationalDataset(schema=schema, tables={"mushrooms": df})
    ds.validate()
    return ds


def load_imdb_top(raw_dir: Path, force_download: bool = False) -> RelationalDataset:
    """IMDb Top multi-table relational DB (166 movies, genres, directors, director_genres) from `xflows/rdm`."""
    sqlite_path = _download_if_missing(
        "https://raw.githubusercontent.com/xflows/rdm/master/examples/data/imdb_top/imdb_top.sqlite3",
        raw_dir / "imdb_top" / "imdb_top.sqlite3",
        force=force_download,
    )
    con = sqlite3.connect(str(sqlite_path))
    movies = pd.read_sql("SELECT id, year, quality FROM movies", con)
    m_genres = pd.read_sql("SELECT id, movie_id, genre FROM movies_genres", con)
    m_dirs = pd.read_sql("SELECT id, movie_id, director_id FROM movies_directors", con)
    d_genres = pd.read_sql("SELECT id, director_id, genre, prob FROM directors_genres", con)
    con.close()

    movies["y"] = (movies["quality"].astype(str).str.strip().str.lower() == "good").astype(np.int64)
    movies["year"] = movies["year"].fillna("unknown").astype(str).str.strip()
    m_genres["genre"] = m_genres["genre"].fillna("unknown").astype(str).str.strip()

    # Keep only director records linked to movies in `movies` and give m_dirs a crisp join predicate
    valid_movies = set(movies["id"].tolist())
    m_genres = m_genres[m_genres["movie_id"].isin(valid_movies)].reset_index(drop=True)
    m_dirs = m_dirs[m_dirs["movie_id"].isin(valid_movies)].reset_index(drop=True)
    m_dirs["role"] = "directed_by"
    valid_dirs = set(m_dirs["director_id"].tolist())
    d_genres = d_genres[d_genres["director_id"].isin(valid_dirs)].reset_index(drop=True)
    d_genres["genre"] = d_genres["genre"].fillna("unknown").astype(str).str.strip()
    d_genres["prob"] = d_genres["prob"].fillna("unknown").astype(str).str.strip()

    # Create a clean directors table from valid director_ids with a structural marker
    directors = pd.DataFrame(
        {"director_id": sorted(valid_dirs), "entity_type": "director"}
    )

    schema = DatasetSchema(
        name="imdb_top",
        task_type="classification",
        target_table="movies",
        target_column="y",
        tables={
            "movies": TableSpec(name="movies", primary_key="id", feature_columns=["year"]),
            "movies_genres": TableSpec(name="movies_genres", primary_key="id", feature_columns=["genre"]),
            "movies_directors": TableSpec(name="movies_directors", primary_key="id", feature_columns=["role"]),
            "directors": TableSpec(name="directors", primary_key="director_id", feature_columns=["entity_type"]),
            "directors_genres": TableSpec(
                name="directors_genres", primary_key="id", feature_columns=["genre", "prob"]
            ),
        },
        foreign_keys=[
            ForeignKey("movies_genres", "movie_id", "movies", "id", "has_genre"),
            ForeignKey("movies_directors", "movie_id", "movies", "id", "has_director_link"),
            ForeignKey("movies_directors", "director_id", "directors", "director_id", "is_director"),
            ForeignKey("directors_genres", "director_id", "directors", "director_id", "dir_has_genre"),
        ],
        ground_truth={
            "source": "xflows/rdm (IMDb Top 166 movies multi-table relational DB)",
            "positive_class": "quality=good",
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={
            "movies": movies,
            "movies_genres": m_genres,
            "movies_directors": m_dirs,
            "directors": directors,
            "directors_genres": d_genres,
        },
    )
    ds.validate()
    return ds


def load_zendo2_noisy(raw_dir: Path, force_download: bool = False) -> RelationalDataset:
    """Popper `noisy-zendo2-10` non-recursive relational benchmark (200 scenes, 771 pieces, 156 contacts)."""
    bk_path = _download_if_missing(
        "https://raw.githubusercontent.com/logic-and-learning-lab/Popper/main/examples/noisy-zendo2-10/bk.pl",
        raw_dir / "zendo2_noisy" / "bk.pl",
        force=force_download,
    )
    exs_path = _download_if_missing(
        "https://raw.githubusercontent.com/logic-and-learning-lab/Popper/main/examples/noisy-zendo2-10/exs.pl",
        raw_dir / "zendo2_noisy" / "exs.pl",
        force=force_download,
    )

    # Parse pos/neg scene IDs from exs.pl
    scene_labels: Dict[int, int] = {}
    for line in exs_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(pos|neg)\(zendo\((\d+)\)\)\.", line.strip())
        if m:
            scene_labels[int(m.group(2))] = 1 if m.group(1) == "pos" else 0

    bk_text = bk_path.read_text(encoding="utf-8")

    # Parse unary predicates and binary predicates from bk.pl
    piece_to_scene: Dict[str, int] = {}
    piece_color: Dict[str, str] = {}
    piece_orient: Dict[str, str] = {}
    piece_size_num: Dict[str, int] = {}
    small_vals: Set[int] = set()
    med_vals: Set[int] = set()
    large_vals: Set[int] = set()
    contacts_raw: List[Tuple[str, str]] = []

    for line in bk_text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        m = re.match(r"^([a-z0-9_]+)\(([^)]+)\)\.", s)
        if not m:
            continue
        pred = m.group(1)
        args = [a.strip() for a in m.group(2).split(",")]
        if pred == "piece" and len(args) == 2:
            piece_to_scene[args[1]] = int(args[0])
        elif pred in ("red", "green", "blue") and len(args) == 1:
            piece_color[args[0]] = pred
        elif pred in ("lhs", "rhs", "upright", "strange") and len(args) == 1:
            piece_orient[args[0]] = pred
        elif pred == "size" and len(args) == 2:
            piece_size_num[args[0]] = int(args[1])
        elif pred == "small" and len(args) == 1:
            small_vals.add(int(args[0]))
        elif pred == "medium" and len(args) == 1:
            med_vals.add(int(args[0]))
        elif pred == "large" and len(args) == 1:
            large_vals.add(int(args[0]))
        elif pred == "contact" and len(args) == 2:
            contacts_raw.append((args[0], args[1]))

    scenes_df = pd.DataFrame(
        {
            "scene_id": sorted(scene_labels.keys()),
            "y": [scene_labels[sid] for sid in sorted(scene_labels.keys())],
        }
    )

    piece_rows: List[Dict[str, object]] = []
    for pid, sid in sorted(piece_to_scene.items()):
        if sid not in scene_labels:
            continue
        sz = piece_size_num.get(pid, -1)
        if sz in small_vals:
            sz_cat = "small"
        elif sz in med_vals:
            sz_cat = "medium"
        elif sz in large_vals:
            sz_cat = "large"
        else:
            sz_cat = "unknown"
        piece_rows.append(
            {
                "piece_id": pid,
                "scene_id": sid,
                "color": piece_color.get(pid, "unknown"),
                "orientation": piece_orient.get(pid, "unknown"),
                "size_cat": sz_cat,
            }
        )
    pieces_df = pd.DataFrame(piece_rows)
    valid_pieces = set(pieces_df["piece_id"].tolist())

    # Deduplicate undirected contacts (p1, p2)
    seen_contacts: Set[Tuple[str, str]] = set()
    contact_rows: List[Dict[str, object]] = []
    cid = 0
    for p1, p2 in contacts_raw:
        if p1 not in valid_pieces or p2 not in valid_pieces or p1 == p2:
            continue
        key = (min(p1, p2), max(p1, p2))
        if key in seen_contacts:
            continue
        seen_contacts.add(key)
        contact_rows.append(
            {
                "contact_id": cid,
                "scene_id": piece_to_scene[p1],
                "piece1_id": key[0],
                "piece2_id": key[1],
                "rel_type": "touching",
            }
        )
        cid += 1
    contacts_df = pd.DataFrame(
        contact_rows, columns=["contact_id", "scene_id", "piece1_id", "piece2_id", "rel_type"]
    )

    schema = DatasetSchema(
        name="zendo2_noisy",
        task_type="classification",
        target_table="scenes",
        target_column="y",
        tables={
            "scenes": TableSpec(name="scenes", primary_key="scene_id", feature_columns=[]),
            "pieces": TableSpec(
                name="pieces",
                primary_key="piece_id",
                feature_columns=["color", "orientation", "size_cat"],
            ),
            "contacts": TableSpec(
                name="contacts",
                primary_key="contact_id",
                feature_columns=["rel_type"],
            ),
        },
        foreign_keys=[
            ForeignKey("pieces", "scene_id", "scenes", "scene_id", "has_piece"),
            ForeignKey("contacts", "scene_id", "scenes", "scene_id", "has_contact"),
            ForeignKey("contacts", "piece1_id", "pieces", "piece_id", "contact_p1"),
            ForeignKey("contacts", "piece2_id", "pieces", "piece_id", "contact_p2"),
        ],
        ground_truth={
            "source": "logic-and-learning-lab/Popper (noisy-zendo2-10, 10% label noise)",
            "positive_class": "zendo_valid (pos)",
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={"scenes": scenes_df, "pieces": pieces_df, "contacts": contacts_df},
    )
    ds.validate()
    return ds


def load_windsor_housing_emm(raw_dir: Path, force_download: bool = False) -> RelationalDataset:
    """Windsor Housing (N=546): canonical Correlation-EMM benchmark (Duivesteijn et al., 2016; DSSD).

    Target pair: standardized `price` (y) and standardized `lotsize` (treatment/y2).
    Global Pearson correlation is r = +0.536; descriptive attributes are bedrooms, bathrms,
    stories, driveway, recroom, fullbase, gashw, airco, garagepl, and prefarea.
    """
    path = _download_if_missing(
        "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/Ecdat/Housing.csv",
        raw_dir / "windsor_housing" / "Housing.csv",
        force=force_download,
    )
    df = pd.read_csv(path)
    price = df["price"].to_numpy(dtype=np.float64)
    lotsize = df["lotsize"].to_numpy(dtype=np.float64)
    y1 = (price - price.mean()) / (price.std() + 1e-8)
    y2 = (lotsize - lotsize.mean()) / (lotsize.std() + 1e-8)

    desc_cols = [
        "bedrooms",
        "bathrms",
        "stories",
        "driveway",
        "recroom",
        "fullbase",
        "gashw",
        "airco",
        "garagepl",
        "prefarea",
    ]
    out_df = pd.DataFrame({"house_id": np.arange(len(df), dtype=np.int64)})
    for col in desc_cols:
        out_df[col] = df[col].astype(str)
    out_df["y"] = y1
    out_df["y2"] = y2

    schema = DatasetSchema(
        name="windsor_housing_emm",
        task_type="emm",
        target_table="houses",
        target_column="y",
        treatment_column="y2",
        tables={"houses": TableSpec(name="houses", primary_key="house_id", feature_columns=desc_cols)},
        foreign_keys=[],
        ground_truth={
            "source": "Windsor Housing (Ecdat/Housing; Leman et al. 2008 / DSSD 2012 / EMM 2016)",
            "target_pair": ["price", "lotsize"],
            "global_corr": round(float(np.corrcoef(price, lotsize)[0, 1]), 4),
        },
    )
    ds = RelationalDataset(schema=schema, tables={"houses": out_df})
    ds.validate()
    return ds


def prepare_extra_dataset(
    name: str,
    raw_dir: Path | str = Path("data/raw/extra"),
    n_bins: int = 4,
    force_download: bool = False,
) -> RelationalDataset:
    rdir = Path(raw_dir)
    if name == "breast_cancer":
        return load_breast_cancer(n_bins=n_bins)
    if name == "tic_tac_toe":
        return load_tic_tac_toe(rdir, force_download=force_download)
    if name == "mushroom":
        return load_mushroom(rdir, force_download=force_download)
    if name == "imdb_top":
        return load_imdb_top(rdir, force_download=force_download)
    if name == "zendo2_noisy":
        return load_zendo2_noisy(rdir, force_download=force_download)
    raise ValueError(f"Unknown extra dataset '{name}'. Available: {EXTRA_DATASETS}")
