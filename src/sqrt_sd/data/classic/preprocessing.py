"""Preprocessing utilities for classic relational benchmarks (RDM CSV, MySQL dumps, discretization)."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def read_rdm_csv(path: Path | str) -> pd.DataFrame:
    """Read a python-rdm multi-header CSV file (row 0 = columns, row 1 = types, row 2 = constraints).

    Automatically strips the 2 metadata rows used by `xflows/rdm` CSV files and parses
    standard numeric/string values cleanly.
    """
    p = Path(path)
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    if len(lines) < 4:
        raise ValueError(f"Expected python-rdm CSV with >=4 lines in {p}, got {len(lines)}")
    # Row 0 is header, rows 1-2 are SQL type and key constraint annotations
    header = lines[0]
    body = lines[3:]
    buf = io.StringIO(header + "".join(body))
    return pd.read_csv(buf)


def _split_sql_tuples(values_str: str) -> List[List[object]]:
    """Parse a MySQL `VALUES (...),(...)` string into Python lists of typed values."""
    rows: List[List[object]] = []
    i = 0
    n = len(values_str)
    while i < n:
        # Advance to '('
        while i < n and values_str[i] != "(":
            i += 1
        if i >= n:
            break
        i += 1  # skip '('
        row: List[object] = []
        while i < n:
            while i < n and values_str[i] in " \t\r\n":
                i += 1
            if i >= n:
                break
            if values_str[i] == "'":
                # Quoted SQL string
                i += 1
                chars: List[str] = []
                while i < n:
                    ch = values_str[i]
                    if ch == "\\" and i + 1 < n:
                        chars.append(values_str[i + 1])
                        i += 2
                    elif ch == "'" and i + 1 < n and values_str[i + 1] == "'":
                        chars.append("'")
                        i += 2
                    elif ch == "'":
                        i += 1
                        break
                    else:
                        chars.append(ch)
                        i += 1
                row.append("".join(chars))
            else:
                # Unquoted literal (number or NULL)
                start = i
                while i < n and values_str[i] not in ",)":
                    i += 1
                token = values_str[start:i].strip()
                if token.upper() == "NULL" or token == "":
                    row.append(None)
                else:
                    try:
                        row.append(int(token))
                    except ValueError:
                        try:
                            row.append(float(token))
                        except ValueError:
                            row.append(token)
            while i < n and values_str[i] in " \t\r\n":
                i += 1
            if i < n and values_str[i] == ",":
                i += 1
                continue
            if i < n and values_str[i] == ")":
                i += 1
                break
        rows.append(row)
    return rows


def parse_mysql_dump(sql_text: str) -> Dict[str, pd.DataFrame]:
    """Parse standard mysqldump CREATE TABLE + INSERT INTO statements into pandas DataFrames."""
    table_cols: Dict[str, List[str]] = {}
    table_rows: Dict[str, List[List[object]]] = {}

    # 1. Extract column names from CREATE TABLE blocks
    create_pattern = re.compile(
        r"CREATE\s+TABLE\s+`?([A-Za-z0-9_]+)`?\s*\((.*?)\)\s*(?:ENGINE|;)",
        re.IGNORECASE | re.DOTALL,
    )
    for match in create_pattern.finditer(sql_text):
        tname = match.group(1)
        body = match.group(2)
        cols: List[str] = []
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            upper = line.upper()
            if upper.startswith(("PRIMARY KEY", "KEY ", "UNIQUE ", "CONSTRAINT ", "INDEX ", "FOREIGN KEY")):
                continue
            col_match = re.match(r"`?([A-Za-z0-9_]+)`?\s+", line)
            if col_match:
                cols.append(col_match.group(1))
        table_cols[tname] = cols
        table_rows.setdefault(tname, [])

    # 2. Extract rows from INSERT INTO `table` VALUES (...);
    insert_pattern = re.compile(
        r"INSERT\s+INTO\s+`?([A-Za-z0-9_]+)`?(?:\s*\([^)]*\))?\s*VALUES\s*(.*?);",
        re.IGNORECASE | re.DOTALL,
    )
    for match in insert_pattern.finditer(sql_text):
        tname = match.group(1)
        vals_str = match.group(2)
        parsed = _split_sql_tuples(vals_str)
        table_rows.setdefault(tname, []).extend(parsed)

    dfs: Dict[str, pd.DataFrame] = {}
    for tname, cols in table_cols.items():
        rows = table_rows.get(tname, [])
        dfs[tname] = pd.DataFrame(rows, columns=cols)
    return dfs


def discretize_numeric_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    n_bins: int = 4,
    suffix: str = "_bin",
) -> Tuple[pd.DataFrame, List[str], Dict[str, List[float]]]:
    """Discretize continuous numeric columns into quantile bins (`q0..q{k-1}`) for atomic witems.

    Handles ties/duplicate quantiles gracefully and returns:
      - copy of DataFrame with new categorical `<col>_bin` columns
      - list of created bin column names
      - dict mapping original column name -> bin edges (for reproducibility / auditability)
    """
    out = df.copy()
    bin_cols: List[str] = []
    bin_edges: Dict[str, List[float]] = {}

    for col in columns:
        series = pd.to_numeric(out[col], errors="coerce")
        valid = series.dropna().to_numpy(dtype=np.float64)
        new_col = f"{col}{suffix}"
        if len(valid) == 0:
            out[new_col] = "missing"
            bin_cols.append(new_col)
            bin_edges[col] = []
            continue

        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(valid, quantiles))
        if len(edges) <= 2:
            # Near-constant column: split at median/mean or single bin
            out[new_col] = np.where(series.isna(), "missing", "q0")
            bin_edges[col] = [float(e) for e in edges]
        else:
            # Use interior cut points with searchsorted for deterministic binning
            interior = edges[1:-1]
            idx = np.searchsorted(interior, series.to_numpy(dtype=np.float64), side="right")
            labels = [f"q{int(k)}" if not np.isnan(v) else "missing" for k, v in zip(idx, series)]
            out[new_col] = labels
            bin_edges[col] = [float(e) for e in edges]
        bin_cols.append(new_col)

    return out, bin_cols, bin_edges
