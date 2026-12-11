"""Synthetic Relational Correlation-EMM Benchmark (Duivesteijn et al., 2016 model class).

Tests Exceptional Model Mining under the canonical Correlation model class:
  - Target concept is a pair of continuous attributes (y1, y2) stored as `y` and `treatment`.
  - Globally and outside S*, (y1, y2) have mean 0, variance 1, and near-zero correlation (rho ~ 0.0).
  - Inside the relational subgroup S*:
        subgroup_1(X) :- has_biomarkers(X, B1), assay(B1, lipid), status(B1, elevated).
    the correlation jumps sharply to rho = +0.88 (while marginal means of y1 and y2 stay 0!).
  - Hard negatives contain both `assay=lipid` and `status=elevated` on DIFFERENT biomarker rows.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec
from sqrt_sd.data.witemizer import format_atomic_witem

_ASSAYS_BG = ["glucose", "cytokine", "protein", "hormone", "enzyme"]
_STATUS_BG = ["normal", "low", "borderline"]


def generate_correlation_emm_benchmark(
    n_entities: int = 2500,
    prevalence: float = 0.25,
    rho_in: float = 0.88,
    rho_out: float = 0.0,
    n_biomarkers: int = 4,
    seed: int = 42,
) -> RelationalDataset:
    """2-table relational Correlation-EMM benchmark (`patients` -> `biomarkers`)."""
    rng = np.random.default_rng(seed)
    n_pos = int(round(n_entities * prevalence))
    is_sub = np.zeros(n_entities, dtype=bool)
    is_sub[rng.choice(n_entities, size=n_pos, replace=False)] = True

    z1 = rng.normal(0.0, 1.0, size=n_entities)
    z2 = rng.normal(0.0, 1.0, size=n_entities)
    rho = np.where(is_sub, rho_in, rho_out)
    y1 = z1
    y2 = rho * z1 + np.sqrt(1.0 - rho * rho) * z2

    patients_df = pd.DataFrame(
        {
            "patient_id": np.arange(n_entities, dtype=np.int64),
            "site": rng.choice(["clinic_a", "clinic_b", "clinic_c"], size=n_entities),
            "y": y1.astype(np.float64),
            "y2": y2.astype(np.float64),
            "is_subgroup": is_sub.astype(np.int64),
        }
    )

    bio_rows: List[Dict[str, object]] = []
    bid = 0
    for pid in range(n_entities):
        pos = bool(is_sub[pid])
        perm = rng.permutation(n_biomarkers)
        s0, s1 = int(perm[0]), int(perm[1])
        for j in range(n_biomarkers):
            assay = str(rng.choice(_ASSAYS_BG))
            status = str(rng.choice(_STATUS_BG))
            if pos:
                if j == s0:
                    assay, status = "lipid", "elevated"
            else:
                if j == s0:
                    assay = "lipid"
                elif j == s1:
                    status = "elevated"
            bio_rows.append(
                {
                    "bio_id": bid,
                    "patient_id": pid,
                    "assay": assay,
                    "status": status,
                    "panel": str(rng.choice(["p1", "p2", "p3"])),
                }
            )
            bid += 1

    schema = DatasetSchema(
        name="correlation_emm",
        task_type="emm",
        target_table="patients",
        target_column="y",
        treatment_column="y2",  # Second continuous target variable Y2 for correlation EMM
        subgroup_column="is_subgroup",
        tables={
            "patients": TableSpec(name="patients", primary_key="patient_id", feature_columns=["site"]),
            "biomarkers": TableSpec(
                name="biomarkers",
                primary_key="bio_id",
                feature_columns=["assay", "status", "panel"],
            ),
        },
        foreign_keys=[
            ForeignKey(
                child_table="biomarkers",
                child_col="patient_id",
                parent_table="patients",
                parent_col="patient_id",
                relation_name="has_biomarker",
            )
        ],
        ground_truth={
            "benchmark": "correlation_emm",
            "rho_in": rho_in,
            "rho_out": rho_out,
            "rule": "subgroup_1(X) :- has_biomarkers(X, B1), biomarkers_assay(B1, lipid), biomarkers_status(B1, elevated).",
            "true_witems": [
                format_atomic_witem("biomarkers", "assay", "lipid"),
                format_atomic_witem("biomarkers", "status", "elevated"),
            ],
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={"patients": patients_df, "biomarkers": pd.DataFrame(bio_rows)},
    )
    ds.validate()
    return ds
