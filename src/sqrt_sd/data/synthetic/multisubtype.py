"""Multi-Subtype Relational Benchmark for testing Diverse Subgroup Set Discovery (DSSD).

Positive entities (y=1) arise from TWO distinct co-referenced relational subtypes with
controlled natural overlap:
  - Subtype A: exists r: relatives.role(r)=mother AND relatives.occupation(r)=doctor
  - Subtype B: exists r: relatives.role(r)=uncle  AND relatives.occupation(r)=pilot
  - Overlap:   entities satisfying BOTH Subtype A and Subtype B

Hard negatives contain the exact same unigram tokens on unlinked rows (zero marginal leakage).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec
from sqrt_sd.data.witemizer import format_atomic_witem

_ROLES_BG = ["brother", "sister", "aunt", "cousin", "father", "niece"]
_OCCS_BG = ["teacher", "engineer", "chef", "artist", "clerk", "driver"]
_DISTRACTORS = ["v0", "v1", "v2", "v3"]


def generate_multisubtype_benchmark(
    n_entities: int = 2000,
    frac_a_only: float = 0.18,
    frac_b_only: float = 0.14,
    frac_both: float = 0.08,
    n_children: int = 5,
    n_distractor_attrs: int = 3,
    seed: int = 42,
) -> RelationalDataset:
    """Generate a 2-subtype relational database with controlled subtype overlap."""
    if n_children < 4:
        raise ValueError("n_children must be >= 4 so unlinked hard negatives fit cleanly")
    if frac_a_only + frac_b_only + frac_both >= 0.95:
        raise ValueError("Positive subtype fractions must sum to < 0.95")

    rng = np.random.default_rng(seed)

    # Assign exact group membership: 0=neg, 1=A_only, 2=B_only, 3=both
    n_a = int(round(n_entities * frac_a_only))
    n_b = int(round(n_entities * frac_b_only))
    n_ab = int(round(n_entities * frac_both))
    n_neg = n_entities - (n_a + n_b + n_ab)

    groups = np.array([1] * n_a + [2] * n_b + [3] * n_ab + [0] * n_neg, dtype=np.int64)
    rng.shuffle(groups)

    in_a = (groups == 1) | (groups == 3)
    in_b = (groups == 2) | (groups == 3)
    y = (in_a | in_b).astype(np.int64)

    target_df = pd.DataFrame(
        {
            "target_id": np.arange(n_entities, dtype=np.int64),
            "y": y,
            "is_subgroup": y,
            "in_subtype_a": in_a.astype(np.int64),
            "in_subtype_b": in_b.astype(np.int64),
        }
    )

    rel_rows: List[Dict[str, object]] = []
    rel_id = 0

    for tid in range(n_entities):
        g = int(groups[tid])
        perm = rng.permutation(n_children)
        s0, s1, s2, s3 = int(perm[0]), int(perm[1]), int(perm[2]), int(perm[3])

        roles = rng.choice(_ROLES_BG, size=n_children).tolist()
        occs = rng.choice(_OCCS_BG, size=n_children).tolist()

        # Every entity receives exactly ONE mother, ONE doctor, ONE uncle, ONE pilot
        # so unigram counts are 100% identical across all four groups!
        if g == 1:  # A only: (mother, doctor) linked; uncle & pilot separated
            roles[s0], occs[s0] = "mother", "doctor"
            roles[s1] = "uncle"
            occs[s2] = "pilot"
        elif g == 2:  # B only: (uncle, pilot) linked; mother & doctor separated
            roles[s0], occs[s0] = "uncle", "pilot"
            roles[s1] = "mother"
            occs[s2] = "doctor"
        elif g == 3:  # Both A and B linked on two distinct relative rows
            roles[s0], occs[s0] = "mother", "doctor"
            roles[s1], occs[s1] = "uncle", "pilot"
        else:  # Hard negative: all four tokens placed on unlinked rows
            roles[s0] = "mother"
            occs[s1] = "doctor"
            roles[s2] = "uncle"
            occs[s3] = "pilot"

        for c_idx in range(n_children):
            row: Dict[str, object] = {
                "rel_id": rel_id,
                "target_id": tid,
                "role": roles[c_idx],
                "occupation": occs[c_idx],
            }
            for j in range(n_distractor_attrs):
                row[f"rel_d{j}"] = str(rng.choice(_DISTRACTORS))
            rel_rows.append(row)
            rel_id += 1

    dcols = [f"rel_d{j}" for j in range(n_distractor_attrs)]
    schema = DatasetSchema(
        name="multisubtype_d1",
        task_type="classification",
        target_table="target",
        target_column="y",
        subgroup_column="is_subgroup",
        tables={
            "target": TableSpec(name="target", primary_key="target_id", feature_columns=[]),
            "relatives": TableSpec(
                name="relatives",
                primary_key="rel_id",
                feature_columns=["role", "occupation"] + dcols,
            ),
        },
        foreign_keys=[
            ForeignKey("relatives", "target_id", "target", "target_id", "has_relative")
        ],
        ground_truth={
            "benchmark": "multisubtype",
            "frac_a_only": frac_a_only,
            "frac_b_only": frac_b_only,
            "frac_both": frac_both,
            "seed": seed,
            "subtype_a_witems": [
                format_atomic_witem("relatives", "role", "mother"),
                format_atomic_witem("relatives", "occupation", "doctor"),
            ],
            "subtype_b_witems": [
                format_atomic_witem("relatives", "role", "uncle"),
                format_atomic_witem("relatives", "occupation", "pilot"),
            ],
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={"target": target_df, "relatives": pd.DataFrame(rel_rows)},
    )
    ds.validate()
    return ds
