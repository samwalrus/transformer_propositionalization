"""Planted-K* Robustness Benchmark for testing pattern-explosion control and MDL stopping.

Generates a larger noisy relational database with K* in {0, 1, 2, 3, 4} planted co-referenced
relational rules (including K* = 0 pure-noise null control):
  - Rule 1: exists r: relatives.role(r)=mother AND relatives.occupation(r)=doctor
  - Rule 2: exists r: relatives.role(r)=uncle  AND relatives.occupation(r)=pilot
  - Rule 3: exists r: relatives.role(r)=aunt   AND relatives.occupation(r)=surgeon
  - Rule 4: exists r: relatives.role(r)=cousin AND relatives.occupation(r)=lawyer

Tests whether SQRT + MDL stopping recovers the EXACT number of planted rules K_hat == K*
(returning 0 rules on K*=0 pure noise and stopping right after K* on planted regimes)
when given a larger search budget K_max (e.g., K_max = 6).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec
from sqrt_sd.data.witemizer import format_atomic_witem

PLANTED_RULE_POOL: List[Tuple[str, str]] = [
    ("mother", "doctor"),
    ("uncle", "pilot"),
    ("aunt", "surgeon"),
    ("cousin", "lawyer"),
]

_ROLES_BG = ["brother", "sister", "father", "niece", "nephew", "grandpa"]
_OCCS_BG = ["teacher", "engineer", "chef", "artist", "clerk", "driver"]
_DISTRACTORS = ["v0", "v1", "v2", "v3"]


def generate_planted_k_benchmark(
    k_true: int = 2,
    n_entities: int = 2500,
    per_rule_prevalence: float = 0.14,
    n_children: int = 8,
    n_distractor_attrs: int = 4,
    label_noise: float = 0.02,
    seed: int = 42,
) -> RelationalDataset:
    """Generate a noisy relational database with `k_true` in {0, 1, 2, 3, 4} planted rules."""
    if not (0 <= k_true <= len(PLANTED_RULE_POOL)):
        raise ValueError(f"k_true must be in 0..{len(PLANTED_RULE_POOL)}, got {k_true}")
    min_children = 2 * max(k_true, 2)
    if n_children < min_children:
        raise ValueError(f"n_children must be >= {min_children} for k_true={k_true} (zero token collisions)")

    rng = np.random.default_rng(seed)
    active_rules = PLANTED_RULE_POOL[:k_true]

    # For k_true == 0 (pure noise null control), y is pure random Bernoulli(0.25)
    # independent of all relational attributes.
    if k_true == 0:
        in_rules = np.zeros((n_entities, 0), dtype=bool)
        y = (rng.random(n_entities) < 0.25).astype(np.int64)
        is_subgroup = np.zeros(n_entities, dtype=bool)
    else:
        # Each planted rule activates independently with probability `per_rule_prevalence`
        # (creating realistic small natural overlap between subtypes!)
        in_rules = rng.random((n_entities, k_true)) < per_rule_prevalence
        is_subgroup = np.any(in_rules, axis=1)
        y = is_subgroup.astype(np.int64).copy()
        if label_noise > 0.0:
            flip = rng.random(n_entities) < label_noise
            y[flip] = 1 - y[flip]

    target_data: Dict[str, object] = {
        "target_id": np.arange(n_entities, dtype=np.int64),
        "y": y,
        "is_subgroup": is_subgroup.astype(np.int64),
    }
    for r_idx in range(k_true):
        target_data[f"in_rule_{r_idx}"] = in_rules[:, r_idx].astype(np.int64)
    target_df = pd.DataFrame(target_data)

    rel_rows: List[Dict[str, object]] = []
    rel_id = 0

    rules_for_tokens = active_rules if k_true > 0 else PLANTED_RULE_POOL[:2]

    for tid in range(n_entities):
        roles = rng.choice(_ROLES_BG, size=n_children).tolist()
        occs = rng.choice(_OCCS_BG, size=n_children).tolist()

        # Place active rules on linked rows, and cyclically derange inactive rules so
        # positives and negatives have matching counts of pure-background rows (zero leakage!).
        free_slots = rng.permutation(n_children).tolist()
        inactive_pairs: List[Tuple[str, str]] = []

        for r_idx, (r_val, o_val) in enumerate(rules_for_tokens):
            active = bool(in_rules[tid, r_idx]) if k_true > 0 else (rng.random() < 0.14)
            if active:
                s = free_slots.pop()
                roles[s] = r_val
                occs[s] = o_val
            else:
                inactive_pairs.append((r_val, o_val))

        if len(inactive_pairs) == 1:
            r_val, o_val = inactive_pairs[0]
            sr = free_slots.pop()
            so = free_slots.pop()
            roles[sr] = r_val
            occs[so] = o_val
        elif len(inactive_pairs) >= 2:
            # Random cyclic shift (guaranteed derangement: no r_val lands with its own o_val)
            m_in = len(inactive_pairs)
            shift = int(rng.integers(1, m_in))
            for j in range(m_in):
                s = free_slots.pop()
                roles[s] = inactive_pairs[j][0]
                occs[s] = inactive_pairs[(j + shift) % m_in][1]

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
    planted_witem_sets = [
        [
            format_atomic_witem("relatives", "role", rv),
            format_atomic_witem("relatives", "occupation", ov),
        ]
        for rv, ov in active_rules
    ]

    schema = DatasetSchema(
        name=f"robustness_k{k_true}",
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
            "benchmark": "planted_k_robustness",
            "k_true": k_true,
            "per_rule_prevalence": per_rule_prevalence,
            "label_noise": label_noise,
            "seed": seed,
            "planted_rules": planted_witem_sets,
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={"target": target_df, "relatives": pd.DataFrame(rel_rows)},
    )
    ds.validate()
    return ds
