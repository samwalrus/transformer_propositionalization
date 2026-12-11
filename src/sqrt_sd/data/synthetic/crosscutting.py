"""Simulation 1: Cross-Cutting Zoo (Nuisance-Orthogonal Characterization).

Directly formalizes the African vs. Indian elephant characterization problem when
high-variance known demographic/batch nuisances Z (sex, age_group, enclosure_batch)
dominate the marginal target shift, while the pertinent target subgroup S* is an
independent, cross-cutting relational structure.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec
from sqrt_sd.data.witemizer import format_atomic_witem

_BODY_PARTS_BG = ["trunk", "foot", "tail", "skin", "tusk"]
_TRAITS_BG = ["smooth", "ridged", "short", "broad", "curved", "pale"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_crosscutting_zoo(
    n_entities: int = 2500,
    prevalence: float = 0.25,
    nuisance_effect: float = 3.8,
    subgroup_effect: float = 1.6,
    n_obs_per_entity: int = 4,
    seed: int = 42,
) -> RelationalDataset:
    """Generate the Cross-Cutting Zoo multi-table relational benchmark.

    Tables:
      - `elephants`: target entities with known nuisances Z = (sex, age_group, enclosure_batch)
        plus nuisance-driven demographic markers (`size_band`, `hormone_band`, `feeding_group`).
      - `observations`: child morphological trait rows `(body_part, trait_value)` linked to
        `elephants`.
      - `measurements`: 2-hop child table `(metric_type, level)` linked to `observations`.

    True cross-cutting subgroup S* (strictly independent of Z):
      exists o, m: observations.body_part(o)=ears AND measurements.metric_type(m)=fan_ratio
                   AND measurements.level(m)=high
      with hard-negative non-S* entities having the same unigram witems on unlinked rows.

    Target y:
      P(y=1 | Z, S*) = sigmoid(nuisance_effect * (0.6*sex + 0.5*age_group + 0.35*batch - 0.7)
                               + subgroup_effect * I[S*] - 0.5)
      So Z drives the dominant marginal shift in y (hijacking naive WRAcc), while conditioning
      on M_0(y | Z) exposes S* cleanly across all strata of Z.
    """
    rng = np.random.default_rng(seed)

    # Known nuisance factors Z (balanced, independent)
    sex = rng.integers(0, 2, size=n_entities)            # 0=female, 1=male
    age_group = rng.integers(0, 2, size=n_entities)      # 0=juvenile, 1=adult
    enclosure_batch = rng.integers(0, 2, size=n_entities)  # 0=west, 1=east

    # Generate S* strictly stratified/independent across the 8 nuisance strata
    is_subgroup = np.zeros(n_entities, dtype=bool)
    strata = sex * 4 + age_group * 2 + enclosure_batch
    for s_val in range(8):
        idx = np.where(strata == s_val)[0]
        k_pos = int(round(len(idx) * prevalence))
        chosen = rng.choice(idx, size=k_pos, replace=False)
        is_subgroup[chosen] = True

    # Target y strongly driven by Z, with cross-cutting residual shift from S*
    z_score = 0.65 * (sex - 0.5) + 0.55 * (age_group - 0.5) + 0.35 * (enclosure_batch - 0.5)
    logits = nuisance_effect * z_score + subgroup_effect * (is_subgroup.astype(np.float64) - prevalence) - 0.1
    probs = _sigmoid(logits)
    y = (rng.random(n_entities) < probs).astype(np.int64)

    # Nuisance-correlated target features (so naive models can easily latch onto Z via features!)
    size_band = np.where(
        (sex + age_group + (rng.random(n_entities) < 0.08).astype(int)) >= 2,
        "large",
        np.where((sex + age_group) == 0, "small", "medium"),
    )
    hormone_band = np.where(
        (sex == 1) ^ (rng.random(n_entities) < 0.06),
        "high_testosterone",
        "baseline",
    )
    feeding_group = np.where(
        (enclosure_batch == 1) ^ (rng.random(n_entities) < 0.06),
        "east_paddock",
        "west_paddock",
    )

    elephants_df = pd.DataFrame(
        {
            "elephant_id": np.arange(n_entities, dtype=np.int64),
            "sex": sex.astype(np.int64),
            "age_group": age_group.astype(np.int64),
            "enclosure_batch": enclosure_batch.astype(np.int64),
            "sex_label": np.where(sex == 1, "male", "female"),
            "age_label": np.where(age_group == 1, "adult", "juvenile"),
            "size_band": size_band,
            "hormone_band": hormone_band,
            "feeding_group": feeding_group,
            "y": y,
            "is_subgroup": is_subgroup.astype(np.int64),
        }
    )

    obs_rows: List[Dict[str, object]] = []
    meas_rows: List[Dict[str, object]] = []
    obs_id = 0
    meas_id = 0

    for eid in range(n_entities):
        pos = bool(is_subgroup[eid])
        perm = rng.permutation(n_obs_per_entity)
        slot_a, slot_b = int(perm[0]), int(perm[1])
        bg_parts = rng.choice(_BODY_PARTS_BG, size=n_obs_per_entity).tolist()
        bg_traits = rng.choice(_TRAITS_BG, size=n_obs_per_entity).tolist()

        for c_idx in range(n_obs_per_entity):
            bpart = bg_parts[c_idx]
            trait = bg_traits[c_idx]
            m_level = "normal" if rng.random() < 0.7 else "low"
            m_type = "thickness" if rng.random() < 0.5 else "length"

            if pos:
                if c_idx == slot_a:
                    bpart = "ears"
                    m_type = "fan_ratio"
                    m_level = "high"
            else:
                # Hard negative: both `ears` and `fan_ratio/high` appear, on DIFFERENT observations
                if c_idx == slot_a:
                    bpart = "ears"
                elif c_idx == slot_b:
                    m_type = "fan_ratio"
                    m_level = "high"

            obs_rows.append(
                {
                    "obs_id": obs_id,
                    "elephant_id": eid,
                    "body_part": bpart,
                    "surface_trait": trait,
                }
            )
            meas_rows.append(
                {
                    "meas_id": meas_id,
                    "obs_id": obs_id,
                    "metric_type": m_type,
                    "level": m_level,
                }
            )
            obs_id += 1
            meas_id += 1

    schema = DatasetSchema(
        name="crosscutting_zoo",
        task_type="classification",
        target_table="elephants",
        target_column="y",
        subgroup_column="is_subgroup",
        nuisance_columns=["sex", "age_group", "enclosure_batch"],
        tables={
            "elephants": TableSpec(
                name="elephants",
                primary_key="elephant_id",
                feature_columns=[
                    "sex_label",
                    "age_label",
                    "size_band",
                    "hormone_band",
                    "feeding_group",
                ],
            ),
            "observations": TableSpec(
                name="observations",
                primary_key="obs_id",
                feature_columns=["body_part", "surface_trait"],
            ),
            "measurements": TableSpec(
                name="measurements",
                primary_key="meas_id",
                feature_columns=["metric_type", "level"],
            ),
        },
        foreign_keys=[
            ForeignKey(
                child_table="observations",
                child_col="elephant_id",
                parent_table="elephants",
                parent_col="elephant_id",
                relation_name="has_observation",
            ),
            ForeignKey(
                child_table="measurements",
                child_col="obs_id",
                parent_table="observations",
                parent_col="obs_id",
                relation_name="has_measurement",
            ),
        ],
        ground_truth={
            "benchmark": "crosscutting_zoo",
            "prevalence": prevalence,
            "nuisance_effect": nuisance_effect,
            "subgroup_effect": subgroup_effect,
            "seed": seed,
            "rule": (
                "exists o, m: observations.body_part(o)=ears AND has_measurement(o, m) "
                "AND measurements.metric_type(m)=fan_ratio AND measurements.level(m)=high"
            ),
            "true_witems": [
                format_atomic_witem("observations", "body_part", "ears"),
                format_atomic_witem("measurements", "metric_type", "fan_ratio"),
                format_atomic_witem("measurements", "level", "high"),
            ],
        },
    )

    dataset = RelationalDataset(
        schema=schema,
        tables={
            "elephants": elephants_df,
            "observations": pd.DataFrame(obs_rows),
            "measurements": pd.DataFrame(meas_rows),
        },
    )
    dataset.validate()
    return dataset
