"""Simulation 2: Actionable vs. Passenger (Testing Soft Scientific Language Bias).

Two regimes test whether soft cost-weighted sparsity beats both unbiased models and hard
ILP vocabulary filtering:
  - Regime A ("aligned"): True upstream driver A is in the low-cost actionable set
    (c_i = 0.2), while correlated downstream passengers P_1..P_m (c_i = 2.0) have slightly
    higher raw technical SNR/WRAcc. Unbiased models pick passengers; soft language bias
    recovers A.
  - Regime B ("surprise"): Prior is misspecified! The true driver U is an uncharacterized
    high-cost locus (c_i = 2.0), while low-cost actionable markers are only weak proxies.
    Hard ILP filtering fails; soft language bias overrides the prior and recovers U.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec
from sqrt_sd.data.witemizer import format_atomic_witem


def _noisy_indicator(
    truth: np.ndarray,
    sensitivity: float,
    specificity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    u = rng.random(len(truth))
    return np.where(truth, u < sensitivity, u >= specificity)


def generate_actionable_vs_passenger(
    regime: str = "aligned",
    n_entities: int = 2000,
    prevalence: float = 0.25,
    n_passengers: int = 3,
    n_noise_markers: int = 8,
    actionable_cost: float = 0.2,
    passenger_cost: float = 2.0,
    seed: int = 42,
) -> RelationalDataset:
    """Generate the Actionable vs. Passenger relational benchmark for Regime A or B."""
    if regime not in ("aligned", "surprise"):
        raise ValueError(f"regime must be 'aligned' or 'surprise'; got '{regime}'")

    rng = np.random.default_rng(seed)

    # Latent true subgroup S*
    n_pos = int(round(n_entities * prevalence))
    is_subgroup = np.zeros(n_entities, dtype=bool)
    is_subgroup[:n_pos] = True
    rng.shuffle(is_subgroup)

    # Binary disease/phenotype outcome strongly enriched inside S*
    p_y = np.where(is_subgroup, 0.88, 0.12)
    y = (rng.random(n_entities) < p_y).astype(np.int64)

    patients_df = pd.DataFrame(
        {
            "patient_id": np.arange(n_entities, dtype=np.int64),
            "y": y,
            "is_subgroup": is_subgroup.astype(np.int64),
        }
    )

    event_rows: List[Dict[str, object]] = []
    event_id = 0
    feature_costs: Dict[str, float] = {}

    if regime == "aligned":
        # Upstream actionable regulator A has strong (slightly noisier) signal
        a_active = _noisy_indicator(is_subgroup, sensitivity=0.90, specificity=0.94, rng=rng)
        # Correlated downstream passengers have slightly HIGHER raw SNR
        p_actives = [
            _noisy_indicator(is_subgroup, sensitivity=0.96, specificity=0.97, rng=rng)
            for _ in range(n_passengers)
        ]
        u_active = _noisy_indicator(is_subgroup, sensitivity=0.25, specificity=0.75, rng=rng)
        true_witems = [
            format_atomic_witem("molecular_events", "marker", "TF_driver_A"),
            format_atomic_witem("molecular_events", "state", "active"),
        ]
        rule_str = (
            "exists e: molecular_events.marker(e)=TF_driver_A "
            "AND molecular_events.state(e)=active"
        )
    else:  # regime == "surprise"
        # Actionable regulator A is only a WEAK proxy
        a_active = _noisy_indicator(is_subgroup, sensitivity=0.52, specificity=0.62, rng=rng)
        # Passengers are unrelated noise
        p_actives = [
            rng.random(n_entities) < 0.25 for _ in range(n_passengers)
        ]
        # True driver U is an uncharacterized high-cost locus with very strong SNR
        u_active = _noisy_indicator(is_subgroup, sensitivity=0.96, specificity=0.97, rng=rng)
        true_witems = [
            format_atomic_witem("molecular_events", "marker", "LOC_unchar_U"),
            format_atomic_witem("molecular_events", "state", "active"),
        ]
        rule_str = (
            "exists e: molecular_events.marker(e)=LOC_unchar_U "
            "AND molecular_events.state(e)=active"
        )

    # Register per-witem costs: low cost for actionable markers, high cost for passengers/unchar,
    # and neutral low cost for shared state tokens so the cost prior strictly scores marker choice.
    feature_costs[format_atomic_witem("molecular_events", "marker", "TF_driver_A")] = actionable_cost
    feature_costs[format_atomic_witem("molecular_events", "state", "active")] = actionable_cost
    feature_costs[format_atomic_witem("molecular_events", "state", "inactive")] = actionable_cost
    for j in range(n_passengers):
        feature_costs[format_atomic_witem("molecular_events", "marker", f"PASSENGER_{j}")] = passenger_cost
    feature_costs[format_atomic_witem("molecular_events", "marker", "LOC_unchar_U")] = passenger_cost

    # Background noise markers (half actionable low-cost, half passenger high-cost)
    noise_names = [f"BG_ACT_{j}" if j % 2 == 0 else f"BG_PASS_{j}" for j in range(n_noise_markers)]
    for j, name in enumerate(noise_names):
        feature_costs[format_atomic_witem("molecular_events", "marker", name)] = (
            actionable_cost if j % 2 == 0 else passenger_cost
        )

    noise_actives = [rng.random(n_entities) < 0.25 for _ in range(n_noise_markers)]

    for pid in range(n_entities):
        # Emit one row per marker per patient (with same_entity co-reference between marker & state)
        records = [
            ("actionable", "TF_driver_A", "active" if a_active[pid] else "inactive"),
            ("uncharacterized", "LOC_unchar_U", "active" if u_active[pid] else "inactive"),
        ]
        for j in range(n_passengers):
            records.append(
                ("passenger", f"PASSENGER_{j}", "active" if p_actives[j][pid] else "inactive")
            )
        for j, name in enumerate(noise_names):
            cat = "actionable" if j % 2 == 0 else "passenger"
            records.append((cat, name, "active" if noise_actives[j][pid] else "inactive"))

        # Shuffle order per patient so position carries zero signal
        order = rng.permutation(len(records))
        for idx in order:
            cat, mname, st = records[int(idx)]
            ent_cost = actionable_cost if cat == "actionable" else passenger_cost
            event_rows.append(
                {
                    "event_id": event_id,
                    "patient_id": pid,
                    "category": cat,
                    "marker": mname,
                    "state": st,
                    "entity_cost": ent_cost,
                }
            )
            event_id += 1

    schema = DatasetSchema(
        name=f"actionable_{regime}",
        task_type="classification",
        target_table="patients",
        target_column="y",
        subgroup_column="is_subgroup",
        tables={
            "patients": TableSpec(name="patients", primary_key="patient_id", feature_columns=[]),
            "molecular_events": TableSpec(
                name="molecular_events",
                primary_key="event_id",
                feature_columns=["marker", "state"],
                cost_column="entity_cost",
            ),
        },
        foreign_keys=[
            ForeignKey(
                child_table="molecular_events",
                child_col="patient_id",
                parent_table="patients",
                parent_col="patient_id",
                relation_name="has_event",
            )
        ],
        feature_costs=feature_costs,
        ground_truth={
            "benchmark": "actionable_vs_passenger",
            "regime": regime,
            "prevalence": prevalence,
            "n_passengers": n_passengers,
            "actionable_cost": actionable_cost,
            "passenger_cost": passenger_cost,
            "seed": seed,
            "rule": rule_str,
            "true_witems": true_witems,
            "actionable_marker": "TF_driver_A",
            "passenger_markers": [f"PASSENGER_{j}" for j in range(n_passengers)],
            "surprise_marker": "LOC_unchar_U",
        },
    )

    dataset = RelationalDataset(
        schema=schema,
        tables={
            "patients": patients_df,
            "molecular_events": pd.DataFrame(event_rows),
        },
    )
    dataset.validate()
    return dataset
