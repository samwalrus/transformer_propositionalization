"""Simulation 4: Perturbation EMM (Heterogeneous Causal Response Characterization).

Entities have a centered perturbation/treatment T in {-1, +1} and continuous outcome:
    Y_i = beta_0 * T_i + delta_beta * I[x_i in S*] * T_i + gamma * Z_i + eps_i

Because T is centered and balanced within both S* and ~S*, and nuisance Z is independent
of S*, the marginal mean outcome E[Y | S*] == E[Y | ~S*] == 0 (standard WRAcc ~ 0).
Only the causal response slope T -> Y changes inside the relational subgroup S*.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec
from sqrt_sd.data.witemizer import format_atomic_witem

_PATHWAYS_BG = ["MAPK", "WNT", "JAK_STAT", "NOTCH", "MTOR", "HEDGEHOG"]
_STATES_BG = ["quiescent", "repressed", "basal", "transient"]
_REGULATORS_BG = ["kinase", "tf", "receptor", "chromatin"]


def generate_perturbation_emm(
    n_entities: int = 2500,
    prevalence: float = 0.25,
    beta_0: float = 0.2,
    delta_beta: float = 2.0,
    gamma_nuisance: float = 0.8,
    noise_std: float = 0.5,
    n_pathways_per_cell: int = 4,
    seed: int = 42,
) -> RelationalDataset:
    """Generate the Perturbation EMM relational benchmark.

    Relational subgroup S*:
      exists p: pathways.pathway_name(p)=NFkB AND pathways.activity_state(p)=primed
      Hard negatives contain both `NFkB` and `primed` on DIFFERENT pathway rows (zero
      unigram marginal leakage).
    """
    rng = np.random.default_rng(seed)

    # Balanced subgroup membership S*
    n_pos = int(round(n_entities * prevalence))
    is_subgroup = np.zeros(n_entities, dtype=bool)
    is_subgroup[:n_pos] = True
    rng.shuffle(is_subgroup)

    # Balanced centered treatment T in {-1.0, +1.0} within both S* and ~S*
    treatment = np.ones(n_entities, dtype=np.float64)
    for group_val in (True, False):
        idx = np.where(is_subgroup == group_val)[0]
        half = len(idx) // 2
        t_vals = np.array([-1.0] * half + [1.0] * (len(idx) - half), dtype=np.float64)
        rng.shuffle(t_vals)
        treatment[idx] = t_vals

    # Centered nuisance batch Z independent of S*
    donor_batch = np.zeros(n_entities, dtype=np.float64)
    for group_val in (True, False):
        idx = np.where(is_subgroup == group_val)[0]
        half = len(idx) // 2
        z_vals = np.array([-1.0] * half + [1.0] * (len(idx) - half), dtype=np.float64)
        rng.shuffle(z_vals)
        donor_batch[idx] = z_vals

    eps = rng.normal(0.0, noise_std, size=n_entities)
    y = (
        beta_0 * treatment
        + delta_beta * is_subgroup.astype(np.float64) * treatment
        + gamma_nuisance * donor_batch
        + eps
    )

    cells_df = pd.DataFrame(
        {
            "cell_id": np.arange(n_entities, dtype=np.int64),
            "donor_batch": donor_batch.astype(np.float32),
            "treatment": treatment.astype(np.float32),
            "y": y.astype(np.float32),
            "is_subgroup": is_subgroup.astype(np.int64),
        }
    )

    pathway_rows: List[Dict[str, object]] = []
    pid = 0
    for cid in range(n_entities):
        pos = bool(is_subgroup[cid])
        perm = rng.permutation(n_pathways_per_cell)
        slot_a, slot_b = int(perm[0]), int(perm[1])
        bg_pws = rng.choice(_PATHWAYS_BG, size=n_pathways_per_cell).tolist()
        bg_sts = rng.choice(_STATES_BG, size=n_pathways_per_cell).tolist()
        bg_regs = rng.choice(_REGULATORS_BG, size=n_pathways_per_cell).tolist()

        for c_idx in range(n_pathways_per_cell):
            pname = bg_pws[c_idx]
            pstate = bg_sts[c_idx]
            if pos:
                if c_idx == slot_a:
                    pname, pstate = "NFkB", "primed"
            else:
                if c_idx == slot_a:
                    pname = "NFkB"
                elif c_idx == slot_b:
                    pstate = "primed"

            pathway_rows.append(
                {
                    "pathway_id": pid,
                    "cell_id": cid,
                    "pathway_name": pname,
                    "activity_state": pstate,
                    "regulator_class": bg_regs[c_idx],
                }
            )
            pid += 1

    schema = DatasetSchema(
        name="perturbation_emm",
        task_type="emm_slope",
        target_table="cells",
        target_column="y",
        subgroup_column="is_subgroup",
        nuisance_columns=["donor_batch"],
        treatment_column="treatment",
        tables={
            "cells": TableSpec(name="cells", primary_key="cell_id", feature_columns=[]),
            "pathways": TableSpec(
                name="pathways",
                primary_key="pathway_id",
                feature_columns=["pathway_name", "activity_state", "regulator_class"],
            ),
        },
        foreign_keys=[
            ForeignKey(
                child_table="pathways",
                child_col="cell_id",
                parent_table="cells",
                parent_col="cell_id",
                relation_name="has_pathway",
            )
        ],
        ground_truth={
            "benchmark": "perturbation_emm",
            "prevalence": prevalence,
            "beta_0": beta_0,
            "delta_beta": delta_beta,
            "gamma_nuisance": gamma_nuisance,
            "noise_std": noise_std,
            "seed": seed,
            "rule": (
                "exists p: pathways.pathway_name(p)=NFkB "
                "AND pathways.activity_state(p)=primed"
            ),
            "true_witems": [
                format_atomic_witem("pathways", "pathway_name", "NFkB"),
                format_atomic_witem("pathways", "activity_state", "primed"),
            ],
        },
    )

    dataset = RelationalDataset(
        schema=schema,
        tables={
            "cells": cells_df,
            "pathways": pd.DataFrame(pathway_rows),
        },
    )
    dataset.validate()
    return dataset
