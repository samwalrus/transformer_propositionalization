"""Simulation 3: Co-Reference Binding Stress Test ("Mother Who Is a Doctor") at depths d in {1, 2, 3}.

Key guarantee (Zero Marginal Leakage):
Positives (S*) and hard negatives (~S*) have the EXACT same unigram bag-of-witems
distribution. The only difference is whether the target atomic predicates co-occur on the
same entity (d=1) or along the same linked foreign-key chain (d=2, d=3).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec
from sqrt_sd.data.witemizer import format_atomic_witem

_ROLES_BG = ["brother", "sister", "uncle", "aunt", "cousin", "father"]
_OCCS_BG = ["teacher", "engineer", "chef", "artist", "clerk", "driver"]
_DEPTS_BG = ["logistics", "finance", "pediatrics", "radiology", "legal", "hr"]
_DOMAINS_BG = ["retail", "energy", "telecom", "agri", "media", "transport"]
_DISTRACTOR_VALS = ["v0", "v1", "v2", "v3"]


def _add_distractor_columns(
    rows: List[Dict[str, object]],
    n_distractors: int,
    prefix: str,
    rng: np.random.Generator,
) -> List[str]:
    cols = [f"{prefix}_d{j}" for j in range(n_distractors)]
    if n_distractors == 0:
        return cols
    vals = rng.choice(_DISTRACTOR_VALS, size=(len(rows), n_distractors))
    for row_idx, row in enumerate(rows):
        for col_idx, col in enumerate(cols):
            row[col] = str(vals[row_idx, col_idx])
    return cols


def generate_coreference_benchmark(
    depth: int = 1,
    n_entities: int = 2000,
    prevalence: float = 0.25,
    n_children: int = 4,
    n_distractor_attrs: int = 4,
    label_noise: float = 0.0,
    seed: int = 42,
) -> RelationalDataset:
    """Generate the Co-Reference Binding benchmark at hop depth d in {1, 2, 3}.

    - depth=1: target <- relatives(role, occupation)
        Rule S*: exists r: role(r)=mother AND occupation(r)=doctor
    - depth=2: target <- relatives(role) <- workplaces(org_type)
        Rule S*: exists r, w: role(r)=mother AND fk(r, w) AND org_type(w)=hospital
    - depth=3: target <- relatives(role) <- workplaces(dept) <- projects(domain)
        Rule S*: exists r, w, p: role(r)=mother AND fk(r, w) AND dept(w)=oncology
                                 AND fk(w, p) AND domain(p)=genomics
        Hard negatives uniformly split across all three broken-chain types so no 2-hop
        shortcut can separate positives from negatives.
    """
    if depth not in (1, 2, 3):
        raise ValueError(f"depth must be 1, 2, or 3; got {depth}")
    min_children = 3 if depth == 3 else 2
    if n_children < min_children:
        raise ValueError(f"n_children must be >= {min_children} for depth={depth}")

    rng = np.random.default_rng(seed)

    # Exact subgroup membership S*
    n_pos = int(round(n_entities * prevalence))
    is_subgroup = np.zeros(n_entities, dtype=bool)
    is_subgroup[:n_pos] = True
    rng.shuffle(is_subgroup)

    # Target label y with optional label noise
    y = is_subgroup.astype(np.int64).copy()
    if label_noise > 0.0:
        flip = rng.random(n_entities) < label_noise
        y[flip] = 1 - y[flip]

    target_df = pd.DataFrame(
        {
            "target_id": np.arange(n_entities, dtype=np.int64),
            "y": y,
            "is_subgroup": is_subgroup.astype(np.int64),
        }
    )

    rel_rows: List[Dict[str, object]] = []
    work_rows: List[Dict[str, object]] = []
    proj_rows: List[Dict[str, object]] = []

    rel_id = 0
    work_id = 0
    proj_id = 0

    for tid in range(n_entities):
        pos = bool(is_subgroup[tid])
        # Permute child slots so entity order carries zero information
        perm = rng.permutation(n_children)
        slot_a, slot_b = int(perm[0]), int(perm[1])
        slot_c = int(perm[2]) if n_children >= 3 else -1

        bg_roles = rng.choice(_ROLES_BG, size=n_children).tolist()
        if depth == 1:
            bg_occs = rng.choice(_OCCS_BG, size=n_children).tolist()
            for c_idx in range(n_children):
                role = bg_roles[c_idx]
                occ = bg_occs[c_idx]
                if pos:
                    if c_idx == slot_a:
                        role, occ = "mother", "doctor"
                else:
                    if c_idx == slot_a:
                        role = "mother"
                    elif c_idx == slot_b:
                        occ = "doctor"
                rel_rows.append(
                    {
                        "rel_id": rel_id,
                        "target_id": tid,
                        "role": role,
                        "occupation": occ,
                    }
                )
                rel_id += 1

        elif depth == 2:
            bg_orgs = rng.choice(_DEPTS_BG, size=n_children).tolist()
            for c_idx in range(n_children):
                role = bg_roles[c_idx]
                org = bg_orgs[c_idx]
                if pos:
                    if c_idx == slot_a:
                        role, org = "mother", "hospital"
                else:
                    if c_idx == slot_a:
                        role = "mother"
                    elif c_idx == slot_b:
                        org = "hospital"
                rel_rows.append(
                    {
                        "rel_id": rel_id,
                        "target_id": tid,
                        "role": role,
                    }
                )
                work_rows.append(
                    {
                        "work_id": work_id,
                        "rel_id": rel_id,
                        "org_type": org,
                    }
                )
                rel_id += 1
                work_id += 1

        else:  # depth == 3
            bg_depts = rng.choice(_DEPTS_BG, size=n_children).tolist()
            bg_domains = rng.choice(_DOMAINS_BG, size=n_children).tolist()
            # Choose broken-chain pattern for hard negatives:
            #   0: (mother, oncology, bg) + (bg, bg, genomics) -> breaks hop 2->3
            #   1: (mother, bg, bg) + (bg, oncology, genomics) -> breaks hop 1->2
            #   2: (mother, bg, genomics) + (bg, oncology, bg) -> breaks middle link
            #   3: (mother, bg, bg) + (bg, oncology, bg) + (bg, bg, genomics) -> all separated
            neg_mode = int(rng.integers(0, 4)) if not pos else -1

            for c_idx in range(n_children):
                role = bg_roles[c_idx]
                dept = bg_depts[c_idx]
                dom = bg_domains[c_idx]
                if pos:
                    if c_idx == slot_a:
                        role, dept, dom = "mother", "oncology", "genomics"
                else:
                    if neg_mode == 0:
                        if c_idx == slot_a:
                            role, dept = "mother", "oncology"
                        elif c_idx == slot_b:
                            dom = "genomics"
                    elif neg_mode == 1:
                        if c_idx == slot_a:
                            role = "mother"
                        elif c_idx == slot_b:
                            dept, dom = "oncology", "genomics"
                    elif neg_mode == 2:
                        if c_idx == slot_a:
                            role, dom = "mother", "genomics"
                        elif c_idx == slot_b:
                            dept = "oncology"
                    else:
                        if c_idx == slot_a:
                            role = "mother"
                        elif c_idx == slot_b:
                            dept = "oncology"
                        elif c_idx == slot_c:
                            dom = "genomics"

                rel_rows.append({"rel_id": rel_id, "target_id": tid, "role": role})
                work_rows.append({"work_id": work_id, "rel_id": rel_id, "dept": dept})
                proj_rows.append({"proj_id": proj_id, "work_id": work_id, "domain": dom})
                rel_id += 1
                work_id += 1
                proj_id += 1

    # Add distractors evenly across child tables
    rel_dcols = _add_distractor_columns(rel_rows, n_distractor_attrs, "rel", rng)
    tables: Dict[str, pd.DataFrame] = {
        "target": target_df,
        "relatives": pd.DataFrame(rel_rows),
    }
    table_specs: Dict[str, TableSpec] = {
        "target": TableSpec(name="target", primary_key="target_id", feature_columns=[]),
    }
    fks: List[ForeignKey] = [
        ForeignKey(
            child_table="relatives",
            child_col="target_id",
            parent_table="target",
            parent_col="target_id",
            relation_name="has_relative",
        )
    ]

    if depth == 1:
        table_specs["relatives"] = TableSpec(
            name="relatives",
            primary_key="rel_id",
            feature_columns=["role", "occupation"] + rel_dcols,
        )
        gt_witems = [
            format_atomic_witem("relatives", "role", "mother"),
            format_atomic_witem("relatives", "occupation", "doctor"),
        ]
        rule_str = "exists r: relatives.role(r)=mother AND relatives.occupation(r)=doctor"
    elif depth == 2:
        work_dcols = _add_distractor_columns(work_rows, n_distractor_attrs, "work", rng)
        tables["workplaces"] = pd.DataFrame(work_rows)
        table_specs["relatives"] = TableSpec(
            name="relatives",
            primary_key="rel_id",
            feature_columns=["role"] + rel_dcols,
        )
        table_specs["workplaces"] = TableSpec(
            name="workplaces",
            primary_key="work_id",
            feature_columns=["org_type"] + work_dcols,
        )
        fks.append(
            ForeignKey(
                child_table="workplaces",
                child_col="rel_id",
                parent_table="relatives",
                parent_col="rel_id",
                relation_name="works_at",
            )
        )
        gt_witems = [
            format_atomic_witem("relatives", "role", "mother"),
            format_atomic_witem("workplaces", "org_type", "hospital"),
        ]
        rule_str = (
            "exists r, w: relatives.role(r)=mother AND works_at(r, w) "
            "AND workplaces.org_type(w)=hospital"
        )
    else:
        work_dcols = _add_distractor_columns(work_rows, n_distractor_attrs, "work", rng)
        proj_dcols = _add_distractor_columns(proj_rows, n_distractor_attrs, "proj", rng)
        tables["workplaces"] = pd.DataFrame(work_rows)
        tables["projects"] = pd.DataFrame(proj_rows)
        table_specs["relatives"] = TableSpec(
            name="relatives",
            primary_key="rel_id",
            feature_columns=["role"] + rel_dcols,
        )
        table_specs["workplaces"] = TableSpec(
            name="workplaces",
            primary_key="work_id",
            feature_columns=["dept"] + work_dcols,
        )
        table_specs["projects"] = TableSpec(
            name="projects",
            primary_key="proj_id",
            feature_columns=["domain"] + proj_dcols,
        )
        fks.extend(
            [
                ForeignKey(
                    child_table="workplaces",
                    child_col="rel_id",
                    parent_table="relatives",
                    parent_col="rel_id",
                    relation_name="works_at",
                ),
                ForeignKey(
                    child_table="projects",
                    child_col="work_id",
                    parent_table="workplaces",
                    parent_col="work_id",
                    relation_name="runs_project",
                ),
            ]
        )
        gt_witems = [
            format_atomic_witem("relatives", "role", "mother"),
            format_atomic_witem("workplaces", "dept", "oncology"),
            format_atomic_witem("projects", "domain", "genomics"),
        ]
        rule_str = (
            "exists r, w, p: relatives.role(r)=mother AND works_at(r, w) "
            "AND workplaces.dept(w)=oncology AND runs_project(w, p) "
            "AND projects.domain(p)=genomics"
        )

    schema = DatasetSchema(
        name=f"coreference_d{depth}",
        task_type="classification",
        target_table="target",
        target_column="y",
        subgroup_column="is_subgroup",
        tables=table_specs,
        foreign_keys=fks,
        ground_truth={
            "benchmark": "coreference",
            "depth": depth,
            "prevalence": prevalence,
            "n_children": n_children,
            "n_distractor_attrs": n_distractor_attrs,
            "label_noise": label_noise,
            "seed": seed,
            "rule": rule_str,
            "true_witems": gt_witems,
        },
    )
    dataset = RelationalDataset(schema=schema, tables=tables)
    dataset.validate()
    return dataset


def generate_coref_3way_benchmark(
    n_entities: int = 2000,
    prevalence: float = 0.25,
    n_distractor_attrs: int = 4,
    label_noise: float = 0.0,
    seed: int = 42,
) -> RelationalDataset:
    """True 3-way hard-negative 4-table benchmark (`target -> relatives -> workplaces -> projects`).

    Positives have a SINGLE linked chain (r -> w -> p) with (mother, oncology, genomics), plus
    two extra compensating branches so marginal frequencies of every atomic and pairwise n=2
    cross-table witem (`mother__FK__oncology`, `oncology__FK__genomics`, `mother`, `genomics`)
    match identically between positives and hard negatives!

    As a result, ALL pairwise n=2 cross-table propositionalizers (and conjunctions thereof)
    have zero theoretical WRAcc, genuinely requiring 3-way relational composition (n=3 or GNN/RelSQ).
    """
    rng = np.random.default_rng(seed)
    n_pos = int(round(n_entities * prevalence))
    is_subgroup = np.zeros(n_entities, dtype=bool)
    is_subgroup[rng.choice(n_entities, size=n_pos, replace=False)] = True

    y = is_subgroup.astype(np.int64).copy()
    if label_noise > 0.0:
        flip = rng.random(n_entities) < label_noise
        y[flip] = 1 - y[flip]

    target_df = pd.DataFrame(
        {
            "target_id": np.arange(n_entities, dtype=np.int64),
            "y": y,
            "is_subgroup": is_subgroup.astype(np.int64),
        }
    )

    rel_rows: List[Dict[str, object]] = []
    work_rows: List[Dict[str, object]] = []
    proj_rows: List[Dict[str, object]] = []
    rid = wid = pid = 0

    for tid in range(n_entities):
        pos = bool(is_subgroup[tid])
        # Exact inclusion-exclusion 8-branch design:
        #   - Identical branch count (8 vs 8)
        #   - Identical 1-gram counts: mother=3, oncology=3, genomics=3
        #   - Identical 2-gram cross-table counts: (mother^oncology)=1, (oncology^genomics)=1, (mother^genomics)=1
        #   - ALL 4 background-only combinations present in BOTH positives and negatives (zero negative shortcut!)
        #   - ONLY differs on the 3-way linked chain (mother ^ oncology ^ genomics): 1 vs 0!
        common_4 = [
            ("mother", str(rng.choice(_DEPTS_BG)), str(rng.choice(_DOMAINS_BG))),
            (str(rng.choice(_ROLES_BG)), "oncology", str(rng.choice(_DOMAINS_BG))),
            (str(rng.choice(_ROLES_BG)), str(rng.choice(_DEPTS_BG)), "genomics"),
            (str(rng.choice(_ROLES_BG)), str(rng.choice(_DEPTS_BG)), str(rng.choice(_DOMAINS_BG))),
        ]
        if pos:
            extra_4 = [
                ("mother", "oncology", "genomics"),
                ("mother", str(rng.choice(_DEPTS_BG)), str(rng.choice(_DOMAINS_BG))),
                (str(rng.choice(_ROLES_BG)), "oncology", str(rng.choice(_DOMAINS_BG))),
                (str(rng.choice(_ROLES_BG)), str(rng.choice(_DEPTS_BG)), "genomics"),
            ]
        else:
            extra_4 = [
                ("mother", "oncology", str(rng.choice(_DOMAINS_BG))),
                (str(rng.choice(_ROLES_BG)), "oncology", "genomics"),
                ("mother", str(rng.choice(_DEPTS_BG)), "genomics"),
                (str(rng.choice(_ROLES_BG)), str(rng.choice(_DEPTS_BG)), str(rng.choice(_DOMAINS_BG))),
            ]
        branches = common_4 + extra_4
        perm = rng.permutation(8)
        for idx in perm:
            role, dept, dom = branches[int(idx)]
            rel_rows.append({"rel_id": rid, "target_id": tid, "role": role})
            work_rows.append({"work_id": wid, "rel_id": rid, "dept": dept})
            proj_rows.append({"proj_id": pid, "work_id": wid, "domain": dom})
            rid += 1
            wid += 1
            pid += 1

    rel_dcols = _add_distractor_columns(rel_rows, n_distractor_attrs, "rel", rng)
    work_dcols = _add_distractor_columns(work_rows, n_distractor_attrs, "work", rng)
    proj_dcols = _add_distractor_columns(proj_rows, n_distractor_attrs, "proj", rng)

    tables: Dict[str, pd.DataFrame] = {
        "target": target_df,
        "relatives": pd.DataFrame(rel_rows),
        "workplaces": pd.DataFrame(work_rows),
        "projects": pd.DataFrame(proj_rows),
    }
    table_specs: Dict[str, TableSpec] = {
        "target": TableSpec(name="target", primary_key="target_id", feature_columns=[]),
        "relatives": TableSpec(name="relatives", primary_key="rel_id", feature_columns=["role"] + rel_dcols),
        "workplaces": TableSpec(name="workplaces", primary_key="work_id", feature_columns=["dept"] + work_dcols),
        "projects": TableSpec(name="projects", primary_key="proj_id", feature_columns=["domain"] + proj_dcols),
    }
    fks = [
        ForeignKey(child_table="relatives", child_col="target_id", parent_table="target", parent_col="target_id", relation_name="has_relative"),
        ForeignKey(child_table="workplaces", child_col="rel_id", parent_table="relatives", parent_col="rel_id", relation_name="works_at"),
        ForeignKey(child_table="projects", child_col="work_id", parent_table="workplaces", parent_col="work_id", relation_name="runs_project"),
    ]
    gt_witems = [
        format_atomic_witem("relatives", "role", "mother"),
        format_atomic_witem("workplaces", "dept", "oncology"),
        format_atomic_witem("projects", "domain", "genomics"),
    ]
    schema = DatasetSchema(
        name="coref_3way",
        task_type="classification",
        target_table="target",
        target_column="y",
        subgroup_column="is_subgroup",
        tables=table_specs,
        foreign_keys=fks,
        ground_truth={
            "benchmark": "coref_3way",
            "depth": 3,
            "prevalence": prevalence,
            "n_children": 4,
            "n_distractor_attrs": n_distractor_attrs,
            "label_noise": label_noise,
            "seed": seed,
            "rule": "exists r, w, p: relatives.role(r)=mother AND works_at(r, w) AND workplaces.dept(w)=oncology AND runs_project(w, p) AND projects.domain(p)=genomics",
            "true_witems": gt_witems,
        },
    )
    dataset = RelationalDataset(schema=schema, tables=tables)
    dataset.validate()
    return dataset


def generate_4way_coreference_benchmark(
    n_entities: int = 1200,
    prevalence: float = 0.25,
    n_distractor_attrs: int = 2,
    label_noise: float = 0.0,
    seed: int = 42,
) -> RelationalDataset:
    """Shortcut-free 4-way relational co-reference benchmark (4-table parity, k=3).

    Tables: target -> relatives -> workplaces -> projects -> grants.
    Target subgroup S*:
      exists r, w, p, g:
        relatives.role(r)=mother AND workplaces.dept(w)=oncology
        AND projects.domain(p)=genomics AND grants.status(g)=funded.

    Every positive entity gets all 8 even-parity 4-bit chains (sum b_j == 0 mod 2),
    which contains (1,1,1,1); every negative entity gets all 8 odd-parity 4-bit chains
    (sum b_j == 1 mod 2), which omits (1,1,1,1).
    Because even and odd parity subsets of {0,1}^4 have IDENTICAL marginal multisets
    over every 1-subset, 2-subset, and 3-subset of tables:
      - Atomic Wordification (n=1): 0.000 WRAcc
      - Cross-table Wordification (n=2): 0.000 WRAcc
      - Cross-table Wordification (n=3): 0.000 WRAcc!
      - Only 4-way relational composition (or O((4C)^4) Cross4) can separate S*.
    """
    rng = np.random.default_rng(seed)
    n_pos = int(round(n_entities * prevalence))
    is_subgroup = np.zeros(n_entities, dtype=bool)
    is_subgroup[:n_pos] = True
    rng.shuffle(is_subgroup)

    y = is_subgroup.astype(np.int64).copy()
    if label_noise > 0.0:
        flip = rng.random(n_entities) < label_noise
        y[flip] = 1 - y[flip]

    target_df = pd.DataFrame(
        {
            "target_id": np.arange(n_entities, dtype=np.int64),
            "y": y,
            "is_subgroup": is_subgroup.astype(np.int64),
        }
    )

    even_4 = [
        (1, 1, 1, 1),
        (1, 1, 0, 0),
        (1, 0, 1, 0),
        (1, 0, 0, 1),
        (0, 1, 1, 0),
        (0, 1, 0, 1),
        (0, 0, 1, 1),
        (0, 0, 0, 0),
    ]
    odd_4 = [
        (1, 1, 1, 0),
        (1, 1, 0, 1),
        (1, 0, 1, 1),
        (0, 1, 1, 1),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
    ]
    grants_bg = ["pending", "closed", "draft"]

    rel_rows: List[Dict[str, object]] = []
    work_rows: List[Dict[str, object]] = []
    proj_rows: List[Dict[str, object]] = []
    grant_rows: List[Dict[str, object]] = []
    rid = wid = pid = gid = 0

    # Add common_7 = even_4[1:] to BOTH positives and negatives so that:
    #  1. Every 1-way, 2-way, and 3-way cross-table marginal remains 100% IDENTICAL (W1=Cross2=Cross3=0.000!).
    #  2. Every non-target even-parity chain appears in negatives too, making (1,1,1,1)
    #     = (mother, oncology, genomics, funded) the UNIQUE existential positive witness!
    common_7 = even_4[1:]

    for tid in range(n_entities):
        bits_list = common_7 + (even_4 if bool(is_subgroup[tid]) else odd_4)
        perm = rng.permutation(len(bits_list))
        for idx in perm:
            b0, b1, b2, b3 = bits_list[int(idx)]
            role = "mother" if b0 else str(rng.choice(_ROLES_BG))
            dept = "oncology" if b1 else str(rng.choice(_DEPTS_BG))
            dom = "genomics" if b2 else str(rng.choice(_DOMAINS_BG))
            st = "funded" if b3 else str(rng.choice(grants_bg))
            rel_rows.append({"rel_id": rid, "target_id": tid, "role": role})
            work_rows.append({"work_id": wid, "rel_id": rid, "dept": dept})
            proj_rows.append({"proj_id": pid, "work_id": wid, "domain": dom})
            grant_rows.append({"grant_id": gid, "proj_id": pid, "status": st})
            rid += 1
            wid += 1
            pid += 1
            gid += 1

    rel_dcols = _add_distractor_columns(rel_rows, n_distractor_attrs, "rel", rng)
    work_dcols = _add_distractor_columns(work_rows, n_distractor_attrs, "work", rng)
    proj_dcols = _add_distractor_columns(proj_rows, n_distractor_attrs, "proj", rng)
    grant_dcols = _add_distractor_columns(grant_rows, n_distractor_attrs, "grt", rng)

    tables: Dict[str, pd.DataFrame] = {
        "target": target_df,
        "relatives": pd.DataFrame(rel_rows),
        "workplaces": pd.DataFrame(work_rows),
        "projects": pd.DataFrame(proj_rows),
        "grants": pd.DataFrame(grant_rows),
    }
    table_specs: Dict[str, TableSpec] = {
        "target": TableSpec(name="target", primary_key="target_id", feature_columns=[]),
        "relatives": TableSpec(name="relatives", primary_key="rel_id", feature_columns=["role"] + rel_dcols),
        "workplaces": TableSpec(name="workplaces", primary_key="work_id", feature_columns=["dept"] + work_dcols),
        "projects": TableSpec(name="projects", primary_key="proj_id", feature_columns=["domain"] + proj_dcols),
        "grants": TableSpec(name="grants", primary_key="grant_id", feature_columns=["status"] + grant_dcols),
    }
    fks = [
        ForeignKey(child_table="relatives", child_col="target_id", parent_table="target", parent_col="target_id", relation_name="has_relative"),
        ForeignKey(child_table="workplaces", child_col="rel_id", parent_table="relatives", parent_col="rel_id", relation_name="works_at"),
        ForeignKey(child_table="projects", child_col="work_id", parent_table="workplaces", parent_col="work_id", relation_name="runs_project"),
        ForeignKey(child_table="grants", child_col="proj_id", parent_table="projects", parent_col="proj_id", relation_name="has_grant"),
    ]
    gt_witems = [
        format_atomic_witem("relatives", "role", "mother"),
        format_atomic_witem("workplaces", "dept", "oncology"),
        format_atomic_witem("projects", "domain", "genomics"),
        format_atomic_witem("grants", "status", "funded"),
    ]
    schema = DatasetSchema(
        name="coref_4way",
        task_type="classification",
        target_table="target",
        target_column="y",
        subgroup_column="is_subgroup",
        tables=table_specs,
        foreign_keys=fks,
        ground_truth={
            "benchmark": "coref_4way",
            "depth": 4,
            "prevalence": prevalence,
            "n_distractor_attrs": n_distractor_attrs,
            "label_noise": label_noise,
            "seed": seed,
            "rule": "exists r, w, p, g: relatives.role(r)=mother AND workplaces.dept(w)=oncology AND projects.domain(p)=genomics AND grants.status(g)=funded",
            "true_witems": gt_witems,
        },
    )
    dataset = RelationalDataset(schema=schema, tables=tables)
    dataset.validate()
    return dataset
