"""Explicit two-stage Propositionalization -> DSSD / SSD++ baselines and ILP (Metagol / Noisy Popper) runners.

Makes the two-stage requirement of propositional SD methods explicit:
  Stage 1: Relational Propositionalization (`word_n1`, `word_cross_n2`, `relaggs`, or `direct` for single-table)
  Stage 2: Propositional Subgroup Set / List Learner (`DSSD` or `SSD++`)

And compares directly against first-order ILP systems:
  - Real Metagol (`third_party/metagol.pl` executed via SWI-Prolog): noise-free dyadic MIL with predicate invention
  - Noise-Tolerant Popper-style Constrained ILP: Generate-Test-Constrain first-order clause search minimizing FP + FN
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sqrt_sd.baselines.methods import _expand_compound_witems
from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import (
    EDGE_FK_PARENT_TO_CHILD,
    _build_indexes,
    _extract_neighborhood,
    format_atomic_witem,
    wordification_feature_matrix,
)
from sqrt_sd.metrics.subgroup import auroc, jaccard_index, rule_recovery_f1, wracc
from sqrt_sd.models.mdl import log2_comb as _log2_comb
from sqrt_sd.models.mdl import universal_integer_code_bits as rissanen_int_bits


# ============================================================================
# Stage 1: Explicit Propositionalization Helper
# ============================================================================


def _propositionalize_stage1(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    prop_method: str = "word_cross_n2",
    max_hops: int = 3,
    max_features: int = 50_000,
) -> Tuple[np.ndarray, List[str], float]:
    """Explicit Stage 1: transform a RelationalDataset into a binary matrix (N, V) and feature names."""
    t0 = time.perf_counter()
    if prop_method in ("word_n1", "direct"):
        X_sp, vocab = wordification_feature_matrix(
            dataset, word_att_length=1, max_hops=max_hops, cross_table=False, max_features=max_features
        )
        X_bin = (X_sp.toarray() > 0).astype(bool)
    elif prop_method == "word_n2":
        X_sp, vocab = wordification_feature_matrix(
            dataset, word_att_length=2, max_hops=max_hops, cross_table=False, max_features=max_features
        )
        X_bin = (X_sp.toarray() > 0).astype(bool)
    elif prop_method == "word_cross_n2":
        X_sp, vocab = wordification_feature_matrix(
            dataset, word_att_length=2, max_hops=max_hops, cross_table=True, max_features=max_features
        )
        X_bin = (X_sp.toarray() > 0).astype(bool)
    else:
        raise ValueError(f"Unknown prop_method: {prop_method}")
    return X_bin, vocab, float(time.perf_counter() - t0)


# ============================================================================
# Stage 2A: Explicit Two-Stage Propositionalization -> DSSD
# ============================================================================


def run_prop_then_dssd(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    prop_method: str = "word_cross_n2",
    num_subgroups: int = 5,
    overlap_gamma: float = 0.5,
    beam_width: int = 10,
    max_rule_len: int = 3,
    max_hops: int = 3,
) -> Dict[str, object]:
    """Explicit two-stage `Propositionalization -> DSSD` (van Leeuwen & Knobbe, 2012).

    Stage 1 converts the multi-table database into a propositional binary matrix.
    Stage 2 runs sequential DSSD beam search with multiplicative cover-based positive
    down-weighting (gamma) and description-based deduplication.
    """
    X_bin, vocab, dt_prop = _propositionalize_stage1(dataset, train_idx, prop_method=prop_method, max_hops=max_hops)
    t_sd0 = time.perf_counter()

    target_df = dataset.tables[dataset.schema.target_table]
    y = target_df[dataset.schema.target_column].to_numpy(dtype=np.float64)
    X_tr, y_tr = X_bin[train_idx], y[train_idx]
    X_te, y_te = X_bin[test_idx], y[test_idx]
    n_tr, n_feat = X_tr.shape

    weights = np.ones(n_tr, dtype=np.float64)
    used_feature_sets: List[set[int]] = []
    rules_feats: List[List[str]] = []
    test_masks: List[np.ndarray] = []

    for _ in range(num_subgroups):
        w_sum = float(weights.sum())
        if w_sum <= 1e-8 or n_feat == 0:
            break
        y_bar_w = float((weights * y_tr).sum() / w_sum)
        wy = weights * (y_tr - y_bar_w)
        single_sc = (X_tr.astype(np.float64) * wy[:, None]).sum(axis=0) / w_sum
        top_cand = np.argsort(single_sc)[::-1][: min(64, n_feat)]

        beam: List[Tuple[float, Tuple[int, ...], np.ndarray]] = [(0.0, (), np.ones(n_tr, dtype=bool))]
        best: Tuple[float, Tuple[int, ...], np.ndarray] = (-1e9, (), np.zeros(n_tr, dtype=bool))

        for _d in range(max_rule_len):
            cands: List[Tuple[float, Tuple[int, ...], np.ndarray]] = []
            seen = set()
            for _, tup, mask in beam:
                for fi in top_cand:
                    f_int = int(fi)
                    if f_int in tup:
                        continue
                    ntup = tuple(sorted(tup + (f_int,)))
                    if ntup in seen:
                        continue
                    seen.add(ntup)
                    # Description-based diversity: avoid exact duplicate feature sets
                    fset = set(ntup)
                    if any(fset == prev for prev in used_feature_sets):
                        continue
                    nmask = mask & X_tr[:, f_int]
                    if nmask.sum() < 5:
                        continue
                    sc = float(wy[nmask].sum() / w_sum)
                    cands.append((sc, ntup, nmask))
                    if sc > best[0]:
                        best = (sc, ntup, nmask)
            if not cands:
                break
            cands.sort(key=lambda t: t[0], reverse=True)
            beam = cands[:beam_width]

        if not best[1]:
            break
        used_feature_sets.append(set(best[1]))
        rules_feats.append([vocab[c] for c in best[1]])
        te_mask = np.all(X_te[:, list(best[1])], axis=1)
        test_masks.append(te_mask)

        # DSSD multiplicative positive down-weighting
        if overlap_gamma <= 1e-6:
            weights = np.where(best[2] & (y_tr > 0.5), 0.0, weights)
        else:
            weights = np.where(best[2] & (y_tr > 0.5), weights * overlap_gamma, weights)

    dt_sd = float(time.perf_counter() - t_sd0)
    if test_masks:
        union_te = np.any(np.stack(test_masks, axis=1), axis=1)
        top1_te = test_masks[0]
    else:
        union_te = np.zeros(len(test_idx), dtype=bool)
        top1_te = np.zeros(len(test_idx), dtype=bool)

    pair_jacc = [
        jaccard_index(test_masks[i], test_masks[j])
        for i in range(len(test_masks))
        for j in range(i + 1, len(test_masks))
    ]
    return {
        "prop_method": prop_method,
        "prop_feature_dim": int(n_feat),
        "prop_time_sec": round(dt_prop, 3),
        "sd_time_sec": round(dt_sd, 3),
        "total_time_sec": round(dt_prop + dt_sd, 3),
        "num_subgroups_found": len(rules_feats),
        "top1_test_wracc": wracc(y_te, top1_te.astype(np.float64)),
        "set_union_wracc": wracc(y_te, union_te.astype(np.float64)),
        "set_union_coverage": float(union_te.mean()),
        "mean_pairwise_jaccard": float(np.mean(pair_jacc)) if pair_jacc else 0.0,
        "rules": [" AND ".join(rf) for rf in rules_feats],
        "rule_atomics": [_expand_compound_witems(rf) for rf in rules_feats],
    }


# ============================================================================
# Stage 2B: Explicit Two-Stage Propositionalization -> SSD++ (MDL Subgroup List)
# ============================================================================


def _prop_list_mdl_bits(
    rule_lengths: Sequence[int],
    rule_masks: Sequence[np.ndarray],
    y: np.ndarray,
    vocab_size: int,
) -> float:
    """Exact Bayesian Beta(1,1) + Rissanen MDL bits for a propositional subgroup list (SSD++)."""
    y_bin = (np.asarray(y) > 0.5).astype(np.int64)
    n = len(y_bin)
    k = len(rule_masks)

    def _seg_bits(seg_y: np.ndarray) -> float:
        m = len(seg_y)
        if m == 0:
            return 0.0
        p = int(seg_y.sum())
        return math.log2(m + 1) + _log2_comb(m, p)

    covered = np.zeros(n, dtype=bool)
    data_bits = 0.0
    for mask in rule_masks:
        eff = mask & (~covered)
        data_bits += _seg_bits(y_bin[eff])
        covered |= eff
    data_bits += _seg_bits(y_bin[~covered])

    model_bits = rissanen_int_bits(k)
    v_eff = max(2, vocab_size)
    for rlen in rule_lengths:
        model_bits += rissanen_int_bits(rlen) + _log2_comb(v_eff, min(rlen, v_eff))
    return float(data_bits + model_bits)


def run_prop_then_ssdpp(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    prop_method: str = "word_cross_n2",
    k_max: int = 5,
    beam_width: int = 10,
    max_rule_len: int = 3,
    max_hops: int = 3,
    min_gain_bits: float = 2.0,
    positive_only: bool = True,
) -> Dict[str, object]:
    """Explicit two-stage `Propositionalization -> SSD++` (Proença et al., 2022).

    Stage 1 converts the multi-table database into a propositional binary matrix.
    Stage 2 runs greedy beam search adding rules to a disjoint subgroup list ONLY while
    each rule strictly reduces Bayesian/MDL code length on the training data.
    When ``positive_only=True`` (standard positive-class SD), candidate subgroups must
    enrich the positive class relative to the uncovered background.
    """
    X_bin, vocab, dt_prop = _propositionalize_stage1(dataset, train_idx, prop_method=prop_method, max_hops=max_hops)
    t_sd0 = time.perf_counter()

    target_df = dataset.tables[dataset.schema.target_table]
    y = target_df[dataset.schema.target_column].to_numpy(dtype=np.float64)
    X_tr, y_tr = X_bin[train_idx], y[train_idx]
    X_te, y_te = X_bin[test_idx], y[test_idx]
    n_tr, n_feat = X_tr.shape

    accepted_lens: List[int] = []
    accepted_tr_masks: List[np.ndarray] = []
    accepted_te_masks: List[np.ndarray] = []
    accepted_rules: List[List[str]] = []

    cur_mdl = _prop_list_mdl_bits([], [], y_tr, vocab_size=n_feat)
    null_te_mdl = _prop_list_mdl_bits([], [], y_te, vocab_size=n_feat)
    covered_tr = np.zeros(n_tr, dtype=bool)
    global_pos_rate = float(y_tr.mean()) if n_tr > 0 else 0.5

    for _ in range(k_max):
        uncov = ~covered_tr
        if uncov.sum() < 10 or n_feat == 0:
            break
        # Pre-filter top-64 candidate single features by WRAcc on uncovered instances
        y_u = y_tr[uncov]
        uncov_pos_rate = float(y_u.mean())
        yc_u = y_u - uncov_pos_rate
        single_sc = (X_tr[uncov].astype(np.float64) * yc_u[:, None]).mean(axis=0)
        if positive_only:
            top_cand = np.argsort(single_sc)[::-1][: min(64, n_feat)]
        else:
            top_cand = np.argsort(np.abs(single_sc))[::-1][: min(64, n_feat)]

        beam: List[Tuple[float, Tuple[int, ...], np.ndarray]] = [(0.0, (), np.ones(n_tr, dtype=bool))]
        best_gain = -1e9
        best_tup: Tuple[int, ...] = ()
        best_mask = np.zeros(n_tr, dtype=bool)

        for _d in range(max_rule_len):
            cands: List[Tuple[float, Tuple[int, ...], np.ndarray]] = []
            seen = set()
            for _, tup, mask in beam:
                for fi in top_cand:
                    f_int = int(fi)
                    if f_int in tup:
                        continue
                    ntup = tuple(sorted(tup + (f_int,)))
                    if ntup in seen:
                        continue
                    seen.add(ntup)
                    nmask = mask & X_tr[:, f_int]
                    eff_mask = nmask & uncov
                    eff_cnt = int(eff_mask.sum())
                    if eff_cnt < 5:
                        continue
                    if positive_only and float(y_tr[eff_mask].mean()) <= max(uncov_pos_rate, global_pos_rate):
                        continue
                    cand_mdl = _prop_list_mdl_bits(
                        accepted_lens + [len(ntup)],
                        accepted_tr_masks + [nmask],
                        y_tr,
                        vocab_size=n_feat,
                    )
                    gain = cur_mdl - cand_mdl
                    cands.append((gain, ntup, nmask))
                    if gain > best_gain:
                        best_gain = gain
                        best_tup = ntup
                        best_mask = nmask
            if not cands:
                break
            cands.sort(key=lambda t: t[0], reverse=True)
            beam = cands[:beam_width]

        if best_gain <= min_gain_bits or not best_tup:
            break
        accepted_lens.append(len(best_tup))
        accepted_tr_masks.append(best_mask)
        accepted_te_masks.append(np.all(X_te[:, list(best_tup)], axis=1))
        accepted_rules.append([vocab[c] for c in best_tup])
        cur_mdl -= best_gain
        covered_tr |= best_mask

    dt_sd = float(time.perf_counter() - t_sd0)
    if accepted_te_masks:
        union_te = np.any(np.stack(accepted_te_masks, axis=1), axis=1)
        top1_te = accepted_te_masks[0]
    else:
        union_te = np.zeros(len(test_idx), dtype=bool)
        top1_te = np.zeros(len(test_idx), dtype=bool)

    final_te_mdl = _prop_list_mdl_bits(accepted_lens, accepted_te_masks, y_te, vocab_size=n_feat)
    return {
        "prop_method": prop_method,
        "prop_feature_dim": int(n_feat),
        "prop_time_sec": round(dt_prop, 3),
        "sd_time_sec": round(dt_sd, 3),
        "total_time_sec": round(dt_prop + dt_sd, 3),
        "num_subgroups_found": len(accepted_rules),
        "top1_test_wracc": wracc(y_te, top1_te.astype(np.float64)),
        "set_union_wracc": wracc(y_te, union_te.astype(np.float64)),
        "set_union_coverage": float(union_te.mean()),
        "test_mdl_compression_gain_bits": round(float(null_te_mdl - final_te_mdl), 2),
        "rules": [" AND ".join(rf) for rf in accepted_rules],
        "rule_atomics": [_expand_compound_witems(rf) for rf in accepted_rules],
    }


# ============================================================================
# ILP Baseline 1: Real Metagol (SWI-Prolog + third_party/metagol.pl)
# ============================================================================


def _sanitize_prolog_atom(text: str) -> str:
    clean = re.sub(r"[^a-z0-9_]", "_", str(text).lower())
    if not clean or not clean[0].isalpha():
        clean = "p_" + clean
    return clean


def run_metagol_ilp(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    metagol_path: Path = Path("third_party/metagol.pl"),
    max_clauses: int = 5,
    max_train_examples: int = 120,
    timeout_sec: int = 15,
    seed: int = 42,
) -> Dict[str, object]:
    """Run REAL Metagol (Muggleton et al., 2015) via SWI-Prolog on a multi-table RelationalDataset.

    Exports relational facts as unary attribute predicates + binary foreign-key predicates,
    provides Metagol's dyadic metarules (ident, conj, precon/existential, chain), learns a
    first-order Prolog program (with invented predicates target_1/1, ...), and evaluates it
    in SWI-Prolog on `test_idx`. Because standard Metagol requires 100% consistency with all
    training examples, noisy datasets naturally expose its brittleness.
    """
    swipl = shutil.which("swipl") or "/Applications/SWI-Prolog.app/Contents/MacOS/swipl"
    if not Path(swipl).exists() or not metagol_path.exists():
        return {"status": "unavailable", "test_wracc": 0.0, "test_auroc": 0.5, "program": ""}

    t0 = time.perf_counter()
    schema = dataset.schema
    target_df = dataset.tables[schema.target_table]
    t_pk_col = schema.tables[schema.target_table].primary_key
    t_pks = target_df[t_pk_col].tolist()
    y = target_df[schema.target_column].to_numpy(dtype=np.int64)

    # Subsample training examples if very large (Metagol is exact Prolog backtracking)
    rng = np.random.default_rng(seed)
    tr_use = np.asarray(train_idx, dtype=np.int64)
    if len(tr_use) > max_train_examples:
        pos_tr = tr_use[y[tr_use] == 1]
        neg_tr = tr_use[y[tr_use] == 0]
        n_pos = min(len(pos_tr), max_train_examples // 3)
        n_neg = min(len(neg_tr), max_train_examples - n_pos)
        tr_use = np.concatenate(
            [
                rng.choice(pos_tr, size=n_pos, replace=False),
                rng.choice(neg_tr, size=n_neg, replace=False),
            ]
        )

    needed_idx = sorted(set(tr_use.tolist()) | set(test_idx.tolist()))
    row_by_pk, adj = _build_indexes(dataset)

    unary_facts: Dict[str, List[str]] = defaultdict(list)
    binary_facts: Dict[str, List[Tuple[str, str]]] = defaultdict(list)

    def _ent_atom(tbl: str, pk: object) -> str:
        return _sanitize_prolog_atom(f"{tbl}_{pk}")

    seen_entities: set[Tuple[str, object]] = set()
    for idx in needed_idx:
        t_pk = t_pks[idx]
        entities, entity_edges = _extract_neighborhood(schema.target_table, t_pk, adj, max_hops=3)
        for tbl_name, pk_val, _ in entities:
            if (tbl_name, pk_val) in seen_entities:
                continue
            seen_entities.add((tbl_name, pk_val))
            e_atom = _ent_atom(tbl_name, pk_val)
            spec = schema.tables[tbl_name]
            row = row_by_pk[tbl_name][pk_val]
            for col in spec.feature_columns:
                val = row[col]
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    continue
                pred = _sanitize_prolog_atom(f"{tbl_name}_{col}_{val}")
                unary_facts[pred].append(e_atom)
        for (u, v), etype in entity_edges.items():
            if etype == EDGE_FK_PARENT_TO_CHILD:
                u_tbl, u_pk, _ = entities[u]
                v_tbl, v_pk, _ = entities[v]
                bpred = _sanitize_prolog_atom(f"has_{v_tbl}")
                binary_facts[bpred].append((_ent_atom(u_tbl, u_pk), _ent_atom(v_tbl, v_pk)))

    pos_atoms = [_ent_atom(schema.target_table, t_pks[i]) for i in tr_use if y[i] == 1]
    neg_atoms = [_ent_atom(schema.target_table, t_pks[i]) for i in tr_use if y[i] == 0]
    test_atoms = [_ent_atom(schema.target_table, t_pks[i]) for i in test_idx]

    lines: List[str] = [
        f":- use_module('{metagol_path.resolve()}').",
        f"metagol:max_clauses({max_clauses}).",
        # Dyadic & unary existential metarules (chain, existential hop, same-entity conjunction, ident)
        "metarule([P,Q], [P,A], [[Q,A]]).",
        "metarule([P,Q,R], [P,A], [[Q,A],[R,A]]).",
        "metarule([P,Q,R], [P,A], [[Q,A,B],[R,B]]).",
        "metarule([P,Q,R], [P,A,B], [[Q,A,C],[R,C,B]]).",
    ]
    for bpred in sorted(binary_facts.keys()):
        lines.append(f"body_pred({bpred}/2).")
    for upred in sorted(unary_facts.keys()):
        lines.append(f"body_pred({upred}/1).")
    for bpred, pairs in sorted(binary_facts.items()):
        for a, b in sorted(set(pairs)):
            lines.append(f"{bpred}({a}, {b}).")
    for upred, atoms in sorted(unary_facts.items()):
        for a in sorted(set(atoms)):
            lines.append(f"{upred}({a}).")

    pos_list = "[" + ",".join(f"target({a})" for a in pos_atoms) + "]"
    neg_list = "[" + ",".join(f"target({a})" for a in neg_atoms) + "]"
    test_list = "[" + ",".join(test_atoms) + "]"

    lines.extend(
        [
            "run_metagol :-",
            f"    ( learn({pos_list}, {neg_list}, Prog) ->",
            "        writeln('STATUS:OK'),",
            "        pprint(Prog),",
            "        writeln('PREDS_START'),",
            "        assert_prog(Prog),",
            f"        eval_tests({test_list}),",
            "        writeln('PREDS_END')",
            "    ; writeln('STATUS:FAIL')",
            "    ).",
            "assert_prog([]).",
            "assert_prog([Sub|T]) :- metagol:metasub_to_clause(Sub, Clause), assertz(user:Clause), assert_prog(T).",
            "eval_tests([]).",
            "eval_tests([X|Xs]) :- ( catch(user:target(X), _, fail) -> writeln(1) ; writeln(0) ), eval_tests(Xs).",
        ]
    )

    with tempfile.NamedTemporaryFile("w", suffix=".pl", delete=False) as tf:
        tf.write("\n".join(lines) + "\n")
        pl_path = Path(tf.name)

    try:
        proc = subprocess.run(
            [swipl, "-q", "-s", str(pl_path), "-g", "run_metagol", "-t", "halt"],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        stdout = proc.stdout
        status = "ok" if "STATUS:OK" in stdout else "failed_inconsistent"
    except subprocess.TimeoutExpired:
        stdout = ""
        status = "timeout"
    finally:
        pl_path.unlink(missing_ok=True)

    elapsed = float(time.perf_counter() - t0)
    y_te = y[test_idx].astype(np.float64)

    if status != "ok":
        return {
            "status": status,
            "time_sec": round(elapsed, 3),
            "test_coverage": 0.0,
            "test_wracc": 0.0,
            "test_auroc": 0.5,
            "test_accuracy": float(max(y_te.mean(), 1.0 - y_te.mean())),
            "program": "",
        }

    # Parse program text and test predictions
    prog_lines: List[str] = []
    preds: List[int] = []
    mode = "none"
    for ln in stdout.splitlines():
        s = ln.strip()
        if s == "STATUS:OK":
            mode = "prog"
            continue
        if s == "PREDS_START":
            mode = "preds"
            continue
        if s == "PREDS_END":
            mode = "done"
            continue
        if mode == "prog" and s and not s.startswith("%"):
            prog_lines.append(s)
        elif mode == "preds" and s in ("0", "1"):
            preds.append(int(s))

    pred_arr = np.asarray(preds, dtype=np.float64) if len(preds) == len(y_te) else np.zeros_like(y_te)
    return {
        "status": "ok",
        "time_sec": round(elapsed, 3),
        "test_coverage": float(pred_arr.mean()),
        "test_wracc": wracc(y_te, pred_arr),
        "test_auroc": auroc(y_te, pred_arr),
        "test_accuracy": float(np.mean(pred_arr == y_te)),
        "program": " ".join(prog_lines),
    }


# ============================================================================
# ILP Baseline 2: Noise-Tolerant Popper-Style Constrained ILP (Max-Accuracy)
# ============================================================================


def run_noisy_popper_ilp(
    dataset: RelationalDataset,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    max_hops: int = 2,
    max_clause_len: int = 3,
    beam_width: int = 12,
    max_features: int = 50_000,
) -> Dict[str, object]:
    """Noise-tolerant Popper-style Generate-Test-Constrain ILP (Cropper & Morel, 2021 noisy mode).

    Searches connected relational clauses minimizing classification error (FP + FN, equivalently
    maximizing TP + TN, matching Popper's noisy MaxSAT objective) with branch-and-bound
    specialization pruning: if a clause's current TP + (N_neg) cannot beat the incumbent best
    accuracy (Popper's noisy specialization constraint), all specializations are pruned.
    """
    t0 = time.perf_counter()
    X_sp, vocab = wordification_feature_matrix(
        dataset,
        word_att_length=2,
        max_hops=max_hops,
        cross_table=(max_hops >= 2),
        max_features=max_features,
    )
    X_bin = (X_sp.toarray() > 0).astype(bool)
    target_df = dataset.tables[dataset.schema.target_table]
    y = (target_df[dataset.schema.target_column].to_numpy(dtype=np.float64) > 0.5).astype(bool)

    X_tr, y_tr = X_bin[train_idx], y[train_idx]
    X_te, y_te = X_bin[test_idx], y[test_idx]
    n_tr, n_feat = X_tr.shape
    n_neg_tr = int((~y_tr).sum())

    # Empty hypothesis (predict all negative) sets the baseline accuracy floor (as in noisy Popper!)
    best_correct = n_neg_tr
    best_tup: Tuple[int, ...] = ()

    if n_feat > 0:
        # Rank single relational literals by TP - FP
        tp_s = (X_tr & y_tr[:, None]).sum(axis=0)
        fp_s = (X_tr & (~y_tr)[:, None]).sum(axis=0)
        top_cand = np.argsort(tp_s - fp_s)[::-1][: min(64, n_feat)]

        beam: List[Tuple[int, Tuple[int, ...], np.ndarray]] = [(n_neg_tr, (), np.ones(n_tr, dtype=bool))]
        for _ in range(max_clause_len):
            cands: List[Tuple[int, Tuple[int, ...], np.ndarray]] = []
            seen = set()
            for _, tup, mask in beam:
                for fi in top_cand:
                    f_int = int(fi)
                    if f_int in tup:
                        continue
                    ntup = tuple(sorted(tup + (f_int,)))
                    if ntup in seen:
                        continue
                    seen.add(ntup)
                    nmask = mask & X_tr[:, f_int]
                    tp = int((nmask & y_tr).sum())
                    fp = int((nmask & (~y_tr)).sum())
                    # Popper noisy specialization bound: even if specializing eliminates ALL FP,
                    # max achievable TP + TN <= tp + n_neg_tr. Prune if <= best_correct!
                    if tp + n_neg_tr <= best_correct:
                        continue
                    correct = tp + (n_neg_tr - fp)
                    cands.append((correct, ntup, nmask))
                    if correct > best_correct:
                        best_correct = correct
                        best_tup = ntup
            if not cands:
                break
            cands.sort(key=lambda t: t[0], reverse=True)
            beam = cands[:beam_width]

    elapsed = float(time.perf_counter() - t0)
    if best_tup:
        pred_te = np.all(X_te[:, list(best_tup)], axis=1)
        raw_feats = [vocab[c] for c in best_tup]
    else:
        pred_te = np.zeros(len(test_idx), dtype=bool)
        raw_feats = []

    y_te_f = y_te.astype(np.float64)
    return {
        "time_sec": round(elapsed, 3),
        "test_coverage": float(pred_te.mean()),
        "test_wracc": wracc(y_te_f, pred_te.astype(np.float64)),
        "test_auroc": auroc(y_te_f, pred_te.astype(np.float64)),
        "test_accuracy": float(np.mean(pred_te == y_te)),
        "extracted_rule": " AND ".join(raw_feats) if raw_feats else "<EMPTY (default negative)>",
        "rule_atomics": _expand_compound_witems(raw_feats),
    }
