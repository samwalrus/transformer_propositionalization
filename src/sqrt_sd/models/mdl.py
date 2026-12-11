"""Minimum Description Length (MDL) scoring and stopping criterion for robust subgroup lists.

Implements the Bayesian/NML-style subgroup list encoding from:
    Proença, Grünwald, Bäck, & van Leeuwen (2021/2022), "Robust Subgroup Discovery" (arXiv:2103.13686).

A candidate relational rule R_k is added to the subgroup list M only if it strictly reduces
total description length L_MDL(D, M) = L(M) + L(D | M) (in bits), automatically choosing
the number of subgroups K_hat and returning K_hat = 0 on pure noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from scipy.special import gammaln

from sqrt_sd.models.rule_extraction import RelationalClause


def universal_integer_code_bits(n: int) -> float:
    """Rissanen's universal code length L_N(n) in bits for positive integer n >= 1."""
    if n <= 0:
        return 1.0
    # L_N(n) = log2(2.865064) + log2(n) + log2(log2(n)) + ...
    total = math.log2(2.865064)
    x = float(n)
    while x > 1.0:
        x = math.log2(x)
        if x > 0.0:
            total += x
    return total


def log2_comb(n: int, k: int) -> float:
    """Exact log2(C(n, k)) in bits using gammaln."""
    if k < 0 or k > n:
        return 0.0
    return float((gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)) / math.log(2.0))


def bayesian_bernoulli_code_bits(n_pos: int, n_total: int) -> float:
    """Exact Bayesian Beta(1, 1) / Laplace prequential code length in bits for a binary segment.

    L(n_1, n_0) = -log2( Gamma(n_1 + 1) * Gamma(n_0 + 1) / Gamma(n + 2) )
    Zero hyperparameters, exact for all finite n >= 0 (including pure 0 or pure 1 segments).
    """
    if n_total <= 0:
        return 0.0
    n_neg = n_total - n_pos
    ln_code = gammaln(n_total + 2) - gammaln(n_pos + 1) - gammaln(n_neg + 1)
    return float(ln_code / math.log(2.0))


def clause_model_bits(clause: RelationalClause, vocab_size: int) -> float:
    """Model encoding cost L(R) in bits for a single variable-bound relational clause."""
    m = len(clause.atom_literals)
    if m == 0:
        return 0.0
    v_eff = max(vocab_size, m + 1)
    # 1. Number of literals m
    bits = universal_integer_code_bits(m)
    # 2. Choice of m atomic witems from vocabulary V
    bits += log2_comb(v_eff, m)
    # 3. Structural encoding: variable partition + FK links
    n_vars = len(clause.variables)
    if m > 1:
        bits += math.log2(m)  # number of distinct variables in {1..m}
        bits += len(clause.fk_links) * (1.0 + math.log2(max(n_vars, 2)))
    return float(bits)


@dataclass
class MDLScore:
    """Breakdown of Minimum Description Length (in bits) for an ordered subgroup list."""

    num_rules: int
    model_bits: float
    data_bits: float
    total_bits: float
    empty_model_bits: float
    compression_gain_bits: float


def compute_subgroup_list_mdl(
    clauses: Sequence[RelationalClause],
    hard_masks: Sequence[np.ndarray],
    y: np.ndarray,
    vocab_size: int,
) -> MDLScore:
    """Compute exact total MDL code length L(M) + L(D | M) in bits for an ordered subgroup list."""
    y_bin = (np.asarray(y) > 0.5).astype(np.int64)
    n_total = len(y_bin)
    n_pos_total = int(y_bin.sum())

    empty_data_bits = bayesian_bernoulli_code_bits(n_pos_total, n_total)
    empty_total_bits = universal_integer_code_bits(1) + empty_data_bits

    if not clauses:
        return MDLScore(
            num_rules=0,
            model_bits=universal_integer_code_bits(1),
            data_bits=empty_data_bits,
            total_bits=empty_total_bits,
            empty_model_bits=empty_total_bits,
            compression_gain_bits=0.0,
        )

    # Model bits: number of rules k + sum of each clause's encoding bits
    model_bits = universal_integer_code_bits(len(clauses) + 1)
    for cl in clauses:
        model_bits += clause_model_bits(cl, vocab_size=vocab_size)

    # Data bits: partition examples into exclusive list segments G_1, ..., G_k and default G_def
    uncovered = np.ones(n_total, dtype=bool)
    data_bits = 0.0
    for mask in hard_masks:
        seg = uncovered & np.asarray(mask, dtype=bool)
        seg_n = int(seg.sum())
        if seg_n > 0:
            seg_pos = int(y_bin[seg].sum())
            data_bits += bayesian_bernoulli_code_bits(seg_pos, seg_n)
            uncovered = uncovered & (~seg)

    def_n = int(uncovered.sum())
    if def_n > 0:
        def_pos = int(y_bin[uncovered].sum())
        data_bits += bayesian_bernoulli_code_bits(def_pos, def_n)

    total_bits = model_bits + data_bits
    return MDLScore(
        num_rules=len(clauses),
        model_bits=float(model_bits),
        data_bits=float(data_bits),
        total_bits=float(total_bits),
        empty_model_bits=float(empty_total_bits),
        compression_gain_bits=float(empty_total_bits - total_bits),
    )


def evaluate_mdl_addition(
    existing_clauses: Sequence[RelationalClause],
    existing_masks: Sequence[np.ndarray],
    candidate_clause: RelationalClause,
    candidate_mask: np.ndarray,
    y: np.ndarray,
    vocab_size: int,
    require_positive_enrichment: bool = True,
    min_gain_bits: float = 0.0,
) -> tuple[bool, float, MDLScore]:
    """Check whether adding `candidate_clause` strictly improves MDL compression (Proença et al.).

    Returns `(accepted, delta_bits_saved, new_mdl_score)`.
    """
    if not candidate_clause.atom_literals:
        cur = compute_subgroup_list_mdl(existing_clauses, existing_masks, y, vocab_size)
        return False, 0.0, cur

    y_bin = (np.asarray(y) > 0.5).astype(np.int64)
    uncovered = np.ones(len(y_bin), dtype=bool)
    for m in existing_masks:
        uncovered = uncovered & (~np.asarray(m, dtype=bool))

    cand_bool = np.asarray(candidate_mask, dtype=bool)
    new_seg = uncovered & cand_bool
    rem_def = uncovered & (~cand_bool)

    # Candidate must cover at least some currently uncovered examples
    if int(new_seg.sum()) == 0:
        cur = compute_subgroup_list_mdl(existing_clauses, existing_masks, y, vocab_size)
        return False, 0.0, cur

    if require_positive_enrichment:
        p_seg = float(y_bin[new_seg].mean())
        p_ref = float(y_bin[rem_def].mean()) if int(rem_def.sum()) > 0 else float(y_bin.mean())
        if p_seg <= p_ref:
            cur = compute_subgroup_list_mdl(existing_clauses, existing_masks, y, vocab_size)
            return False, -1.0, cur

    before = compute_subgroup_list_mdl(existing_clauses, existing_masks, y, vocab_size)
    after = compute_subgroup_list_mdl(
        list(existing_clauses) + [candidate_clause],
        list(existing_masks) + [cand_bool],
        y,
        vocab_size,
    )
    delta_saved = before.total_bits - after.total_bits
    accepted = delta_saved > min_gain_bits
    return accepted, float(delta_saved), after
