"""Deterministic post-hoc symbolic rule extraction from SQRT attention rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class ExtractedRule:
    """Human-readable conjunctive atomic-witem rule extracted for one subgroup slot."""

    slot_index: int
    witems: List[str]
    witem_scores: Dict[str, float]
    coverage: float
    mean_membership: float
    rule_string: str


def extract_subgroup_rules(
    vocab: Sequence[str],
    token_ids: np.ndarray,
    attention_mask: np.ndarray,
    memberships: np.ndarray,
    rollout_attn: np.ndarray,
    activation_threshold: float = 0.5,
    min_share_of_top: float = 0.30,
    min_abs_score: float = 0.03,
    max_conjuncts: int = 5,
    use_contrastive_lift: bool = True,
) -> List[ExtractedRule]:
    """Extract deterministic conjunctive rules from trained SQRT rollout attributions.

    For each subgroup slot k:
      1. Identify activating instances I_k = {i : s_k(x_i) > activation_threshold}.
      2. Compute per-witem mean rollout attribution inside I_k (and optionally subtract
         background mean attribution outside I_k when `use_contrastive_lift=True` so
         ubiquitous constant tokens are automatically suppressed).
      3. Keep top atomic witems above `max(min_abs_score, min_share_of_top * max_score)`
         up to `max_conjuncts`.
    """
    n_examples, n_slots = memberships.shape
    vocab_size = len(vocab)
    rules: List[ExtractedRule] = []

    for k in range(n_slots):
        s_k = memberships[:, k]
        act_mask = s_k > activation_threshold
        coverage = float(act_mask.mean()) if n_examples > 0 else 0.0
        mean_s = float(s_k.mean()) if n_examples > 0 else 0.0

        # Fall back to top 20% activating instances if hard threshold is empty
        if not np.any(act_mask):
            cutoff = float(np.quantile(s_k, 0.8))
            act_mask = s_k >= cutoff
        inact_mask = ~act_mask

        # Aggregate rollout attribution per witem token ID
        pos_mass = np.zeros(vocab_size, dtype=np.float64)
        neg_mass = np.zeros(vocab_size, dtype=np.float64)

        n_pos = int(act_mask.sum())
        n_neg = int(inact_mask.sum())

        for i in range(n_examples):
            valid = attention_mask[i]
            toks = token_ids[i, valid]
            weights = rollout_attn[i, k, valid]
            if act_mask[i]:
                np.add.at(pos_mass, toks, weights)
            else:
                np.add.at(neg_mass, toks, weights)

        pos_mean = pos_mass / max(n_pos, 1)
        neg_mean = neg_mass / max(n_neg, 1)

        if use_contrastive_lift and n_neg > 0:
            # Contrastive attribution highlights witems specifically elevated on activating entities;
            # combine with raw positive rollout mass so co-referenced tokens that also appear
            # in hard negatives (at lower attention weight) remain cleanly selected.
            scores = pos_mean - 0.5 * neg_mean
        else:
            scores = pos_mean

        # Exclude <PAD> token at index 0
        scores[0] = -1e9

        top_indices = np.argsort(scores)[::-1]
        best_score = float(scores[top_indices[0]]) if len(top_indices) > 0 else 0.0
        cutoff = max(min_abs_score, min_share_of_top * best_score)

        selected_witems: List[str] = []
        selected_scores: Dict[str, float] = {}
        for idx in top_indices[:max_conjuncts]:
            sc = float(scores[idx])
            if sc < cutoff or sc <= 0.0:
                break
            wname = vocab[int(idx)]
            selected_witems.append(wname)
            selected_scores[wname] = round(sc, 4)

        rule_str = " AND ".join(selected_witems) if selected_witems else "<EMPTY>"
        rules.append(
            ExtractedRule(
                slot_index=k,
                witems=selected_witems,
                witem_scores=selected_scores,
                coverage=coverage,
                mean_membership=mean_s,
                rule_string=rule_str,
            )
        )
    return rules
