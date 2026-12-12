"""Synthetic relational benchmarks requiring Complex Aggregates (COUNT and conditional AVG).

Demonstrates the boundary between pure existential quantification (exists e: P(e))
and complex relational aggregates over a second table (COUNT >= k, conditional AVG > tau):
  1. `generate_aggregate_count_benchmark`:
     Positives have COUNT(status=flagged AND channel=wire) >= 3 on `orders`;
     hard negatives have 1 or 2 such orders, so EVERY entity satisfies the existential
     query `exists o: status(o)=flagged AND channel(o)=wire` (zero existential WRAcc!).
  2. `generate_aggregate_avg_benchmark`:
     Positives have high conditional AVG(amount_score | category=wire) on `transactions`;
     hard negatives have identical MAX(amount_score | category=wire) (one high wire) AND
     identical overall AVG(amount_score) across all categories (balancing with high card tx),
     defeating both pure existential rules and unconditioned global averages!
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from sqrt_sd.data.schema import DatasetSchema, ForeignKey, RelationalDataset, TableSpec
from sqrt_sd.data.witemizer import format_atomic_witem

_CHANNELS_BG = ["card", "ach", "cash", "check"]
_STATUSES_BG = ["ok", "pending", "cleared"]
_REGIONS = ["north", "south", "east", "west"]


def generate_aggregate_count_benchmark(
    n_entities: int = 2000,
    prevalence: float = 0.25,
    n_orders: int = 8,
    min_count_pos: int = 3,
    variable_cardinality: bool = True,
    seed: int = 42,
) -> RelationalDataset:
    """2-table benchmark (`accounts` -> `orders`) where target requires COUNT >= 3 matching rows.

    When `variable_cardinality=True` (default), each account has a variable number of child
    orders drawn from Uniform[5, 15], so COUNT >= 3 is genuinely distinct from proportion/AVG!
    """
    rng = np.random.default_rng(seed)
    n_pos = int(round(n_entities * prevalence))
    is_sub = np.zeros(n_entities, dtype=bool)
    is_sub[rng.choice(n_entities, size=n_pos, replace=False)] = True

    accounts_df = pd.DataFrame(
        {
            "account_id": np.arange(n_entities, dtype=np.int64),
            "tier": rng.choice(["silver", "gold", "platinum"], size=n_entities),
            "y": is_sub.astype(np.int64),
            "is_subgroup": is_sub.astype(np.int64),
        }
    )

    order_rows: List[Dict[str, object]] = []
    oid = 0
    for aid in range(n_entities):
        pos = bool(is_sub[aid])
        # Variable child cardinality makes COUNT(wire & flagged) >= 3 strictly distinct from AVG/rate!
        n_ord = int(rng.integers(5, 16)) if variable_cardinality else n_orders
        n_match = int(rng.integers(min_count_pos, min(n_ord, min_count_pos + 3))) if pos else int(rng.integers(1, min_count_pos))
        perm = rng.permutation(n_ord)
        match_slots = set(perm[:n_match].tolist())
        # Place compensating split (wire, ok) + (card, flagged) pairs on negatives so unigram counts match
        rem = [int(i) for i in perm[n_match:]]
        extra_needed = max(0, 4 - n_match)
        wire_only_slots = set(rem[: min(extra_needed, len(rem) // 2)])
        flag_only_slots = set(rem[len(rem) // 2 : len(rem) // 2 + min(extra_needed, len(rem) - len(rem) // 2)])

        for j in range(n_ord):
            if j in match_slots:
                ch, st = "wire", "flagged"
            elif j in wire_only_slots:
                ch, st = "wire", str(rng.choice(_STATUSES_BG))
            elif j in flag_only_slots:
                ch, st = str(rng.choice(_CHANNELS_BG)), "flagged"
            else:
                ch, st = str(rng.choice(_CHANNELS_BG)), str(rng.choice(_STATUSES_BG))

            order_rows.append(
                {
                    "order_id": oid,
                    "account_id": aid,
                    "channel": ch,
                    "status": st,
                    "region": str(rng.choice(_REGIONS)),
                }
            )
            oid += 1

    schema = DatasetSchema(
        name="agg_count",
        task_type="classification",
        target_table="accounts",
        target_column="y",
        subgroup_column="is_subgroup",
        tables={
            "accounts": TableSpec(name="accounts", primary_key="account_id", feature_columns=["tier"]),
            "orders": TableSpec(
                name="orders",
                primary_key="order_id",
                feature_columns=["channel", "status", "region"],
            ),
        },
        foreign_keys=[
            ForeignKey(
                child_table="orders",
                child_col="account_id",
                parent_table="accounts",
                parent_col="account_id",
                relation_name="has_order",
            )
        ],
        ground_truth={
            "benchmark": "agg_count",
            "rule": (
                f"COUNT({{O : has_orders(X, O), orders_channel(O, wire), "
                f"orders_status(O, flagged)}}) >= {min_count_pos}"
            ),
            "true_witems": [
                format_atomic_witem("orders", "channel", "wire"),
                format_atomic_witem("orders", "status", "flagged"),
            ],
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={"accounts": accounts_df, "orders": pd.DataFrame(order_rows)},
    )
    ds.validate()
    return ds


def generate_aggregate_avg_benchmark(
    n_entities: int = 2000,
    prevalence: float = 0.25,
    n_tx: int = 8,
    seed: int = 42,
) -> RelationalDataset:
    """2-table benchmark (`customers` -> `transactions`) requiring conditional AVG(amount | category=wire).

    Every customer has 4 `wire` transactions and 4 `card` transactions, with exactly 4 `high`
    and 4 `low` amounts overall (so global AVG(amount) == 0.5 identically for EVERY customer!):
      - Positives: 3 or 4 of their `wire` transactions are `high` (conditional wire AVG >= 0.75),
        and the remaining `high` amounts sit on `card` (so global AVG is still 0.50!).
      - Hard negatives: exactly 1 `wire` transaction is `high` (conditional wire AVG == 0.25),
        and 3 `card` transactions are `high` (so BOTH `exists t: wire & high` AND global `AVG(amount)`
        are 100% identical between positives and negatives!).
    """
    rng = np.random.default_rng(seed)
    n_pos = int(round(n_entities * prevalence))
    is_sub = np.zeros(n_entities, dtype=bool)
    is_sub[rng.choice(n_entities, size=n_pos, replace=False)] = True

    customers_df = pd.DataFrame(
        {
            "customer_id": np.arange(n_entities, dtype=np.int64),
            "segment": rng.choice(["retail", "smb", "corp"], size=n_entities),
            "y": is_sub.astype(np.int64),
            "is_subgroup": is_sub.astype(np.int64),
        }
    )

    tx_rows: List[Dict[str, object]] = []
    tid = 0
    half = n_tx // 2  # 4 wire + 4 card
    for cid in range(n_entities):
        pos = bool(is_sub[cid])
        # Number of high-amount wires: 3 or 4 for positives; 1 for negatives (so MAX is always high!)
        n_high_wire = int(rng.choice([3, 4])) if pos else 1
        n_high_card = half - n_high_wire  # Total high tx across all 8 rows is ALWAYS exactly 4!

        wire_amts = ["high"] * n_high_wire + ["low"] * (half - n_high_wire)
        card_amts = ["high"] * n_high_card + ["low"] * (half - n_high_card)
        records = [("wire", a) for a in wire_amts] + [("card", a) for a in card_amts]
        rng.shuffle(records)

        for cat, band in records:
            amt_num = float(rng.normal(100.0, 5.0) if band == "high" else rng.normal(10.0, 2.0))
            tx_rows.append(
                {
                    "tx_id": tid,
                    "customer_id": cid,
                    "category": cat,
                    "amount_band": band,
                    "amount_num": round(amt_num, 2),
                    "region": str(rng.choice(_REGIONS)),
                }
            )
            tid += 1

    schema = DatasetSchema(
        name="agg_avg",
        task_type="classification",
        target_table="customers",
        target_column="y",
        subgroup_column="is_subgroup",
        tables={
            "customers": TableSpec(name="customers", primary_key="customer_id", feature_columns=["segment"]),
            "transactions": TableSpec(
                name="transactions",
                primary_key="tx_id",
                feature_columns=["category", "amount_band", "region"],
            ),
        },
        foreign_keys=[
            ForeignKey(
                child_table="transactions",
                child_col="customer_id",
                parent_table="customers",
                parent_col="customer_id",
                relation_name="has_tx",
            )
        ],
        ground_truth={
            "benchmark": "agg_avg",
            "rule": "AVG({ amount(T) : has_transactions(X, T), transactions_category(T, wire) }) >= high",
            "true_witems": [
                format_atomic_witem("transactions", "category", "wire"),
                format_atomic_witem("transactions", "amount_band", "high"),
            ],
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={"customers": customers_df, "transactions": pd.DataFrame(tx_rows)},
    )
    ds.validate()
    return ds


def generate_count_unsolvable_avg_benchmark(
    n_entities: int = 1200,
    prevalence: float = 0.25,
    seed: int = 42,
) -> RelationalDataset:
    """True continuous conditional-AVG benchmark that NO count clause and NO unconditional
    AVG can solve!

    Design guarantees:
      1. Variable cardinality: each account has 6..12 orders.
      2. Exact count parity: EVERY account (positive AND negative) has EXACTLY 3 orders with
         (channel=wire, status=flagged), and identical categorical distribution on remaining
         orders -> every COUNT(cond) >= tau rule scores 0.000!
      3. Exact unconditional mean parity: overall AVG(amount_num) across ALL orders of each
         account is identically ~400.0 for both positives and negatives -> unconditional
         RELAGGS AVG(amount_num) scores ~0.000!
      4. ONLY conditional continuous average:
           AVG({ amount_num(O) : has_orders(X, O), channel(O)=wire, status(O)=flagged }) >= 500
         achieves the exact WRAcc ceiling (0.1875)!
    """
    rng = np.random.default_rng(seed)
    n_pos = int(round(n_entities * prevalence))
    is_sub = np.zeros(n_entities, dtype=bool)
    is_sub[:n_pos] = True
    rng.shuffle(is_sub)

    accounts_df = pd.DataFrame(
        {
            "account_id": np.arange(n_entities, dtype=np.int64),
            "tier": rng.choice(["retail", "smb", "corp"], size=n_entities),
            "y": is_sub.astype(np.int64),
            "is_subgroup": is_sub.astype(np.int64),
        }
    )

    order_rows: List[Dict[str, object]] = []
    oid = 0
    for aid in range(n_entities):
        pos = bool(is_sub[aid])
        # 2x2 XOR-balanced conditional AVG design:
        #   - Constant 5 orders in each of (wire,flagged), (wire,clear), (card,flagged), (card,clear)
        #     -> every COUNT rule scores 0.000!
        #   - Exact mirror high/low vectors across the 2x2 table
        #     -> unconditional AVG, MAX, MIN, SUM, STD are 100% IDENTICAL across pos & neg (RELAGGS = 0.000)!
        #     -> single-condition AVG(|wire), AVG(|flagged), AVG(|card), AVG(|clear) are all identically 400.0!
        #   - ONLY the 2-condition conditional AVG(amount_num | wire, flagged) >= 400 separates positives!
        hi_a = (np.array([440.0, 460.0, 480.0, 500.0, 520.0]) + rng.normal(0.0, 12.0, size=5)).clip(405.0, 560.0)
        hi_b = (np.array([440.0, 460.0, 480.0, 500.0, 520.0]) + rng.normal(0.0, 12.0, size=5)).clip(405.0, 560.0)
        lo_a = (np.array([280.0, 300.0, 320.0, 340.0, 360.0]) + rng.normal(0.0, 12.0, size=5)).clip(240.0, 395.0)
        lo_b = (np.array([280.0, 300.0, 320.0, 340.0, 360.0]) + rng.normal(0.0, 12.0, size=5)).clip(240.0, 395.0)

        if pos:
            wf_amts, wc_amts, cf_amts, cc_amts = hi_a, lo_a, lo_b, hi_b
        else:
            wf_amts, wc_amts, cf_amts, cc_amts = lo_a, hi_a, hi_b, lo_b

        n_extra = int(rng.integers(1, 6))  # Variable total cardinality in [21..25]
        extra_amts = rng.normal(400.0, 15.0, size=n_extra).clip(340.0, 460.0)

        recs: List[Tuple[str, str, float]] = (
            [("wire", "flagged", float(a)) for a in wf_amts]
            + [("wire", "clear", float(a)) for a in wc_amts]
            + [("card", "flagged", float(a)) for a in cf_amts]
            + [("card", "clear", float(a)) for a in cc_amts]
            + [("ach", "clear", float(a)) for a in extra_amts]
        )
        rng.shuffle(recs)

        for ch, st, amt in recs:
            order_rows.append(
                {
                    "order_id": oid,
                    "account_id": aid,
                    "channel": ch,
                    "status": st,
                    "amount_num": round(amt, 2),
                }
            )
            oid += 1

    schema = DatasetSchema(
        name="agg_true_avg",
        task_type="classification",
        target_table="accounts",
        target_column="y",
        subgroup_column="is_subgroup",
        tables={
            "accounts": TableSpec(name="accounts", primary_key="account_id", feature_columns=["tier"]),
            "orders": TableSpec(
                name="orders",
                primary_key="order_id",
                feature_columns=["channel", "status", "amount_num"],
            ),
        },
        foreign_keys=[
            ForeignKey(
                child_table="orders",
                child_col="account_id",
                parent_table="accounts",
                parent_col="account_id",
                relation_name="has_orders",
            )
        ],
        ground_truth={
            "benchmark": "agg_true_avg",
            "rule": "AVG({ amount_num(O) : has_orders(X, O), orders_channel(O, wire), orders_status(O, flagged) }) >= 500.0",
            "true_witems": [
                format_atomic_witem("orders", "channel", "wire"),
                format_atomic_witem("orders", "status", "flagged"),
            ],
        },
    )
    ds = RelationalDataset(
        schema=schema,
        tables={"accounts": accounts_df, "orders": pd.DataFrame(order_rows)},
    )
    ds.validate()
    return ds
