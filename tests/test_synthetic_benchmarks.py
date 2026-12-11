"""Unit and structural integrity tests for relational schema, witemizer, and synthetic benchmarks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.synthetic import (
    generate_actionable_vs_passenger,
    generate_coreference_benchmark,
    generate_crosscutting_zoo,
    generate_perturbation_emm,
)
from sqrt_sd.data.witemizer import (
    EDGE_FK_CHILD_TO_PARENT,
    EDGE_FK_PARENT_TO_CHILD,
    EDGE_SAME_ENTITY,
    EDGE_SELF,
    SerializedDataset,
    serialize_relational_dataset,
    wordification_feature_matrix,
)
from sqrt_sd.metrics.subgroup import (
    auroc,
    emm_slope_summary,
    jaccard_index,
    normalized_mutual_info,
    rule_recovery_f1,
    wracc,
)


class TestRelationalPipeline(unittest.TestCase):
    def test_save_load_roundtrip_and_serialization(self) -> None:
        ds = generate_coreference_benchmark(depth=2, n_entities=120, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            ds_path = Path(tmp) / "coref_d2"
            ds.save(ds_path)
            loaded = RelationalDataset.load(ds_path)
            self.assertEqual(loaded.schema.name, "coreference_d2")
            self.assertEqual(set(loaded.tables.keys()), {"target", "relatives", "workplaces"})

            ser = serialize_relational_dataset(loaded, max_hops=3)
            ser_path = ds_path / "serialized"
            ser.save(ser_path)
            ser_loaded = SerializedDataset.load(ser_path)

            self.assertEqual(ser_loaded.token_ids.shape, ser.token_ids.shape)
            np.testing.assert_array_equal(ser_loaded.edge_matrix, ser.edge_matrix)
            np.testing.assert_array_equal(ser_loaded.y, ser.y)

            # Check that edge matrix contains self, same-entity, and directional FK edges
            edges_0 = ser_loaded.edge_matrix[0, : ser_loaded.lengths[0], : ser_loaded.lengths[0]]
            self.assertTrue(np.all(np.diag(edges_0) == EDGE_SELF))
            self.assertIn(EDGE_SAME_ENTITY, edges_0)
            self.assertIn(EDGE_FK_PARENT_TO_CHILD, edges_0)
            self.assertIn(EDGE_FK_CHILD_TO_PARENT, edges_0)

    def test_coreference_exact_unigram_distribution_match(self) -> None:
        """Positives and hard negatives must contain the exact same counts of target witems."""
        for depth in (1, 2, 3):
            ds = generate_coreference_benchmark(depth=depth, n_entities=200, seed=11 + depth)
            ser = serialize_relational_dataset(ds, max_hops=3)
            X = ser.to_unigram_count_matrix().toarray()
            vocab_no_pad = ser.vocab[1:]
            for true_witem in ds.schema.ground_truth["true_witems"]:
                col_idx = vocab_no_pad.index(true_witem)
                # Every single positive AND every single hard negative has count == 1!
                self.assertTrue(
                    np.all(X[:, col_idx] == 1.0),
                    f"Depth {depth} witem {true_witem} did not appear exactly once per entity",
                )

    def test_wordification_combinatorial_growth(self) -> None:
        ds = generate_coreference_benchmark(depth=1, n_entities=150, n_distractor_attrs=8, seed=3)
        _, v1 = wordification_feature_matrix(ds, word_att_length=1)
        _, v2 = wordification_feature_matrix(ds, word_att_length=2)
        self.assertGreater(len(v2), len(v1) * 5)

    def test_crosscutting_independence_and_nuisance_dominance(self) -> None:
        ds = generate_crosscutting_zoo(n_entities=800, seed=5)
        df = ds.tables["elephants"]
        s_star = df["is_subgroup"].to_numpy(dtype=bool)
        for col in ds.schema.nuisance_columns:
            self.assertLess(normalized_mutual_info(s_star.astype(int), df[col].to_numpy()), 0.01)

    def test_actionable_costs_serialized_correctly(self) -> None:
        ds = generate_actionable_vs_passenger(regime="aligned", n_entities=100, seed=9)
        ser = serialize_relational_dataset(ds, max_hops=2)
        vocab_idx = {w: i for i, w in enumerate(ser.vocab)}
        act_id = vocab_idx["molecular_events__marker__TF_driver_A"]
        pass_id = vocab_idx["molecular_events__marker__PASSENGER_0"]

        act_costs = ser.token_costs[ser.token_ids == act_id]
        pass_costs = ser.token_costs[ser.token_ids == pass_id]
        self.assertAlmostEqual(float(act_costs.mean()), 0.2, places=5)
        self.assertAlmostEqual(float(pass_costs.mean()), 2.0, places=5)

    def test_perturbation_emm_slope_and_mean(self) -> None:
        ds = generate_perturbation_emm(n_entities=1000, seed=13)
        df = ds.tables["cells"]
        summary = emm_slope_summary(
            y=df["y"].to_numpy(),
            treatment=df["treatment"].to_numpy(),
            subgroup_mask=df["is_subgroup"].to_numpy(dtype=bool),
            nuisance=df["donor_batch"].to_numpy(),
        )
        self.assertLess(abs(summary["mean_diff"]), 0.2)
        self.assertGreater(summary["slope_diff"], 1.6)

    def test_metrics_basic_properties(self) -> None:
        y = np.array([1, 1, 0, 0])
        self.assertAlmostEqual(wracc(y, np.array([1, 1, 0, 0])), 0.25)
        self.assertAlmostEqual(auroc(y, np.array([0.9, 0.8, 0.2, 0.1])), 1.0)
        self.assertAlmostEqual(jaccard_index(np.array([1, 1, 0]), np.array([1, 0, 0])), 0.5)
        f1 = rule_recovery_f1(["a", "b"], ["a", "b", "c"])
        self.assertAlmostEqual(f1["precision"], 1.0)
        self.assertAlmostEqual(f1["recall"], 2.0 / 3.0)


if __name__ == "__main__":
    unittest.main()
