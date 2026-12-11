"""Unit tests for classic relational dataset parsers, discretizer, and serialized graphs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sqrt_sd.data.classic.preprocessing import (
    discretize_numeric_columns,
    parse_mysql_dump,
    read_rdm_csv,
)
from sqrt_sd.data.witemizer import (
    EDGE_FK_CHILD_TO_PARENT,
    EDGE_FK_PARENT_TO_CHILD,
    EDGE_SAME_ENTITY,
    EDGE_SELF,
    SerializedDataset,
)


class TestClassicPreprocessing(unittest.TestCase):
    def test_read_rdm_csv(self) -> None:
        sample = (
            "id,direction\n"
            "integer,varchar\n"
            "primary key,\n"
            "1,east\n"
            "2,west\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "trains.csv"
            p.write_text(sample, encoding="utf-8")
            df = read_rdm_csv(p)
        self.assertEqual(list(df.columns), ["id", "direction"])
        self.assertEqual(len(df), 2)
        self.assertEqual(df["direction"].tolist(), ["east", "west"])

    def test_parse_mysql_dump(self) -> None:
        sql = """
        CREATE TABLE `canc` (
          `drug_id` char(10) NOT NULL,
          `class` char(2) DEFAULT NULL,
          PRIMARY KEY (`drug_id`)
        ) ENGINE=InnoDB;
        INSERT INTO `canc` VALUES ('d1','1'),('d2','0'),('d3',NULL);
        """
        parsed = parse_mysql_dump(sql)
        self.assertIn("canc", parsed)
        df = parsed["canc"]
        self.assertEqual(list(df.columns), ["drug_id", "class"])
        self.assertEqual(len(df), 3)
        self.assertEqual(df["drug_id"].tolist(), ["d1", "d2", "d3"])
        self.assertTrue(pd.isna(df["class"].iloc[2]))

    def test_discretize_numeric_columns(self) -> None:
        df = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], "const": [1.0] * 8})
        out, bin_cols, edges = discretize_numeric_columns(df, ["x", "const"], n_bins=4)
        self.assertEqual(bin_cols, ["x_bin", "const_bin"])
        self.assertEqual(set(out["x_bin"]), {"q0", "q1", "q2", "q3"})
        self.assertEqual(set(out["const_bin"]), {"q0"})
        self.assertEqual(len(edges["x"]), 5)


class TestPreparedClassicDatasets(unittest.TestCase):
    """Validates serialized classic datasets when present under `data/classic`."""

    CLASSIC_ROOT = Path("data/classic")

    def test_serialized_classic_graphs_integrity(self) -> None:
        if not self.CLASSIC_ROOT.exists():
            self.skipTest("data/classic not yet generated locally")

        expected_counts = {
            "trains": 20,
            "mutagenesis_188": 188,
            "mutagenesis_42": 42,
            "carcinogenesis": 329,
            "imdb_top": 166,
            "zendo2_noisy": 200,
            "breast_cancer": 569,
            "tic_tac_toe": 958,
            "mushroom": 8124,
        }
        multi_table = {"mutagenesis_188", "mutagenesis_42", "carcinogenesis", "imdb_top", "zendo2_noisy"}
        for name, expected_n in expected_counts.items():
            ser_dir = self.CLASSIC_ROOT / name / "serialized"
            if not ser_dir.exists():
                continue
            ser = SerializedDataset.load(ser_dir)
            self.assertEqual(len(ser.y), expected_n, f"{name} entity count mismatch")
            self.assertEqual(set(np.unique(ser.y).tolist()), {0, 1}, f"{name} y must be binary")

            # Check first non-empty entity has self + same_entity edges; multi-table datasets have FK edges
            m0 = int(ser.lengths[0])
            self.assertGreater(m0, 0)
            e0 = ser.edge_matrix[0, :m0, :m0]
            self.assertTrue(np.all(np.diag(e0) == EDGE_SELF))
            self.assertIn(EDGE_SAME_ENTITY, e0)
            if name in multi_table:
                self.assertIn(EDGE_FK_PARENT_TO_CHILD, e0)
                self.assertIn(EDGE_FK_CHILD_TO_PARENT, e0)

    def test_load_breast_cancer_loader(self) -> None:
        from sqrt_sd.data.classic.extra_loaders import load_breast_cancer

        ds = load_breast_cancer()
        self.assertEqual(len(ds.tables["patients"]), 569)
        self.assertEqual(ds.schema.target_table, "patients")
        self.assertEqual(ds.schema.target_column, "y")


if __name__ == "__main__":
    unittest.main()
