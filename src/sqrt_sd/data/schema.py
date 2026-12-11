"""Canonical multi-table relational dataset schema and I/O."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass(frozen=True)
class ForeignKey:
    """Directed foreign-key relationship from child_table.child_col -> parent_table.parent_col."""

    child_table: str
    child_col: str
    parent_table: str
    parent_col: str
    relation_name: str = ""


@dataclass
class TableSpec:
    """Metadata describing a single relational table."""

    name: str
    primary_key: str
    feature_columns: List[str] = field(default_factory=list)
    cost_column: Optional[str] = None


@dataclass
class DatasetSchema:
    """Schema, language-bias priors, and ground-truth metadata for a relational dataset."""

    name: str
    task_type: str  # "classification" | "regression" | "emm_slope"
    target_table: str
    target_column: str
    tables: Dict[str, TableSpec]
    foreign_keys: List[ForeignKey] = field(default_factory=list)
    subgroup_column: Optional[str] = None
    nuisance_columns: List[str] = field(default_factory=list)
    treatment_column: Optional[str] = None
    feature_costs: Dict[str, float] = field(default_factory=dict)
    ground_truth: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "task_type": self.task_type,
            "target_table": self.target_table,
            "target_column": self.target_column,
            "subgroup_column": self.subgroup_column,
            "nuisance_columns": list(self.nuisance_columns),
            "treatment_column": self.treatment_column,
            "tables": {name: asdict(spec) for name, spec in self.tables.items()},
            "foreign_keys": [asdict(fk) for fk in self.foreign_keys],
            "feature_costs": dict(self.feature_costs),
            "ground_truth": self.ground_truth,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "DatasetSchema":
        tables = {
            name: TableSpec(**spec_dict)
            for name, spec_dict in raw["tables"].items()
        }
        foreign_keys = [ForeignKey(**fk_dict) for fk_dict in raw.get("foreign_keys", [])]
        return cls(
            name=raw["name"],
            task_type=raw["task_type"],
            target_table=raw["target_table"],
            target_column=raw["target_column"],
            tables=tables,
            foreign_keys=foreign_keys,
            subgroup_column=raw.get("subgroup_column"),
            nuisance_columns=list(raw.get("nuisance_columns", [])),
            treatment_column=raw.get("treatment_column"),
            feature_costs=dict(raw.get("feature_costs", {})),
            ground_truth=dict(raw.get("ground_truth", {})),
        )

    def get_witem_cost(self, table_name: str, column: str, witem: str) -> float:
        """Resolve scientific language-bias cost c_i for an atomic witem."""
        if witem in self.feature_costs:
            return float(self.feature_costs[witem])
        col_key = f"{table_name}.{column}"
        if col_key in self.feature_costs:
            return float(self.feature_costs[col_key])
        if table_name in self.feature_costs:
            return float(self.feature_costs[table_name])
        return 1.0


@dataclass
class RelationalDataset:
    """In-memory multi-table relational dataset with canonical CSV + JSON serialization."""

    schema: DatasetSchema
    tables: Dict[str, pd.DataFrame]

    def validate(self) -> None:
        """Validate schema consistency against the stored DataFrames."""
        if self.schema.target_table not in self.tables:
            raise ValueError(f"Missing target table: {self.schema.target_table}")
        for name, spec in self.schema.tables.items():
            if name not in self.tables:
                raise ValueError(f"Missing table defined in schema: {name}")
            df = self.tables[name]
            if spec.primary_key not in df.columns:
                raise ValueError(f"Table '{name}' missing primary key '{spec.primary_key}'")
            for col in spec.feature_columns:
                if col not in df.columns:
                    raise ValueError(f"Table '{name}' missing feature column '{col}'")
        target_df = self.tables[self.schema.target_table]
        if self.schema.target_column not in target_df.columns:
            raise ValueError(
                f"Target table '{self.schema.target_table}' missing target column '{self.schema.target_column}'"
            )
        for col in self.schema.nuisance_columns:
            if col not in target_df.columns:
                raise ValueError(f"Target table missing nuisance column '{col}'")
        if self.schema.treatment_column and self.schema.treatment_column not in target_df.columns:
            raise ValueError(f"Target table missing treatment column '{self.schema.treatment_column}'")
        if self.schema.subgroup_column and self.schema.subgroup_column not in target_df.columns:
            raise ValueError(f"Target table missing subgroup column '{self.schema.subgroup_column}'")
        for fk in self.schema.foreign_keys:
            if fk.child_table not in self.tables or fk.parent_table not in self.tables:
                raise ValueError(f"Foreign key references unknown table: {fk}")
            if fk.child_col not in self.tables[fk.child_table].columns:
                raise ValueError(f"Foreign key child_col missing: {fk}")
            if fk.parent_col not in self.tables[fk.parent_table].columns:
                raise ValueError(f"Foreign key parent_col missing: {fk}")

    def save(self, output_dir: Path | str) -> Path:
        """Save dataset to `<output_dir>/schema.json` and `<output_dir>/tables/*.csv`."""
        self.validate()
        root = Path(output_dir)
        tables_dir = root / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        with (root / "schema.json").open("w", encoding="utf-8") as fh:
            json.dump(self.schema.to_dict(), fh, indent=2, sort_keys=True)
        for name, df in self.tables.items():
            df.to_csv(tables_dir / f"{name}.csv", index=False)
        return root

    @classmethod
    def load(cls, dataset_dir: Path | str) -> "RelationalDataset":
        """Load dataset from `<dataset_dir>/schema.json` and `<dataset_dir>/tables/*.csv`."""
        root = Path(dataset_dir)
        with (root / "schema.json").open("r", encoding="utf-8") as fh:
            schema = DatasetSchema.from_dict(json.load(fh))
        tables: Dict[str, pd.DataFrame] = {}
        for name in schema.tables:
            tables[name] = pd.read_csv(root / "tables" / f"{name}.csv")
        dataset = cls(schema=schema, tables=tables)
        dataset.validate()
        return dataset
