# RelSQ: Relational Subgroup Discovery via Schema-Masked Transformers & GNNs over Atomic Witems

**[Interactive Website & Tutorial](https://samwalrus.github.io/transformer_propositionalization/)** &middot; **[Paper (PDF)](paper/main.pdf)** &middot; **[Bioinformatics Spin-Out (`gocam-sd`)](https://samwalrus.github.io/gocam-sd/)**

**Author:** Samuel R. Neaves (Cardiff University — ORCID [0000-0002-4064-3794](https://orcid.org/0000-0002-4064-3794))

> **Interactive Companion:** Explore the live binding-problem animation, WRAcc ceiling lab, interactive benchmark charts, and Prolog rule inspector at **[samwalrus.github.io/transformer_propositionalization](https://samwalrus.github.io/transformer_propositionalization/)**.
>
> **Looking for the standalone Bioinformatics / GO-CAM project?**  
> The functional-genomics spin-out (**7-table human GO-CAM relational subgroup discovery, Within-Pathway Causal Refinement, GSEA, Flat-GO SEGS, STRING v12.0 `INTERACT`, and deterministic Logical English**) has its own lightweight, zero-PyTorch repository ([`samwalrus/gocam-sd`](https://github.com/samwalrus/gocam-sd)) and interactive site ([`samwalrus.github.io/gocam-sd`](https://samwalrus.github.io/gocam-sd/)) (also mirrored under `gocam_sd/` here).

---

## Overview

This repository investigates bridging **symbolic relational propositionalization** (Wordification, RSD, Metagol-style dyadic composition) with **differentiable relational encoders** (**RelSQ-Transformer**, **RelSQ-GNN**, and **Row-Entity GNN**) to discover **executable, variable-bound Prolog subgroup rules** directly from multi-table relational databases without pre-materializing exponentially large compound feature tables.

Key components implemented and audited in this repository:
- **Atomic Entity-Indexed Witem Serialization (`src/sqrt_sd/data/witemizer.py`):** Converts any multi-table relational database (`schema.json` + `tables/*.csv`) into permutation-invariant atomic tokens `(table, column, value)` with typed relational edge matrices (`same_entity`, `fk_parent_to_child`, `fk_child_to_parent`, `same_table`).
- **Three Neural Relational Encoders with Executable Rule Extraction:**
  - `transformer` (**RelSQ-Transformer**, `src/sqrt_sd/models/sqrt.py`): Schema-masked self-attention over atomic witems with sparse Entmax/Sparsemax subgroup-query pooling and attention-rollout rule extraction.
  - `rgcn` (**RelSQ-GNN**, `src/sqrt_sd/models/relsq_gnn.py`): Sum-aggregating R-GCN over sparse relational graphs with leave-one-out token occlusion and validation-pruned Prolog/conditional-aggregate extraction.
  - `row_gnn` (**Row-Entity GNN**, `src/sqrt_sd/models/row_entity_gnn.py`): Row-level entity-hub GNN with hierarchical occlusion designed to resist wide-row attribute dilution across deep foreign-key chains.
- **Full Benchmark & Baseline Suite:** Synthetic multi-hop co-reference & parity benchmarks (3- and 4-table chains), variable-cardinality conditional aggregates, classic relational datasets (`Trains`, `Mutagenesis-188/42`, `Carcinogenesis`, `IMDb`, `Zendo2`, `RelBench rel-f1`), and parity comparisons against `Cross-k -> DSSD`, `SSD++`, `RELAGGS`, `TreeLiker`, `PropStar`, `Popper`, `Metagol`, `PyG R-GCN`, `NLM`, and `Syflow`.
- **Papers (`paper/`):** Both the focused 15-page conference manuscript (`paper/conference_paper.tex`) and the extended 65-page technical monograph (`paper/main.tex`), reporting soft-network vs. hard-rule test WRAcc, coverage, fidelity, and honest failure boundaries (including untrained/univariate extractor controls and regimes where classical propositionalization beats neural rule extraction).

---

## Installation

```bash
git clone https://github.com/samwalrus/transformer_propositionalization.git
cd transformer_propositionalization

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[train,baselines,dev]"
```

PyTorch automatically uses `cuda`, Apple Silicon `mps`, or `cpu` (pass `--device cpu` to force CPU for small datasets).

---

## Quick Start: Run on Your Own Multi-Table CSV Data

### 1. Prepare Your Dataset Directory
Organize your relational tables as standard CSVs plus a single `schema.json` declaring primary keys, feature columns, foreign keys, and your binary target column (`0` / `1`):

```text
my_dataset/
├── schema.json
└── tables/
    ├── patients.csv       # Target table (must include primary_key + binary target_column)
    └── lab_visits.csv     # Child table(s) linked via foreign_keys
```

Example `schema.json` (included in `examples/toy_relational/schema.json`):

```json
{
  "name": "toy_clinical_coref",
  "task_type": "classification",
  "target_table": "patients",
  "target_column": "adverse_event",
  "tables": {
    "patients": {
      "name": "patients",
      "primary_key": "patient_id",
      "feature_columns": ["age_group"]
    },
    "lab_visits": {
      "name": "lab_visits",
      "primary_key": "visit_id",
      "feature_columns": ["test_type", "result_level", "ward"]
    }
  },
  "foreign_keys": [
    {
      "child_table": "lab_visits",
      "child_col": "patient_id",
      "parent_table": "patients",
      "parent_col": "patient_id",
      "relation_name": "has_visit"
    }
  ]
}
```

> **Note on numeric columns:** Categorical / discretized columns work best for crisp existential Prolog clauses. For continuous numeric features, either pre-bin into quantiles (`low` / `medium` / `high`) or use `--encoder rgcn --pooling hybrid` to enable conditional aggregate extraction.

### 2. Train & Extract Executable Prolog Rules

Run the plug-and-play CLI (`scripts/run_custom_dataset.py`) on the included 2-table clinical co-reference example (`examples/toy_relational/`, where the planted rule is `exists V: lab_visits(X, V) ^ test_type(V, troponin) ^ result_level(V, high)`):

```bash
# Schema-Masked Relational Transformer (RelSQ-Transformer):
python scripts/run_custom_dataset.py \
  --data-dir examples/toy_relational \
  --encoder transformer \
  --layers 2 \
  --epochs 50 \
  --output-rules discovered_rules.pl

# Sum-Aggregating R-GCN (RelSQ-GNN):
python scripts/run_custom_dataset.py \
  --data-dir examples/toy_relational \
  --encoder rgcn \
  --layers 2 \
  --epochs 50

# Row-Entity GNN (recommended for wide tables or 3-4 table chains):
python scripts/run_custom_dataset.py \
  --data-dir examples/toy_relational \
  --encoder row_gnn \
  --layers 2 \
  --epochs 35
```

Example output on `examples/toy_relational`:
```text
=== Discovered Subgroup & Held-Out Evaluation ===
  Encoder:             row_gnn
  Soft Test WRAcc:     +0.2148
  Hard Rule WRAcc:     +0.2148
  Hard Rule Coverage:  31.2%
  Rule-to-Net Fidelity:100.0%
  Executable Prolog:
    subgroup_1(X) :- has_lab_visits(X, L1), lab_visits_test_type(L1, troponin), lab_visits_result_level(L1, high).
```

### 3. Python API Usage

```python
from sqrt_sd.data.schema import RelationalDataset
from sqrt_sd.data.witemizer import serialize_relational_dataset
from sqrt_sd.models.sqrt import SQRTConfig
from sqrt_sd.train import TrainConfig, train_and_evaluate_sqrt
import numpy as np

dataset = RelationalDataset.load("examples/toy_relational")
ser = serialize_relational_dataset(dataset)

# Stratified train / val / test indices
n = len(ser.y)
train_idx, val_idx, test_idx = np.arange(0, 192), np.arange(192, 240), np.arange(240, n)

res = train_and_evaluate_sqrt(
    dataset=ser,
    model_cfg=SQRTConfig(
        vocab_size=len(ser.vocab),
        num_tables=len(ser.table_vocab),
        d_model=64,
        n_layers=2,
        pooling_attn="entmax15",
        strict_schema_mask=True,
    ),
    train_cfg=TrainConfig(epochs=50, device="cpu", seed=42),
    train_idx=train_idx,
    val_idx=val_idx,
    test_idx=test_idx,
)
print("Hard-rule test WRAcc:", res["metrics"]["test_hard_rule_wracc"])
print("Extracted clause:", res["metrics"]["extracted_clause"])
```

---

## Reproducing Paper Benchmarks & Tests

```bash
# Run unit tests (including Sparsemax/Entmax gradchecks & relational extraction tests)
pytest -q tests/test_sqrt_model.py

# Generate synthetic multi-hop co-reference & aggregate benchmarks
PYTHONPATH=src python scripts/generate_synthetic.py --output-dir data/generated --seed 42

# Download & prepare classic relational benchmarks
python scripts/prepare_classic.py --raw-dir data/raw/classic --output-dir data/classic

# Compile the 15-page conference paper or 65-page monograph
(cd paper && pdflatex conference_paper.tex && bibtex conference_paper && pdflatex conference_paper.tex && pdflatex conference_paper.tex)
```

---

## Practical Guidance (Honest Empirical Findings)

From our controlled benchmarks across synthetic parity chains, conditional aggregates, and 12 real relational databases:
- **Always score the extracted hard Prolog rule separately from the soft neural network** on held-out test data (soft predictions optimize cost-sensitive classification and can sit near the classifier ceiling even when extracted rules are weak).
- **Use fast symbolic propositionalization first (`Cross-k -> DSSD`, `RELAGGS`, `SSD++`)** on standard 1–2 hop relational datasets — it is 50–300× faster and matches or beats neural extractors on most classic benchmarks.
- **Reach for `row_gnn` / `rgcn` / `transformer`** when compound propositionalization hits combinatorial explosion on deep multi-table joins or when you want differentiable language-bias priors directly inside training.

## Repository Structure

```text
transformer_propositionalization/
├── src/sqrt_sd/          # Core library (schema, witemizer, RelSQ-Transformer, RelSQ-GNN, Row-Entity GNN, extractors, baselines)
├── scripts/              # Custom-data CLI (`run_custom_dataset.py`) + benchmark & plotting scripts
├── examples/             # Self-contained 2-table clinical CSV example (`toy_relational/`)
├── tests/                # Unit & property tests
├── paper/                # Conference paper (`conference_paper.tex`) & monograph (`main.tex`)
├── configs/              # Optional Slurm HPC scripts
└── gocam_sd/             # Bioinformatics GO-CAM spin-out (also packaged standalone as `gocam-sd`)
```
