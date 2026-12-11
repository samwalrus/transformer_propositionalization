# SQRT: Sparse Subgroup-Query Relational Transformer

**Soft Predicate Invention: Relational Subgroup Discovery via Sparse Attention over Atomic Witems**

Targeting ECML PKDD 2027 (Research Track).

## Overview

This repository implements the data generators, relational witem serializer, baselines, and PyTorch model for **SQRT**, bridging:

- **Wordification & Propositionalization** (Perovšek et al., 2015; Lavrač et al., 2020)
- **Relational Subgroup Discovery (RSD)** & **Exceptional Model Mining (EMM)**
- **Dyadic Predicate Invention** (Metagol's Chain metarule and $2^L$ relational composition)
- **Differentiable Scientific Language Bias** (nuisance-orthogonal EMM + soft cost-weighted sparsity)

## Repository Layout

```text
transformer_propositionalization/
├── src/sqrt_sd/
│   ├── data/
│   │   ├── schema.py            # Canonical multi-table relational dataset representation
│   │   ├── witemizer.py         # Atomic entity-indexed witems + R_ij edge bias + Wordification
│   │   ├── classic/
│   │   │   ├── preprocessing.py # RDM CSV parser, MySQL dump parser, quantile discretizer
│   │   │   └── loaders.py       # Trains, Mutagenesis 188, Mutagenesis 42, Carcinogenesis (PTE)
│   │   └── synthetic/
│   │       ├── coreference.py   # Sim 3: Co-reference binding ("mother who is a doctor", d=1..3)
│   │       ├── crosscutting.py  # Sim 1: Cross-cutting zoo (nuisance-orthogonal subgroup)
│   │       ├── actionable.py    # Sim 2: Actionable vs. passenger (Regime A aligned & B surprise)
│   │       └── perturbation.py  # Sim 4: Perturbation EMM (zero mean shift, causal slope shift)
│   └── metrics/
│       └── subgroup.py          # WRAcc, AUROC, NMI, Jaccard, Rule F1, leakage checks
├── scripts/
│   ├── generate_synthetic.py    # Generate all synthetic benchmark datasets + serialized caches
│   ├── prepare_classic.py       # Download, convert & serialize classic ILP/relational datasets
│   └── verify_benchmarks.py     # Falsifiable guardrail & zero-marginal-leakage verification
├── tests/                       # Unit & statistical property tests
├── configs/                     # Experiment & Falcon HPC Slurm configs (upcoming)
├── data/                        # Generated & downloaded datasets (gitignored)
└── paper/                       # Manuscript drafts & figures (upcoming)
```

## Quick Start

Generate all four synthetic benchmarks (saved as clean multi-table CSVs + `schema.json` + serialized entity-indexed witem caches under `data/generated/`):

```bash
PYTHONPATH=src python3 scripts/generate_synthetic.py --output-dir data/generated --seed 42
```

Run the guardrail and statistical leakage verification suite:

```bash
PYTHONPATH=src python3 scripts/verify_benchmarks.py --data-dir data/generated
```

Download, convert, and serialize the classic relational benchmarks (`trains`, `mutagenesis_188`, `mutagenesis_42`, `carcinogenesis`) into `data/classic/`:

```bash
PYTHONPATH=src python3 scripts/prepare_classic.py --raw-dir data/raw/classic --output-dir data/classic
```

Run unit tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Recommended Python Environment (for PyTorch training & Falcon HPC)

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[train,dev]"
```
