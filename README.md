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
│   │   │   ├── loaders.py       # Trains, Mutagenesis 188/42, Carcinogenesis (PTE)
│   │   │   └── extra_loaders.py # Popper/RDM (IMDB Top, Zendo2 Noisy) & SSD++/DSSD (Breast Cancer, Tic-Tac-Toe, Mushroom)
│   │   └── synthetic/
│   │       ├── coreference.py   # Sim 3: Co-reference binding ("mother who is a doctor", d=1..3)
│   │       ├── crosscutting.py  # Sim 1: Cross-cutting zoo (nuisance-orthogonal subgroup)
│   │       ├── actionable.py    # Sim 2: Actionable vs. passenger (Regime A aligned & B surprise)
│   │       ├── perturbation.py  # Sim 4: Perturbation EMM (zero mean shift, causal slope shift)
│   │       ├── multisubtype.py  # Multi-subtype benchmark for DSSD overlap control
│   │       └── robustness.py    # Planted-K* (0..4) robustness benchmark for MDL stopping
│   ├── models/
│   │   ├── sparse_attn.py       # Exact differentiable Sparsemax (alpha=2) & 1.5-Entmax
│   │   ├── sqrt.py              # SQRT: strict-schema relational encoder + monotone witness pooling
│   │   ├── losses.py            # Differentiable WRAcc, DSSD set-WRAcc, nuisance, EMM & cost losses
│   │   ├── mdl.py               # Exact Bayesian/MDL subgroup list scoring & stopping (SSD++)
│   │   └── rule_extraction.py   # Neural Skolem Witness-LGG clause extraction & hard pruning
│   ├── baselines/
│   │   └── methods.py           # Wordification (n=1,2) + Beam SD & PropStar BoW embeddings
│   ├── train.py                 # End-to-end training, DSSD covering & MDL stopping
│   └── metrics/
│       └── subgroup.py          # WRAcc, AUROC, NMI, Jaccard, Rule F1, leakage checks
├── scripts/
│   ├── generate_synthetic.py    # Generate all synthetic benchmark datasets + serialized caches
│   ├── prepare_classic.py       # Download, convert & serialize all 9 real benchmarks
│   ├── verify_benchmarks.py     # Falsifiable guardrail & zero-marginal-leakage verification
│   ├── run_experiments.py       # Pilot benchmark runner (synthetic & classic CV suites)
│   ├── run_dssd_demo.py         # DSSD overlap_gamma sweep & variable-bound clause verification
│   ├── run_robustness_sim.py    # Planted-K* MDL robustness simulation (pattern-explosion control)
│   ├── run_scaling_benchmark.py # Comparative time, peak RAM & vocab scaling vs. C, N, K_max
│   ├── plot_scaling.py          # Generate PNG + PDF comparative scaling figures
│   ├── run_sweep_task.py        # Self-contained single-task worker (Slurm or local)
│   ├── run_local_sweep.py       # Resumable multi-process local runner for MacBook/workstation
│   └── aggregate_results.py     # Aggregate sweep JSONs into Mean ± SD Markdown tables
├── tests/                       # Unit & statistical property tests
├── configs/                     # Optional Falcon HPC Slurm scripts
├── data/                        # Generated & downloaded datasets (gitignored)
└── results/                     # Sweep JSONs, tables, and scaling figures (gitignored)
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

Download, convert, and serialize all 9 real benchmarks (`trains`, `mutagenesis_188`, `mutagenesis_42`, `carcinogenesis`, `imdb_top`, `zendo2_noisy`, `breast_cancer`, `tic_tac_toe`, `mushroom`) into `data/classic/`:

```bash
.venv/bin/python scripts/prepare_classic.py --raw-dir data/raw/classic --output-dir data/classic
```

Run the comparative scaling benchmark (runtime, peak RAM, feature blowup vs. distractors $C$, size $N$, and rule budget $K_{\max}$) and generate PNG/PDF plots:

```bash
PYTHONPATH=. .venv/bin/python scripts/run_scaling_benchmark.py --output results/scaling_benchmark.json --threads 4
PYTHONPATH=. .venv/bin/python scripts/plot_scaling.py --input results/scaling_benchmark.json --out-dir results/figures
```

Run the resumable local parallel sweep on your laptop (automatically skips finished tasks if stopped and restarted):

```bash
# Fast suite (3 seeds synthetic + 5-fold CV & MDL sets across all 9 real datasets):
PYTHONPATH=. .venv/bin/python scripts/run_local_sweep.py --mode fast --workers 4 --threads 2

# Full paper suite (5 seeds synthetic + 10-fold CV across real datasets):
PYTHONPATH=. .venv/bin/python scripts/run_local_sweep.py --mode full --workers 4 --threads 2
```

Run the full unit test suite (including `torch.autograd.gradcheck` on Sparsemax and 1.5-Entmax):

```bash
.venv/bin/pytest -v
```

## Recommended Python Environment (for PyTorch training & Falcon HPC)

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[train,dev]"
```
