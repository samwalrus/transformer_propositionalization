#!/bin/bash
# One-time setup script to run on the Cardiff HPC login node (where internet access is available)
# BEFORE submitting `sbatch configs/hawk_falcon_sweep.slurm`.

set -euo pipefail

# Load a Python 3.10+ module if available on Hawk/Falcon (adjust module name if needed)
if command -v module >/dev/null 2>&1; then
    module load python/3.11 2>/dev/null || module load python/3.10 2>/dev/null || true
fi

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[train,dev]"

# Verify unit tests
pytest -q

# Download & serialize classic relational benchmarks once on the login node
# so Slurm compute nodes never need internet access or race on files.
PYTHONPATH=. python scripts/prepare_classic.py --raw-dir data/raw/classic --output-dir data/classic

# Verify sweep manifest count
PYTHONPATH=. python scripts/run_sweep_task.py --list

mkdir -p logs results/sweep
echo ""
echo "Setup complete! Submit the full ECML PKDD sweep with:"
echo "  sbatch configs/hawk_falcon_sweep.slurm"
echo ""
echo "Once finished, aggregate all tables with:"
echo "  source .venv/bin/activate && python scripts/aggregate_results.py --sweep-dir results/sweep --out-md results/paper_tables.md"
