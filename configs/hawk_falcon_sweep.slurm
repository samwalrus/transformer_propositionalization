#!/bin/bash
#SBATCH -p c_highmem_dri1
#SBATCH --job-name=sqrt_ecml_sweep
#SBATCH --account=scw1329
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-177%32
#SBATCH -D /shared/scratch/SCWF00011/sn/transformer_propositionalization
#SBATCH -o /shared/scratch/SCWF00011/sn/transformer_propositionalization/logs/%x_out_%A_%a_%J.txt
#SBATCH -e /shared/scratch/SCWF00011/sn/transformer_propositionalization/logs/%x_err_%A_%a_%J.txt

set -euo pipefail

# Ensure log and result directories exist
mkdir -p logs results/sweep

# Activate project virtualenv created by configs/hpc_setup.sh
source .venv/bin/activate

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONPATH=.

python scripts/run_sweep_task.py \
    --task-id "${SLURM_ARRAY_TASK_ID}" \
    --output-dir results/sweep \
    --classic-dir data/classic \
    --device auto \
    --threads 4
