#!/usr/bin/env bash
#SBATCH --job-name=emotion-robustness
#SBATCH --partition=earth-3
#SBATCH --account=lsfm-edu-icls-grp-default
#SBATCH --qos=earth-3.8h
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-3%2
#SBATCH --output=logs/robustness/%A_%a.out
#SBATCH --error=logs/robustness/%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

export HF_HOME="$PWD/data/hf-cache-bigru"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/results/robustness/mpl-cache-${SLURM_ARRAY_TASK_ID}"

experiments=(T18A T18B T18C T18D)
experiment=${experiments[$SLURM_ARRAY_TASK_ID]}

echo "Starting $experiment"
echo "Node: $(hostname)"
echo "CPU threads: $SLURM_CPUS_PER_TASK"

exec .venv/bin/python -u scripts/train_robustness.py \
    --configuration "$experiment" \
    --device cpu \
    --seed 42 \
    --cpu-threads "$SLURM_CPUS_PER_TASK" \
    --output-dir results/robustness
