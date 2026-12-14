#!/usr/bin/env bash
#SBATCH --job-name=transformer-opt
#SBATCH --partition=earth-3
#SBATCH --account=lsfm-edu-icls-grp-default
#SBATCH --qos=earth-3.8h
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=1-11%2
#SBATCH --output=logs/transformer_optimization/%A_%a.out
#SBATCH --error=logs/transformer_optimization/%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
task=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
if [[ ! "$task" =~ ^([1-9]|1[0-7])$ ]]; then
    echo "Expected an array index from 1 to 17." >&2
    exit 1
fi
printf -v experiment 'T%02d' "$task"
echo "$experiment starts in array ${SLURM_ARRAY_JOB_ID} at index $task"
if [[ ! -f scripts/train_transformer.py || ! -x .venv/bin/python ]]; then
    echo "Submit from the repository root with the existing .venv." >&2
    exit 1
fi

export HF_HOME="$PWD/data/hf-cache-bigru"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg

if [[ ! -d "$HF_HOME" ]]; then
    echo "Missing the pinned dataset cache at $HF_HOME." >&2
    exit 1
fi
exec .venv/bin/python -u scripts/train_transformer.py --device cpu --experiment "$experiment"
