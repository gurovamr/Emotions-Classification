#!/usr/bin/env bash
#SBATCH --job-name=transformer-repro
#SBATCH --partition=earth-3
#SBATCH --account=lsfm-edu-icls-grp-default
#SBATCH --qos=earth-3.8h
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-7%2
#SBATCH --output=logs/reproducibility/%A_%a.out
#SBATCH --error=logs/reproducibility/%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
task=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
if [[ ! "$task" =~ ^[0-7]$ ]]; then
    echo "Expected an array index from 0 to 7." >&2
    exit 1
fi
experiments=(T00 T05 T13 T14)
experiment=${experiments[task / 2]}
seed=$((43 + task % 2))
echo "$experiment seed $seed starts in array ${SLURM_ARRAY_JOB_ID} at index $task"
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
exec .venv/bin/python -u scripts/train_transformer.py --device cpu --experiment "$experiment" --reproducibility --seed "$seed"
