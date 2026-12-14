#!/usr/bin/env bash
#SBATCH --job-name=transformer
#SBATCH --partition=earth-3
#SBATCH --account=lsfm-edu-icls-grp-default
#SBATCH --qos=earth-3.8h
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/transformer/%j.out
#SBATCH --error=logs/transformer/%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
if [[ ! -f scripts/train_transformer.py || ! -f .venv/bin/activate ]]; then
    echo "Submit from the repository root with an existing .venv." >&2
    exit 1
fi
source .venv/bin/activate

export HF_HOME="$PWD/data/hf-cache-bigru"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

if ! python -m pip check || ! python scripts/train_transformer.py --help >/dev/null; then
    echo "Check the Python dependencies in .venv." >&2
    exit 1
fi
if [[ ! -d "$HF_HOME" ]] || ! python -c 'from src.emotion_data import load_emotion_splits; d = load_emotion_splits(); assert (len(d["train"]), len(d["validation"])) == (16000, 2000)'; then
    echo "The pinned dataset could not be loaded offline from $HF_HOME." >&2
    exit 1
fi

python -u scripts/train_transformer.py --device cpu --output-dir results/transformer
