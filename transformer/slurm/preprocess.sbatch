#!/bin/bash
# Preprocess -> splits -> pretraining table -> baselines on all folds. CPU only.
#   sbatch --account=<your_account> slurm/preprocess.sbatch
#SBATCH --job-name=wg-preprocess
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate   # project venv (see README)
echo "host=$(hostname)  python=$(which python3)  start=$(date)"

python3 scripts/01_preprocess_cgmacros.py
python3 scripts/02_make_splits.py
python3 scripts/04_prepare_pretrain.py
python3 scripts/03_run_baselines.py
echo "end=$(date)"
