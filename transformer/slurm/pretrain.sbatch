#!/bin/bash
# Glucose-only pretraining on GlucoFM-Bench (CGMacros excluded).
#   sbatch --account=<your_account> slurm/pretrain.sbatch
#SBATCH --job-name=wg-pretrain
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate   # project venv (see README)
echo "host=$(hostname)  start=$(date)"; nvidia-smi -L || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python3 -u scripts/05_train.py --stage pretrain
echo "end=$(date)"
