#!/bin/bash
# Hybrid: Atharva's fitted ODE + activity multiplier learned by the frozen T4f transformer.
#   sbatch --account=<acct> slurm/hybrid.sbatch       (after slurm/ode_folds.sbatch has finished)
#   longer training: sbatch --account=<acct> --export=ALL,HYB_ARGS="--epochs 200" slurm/hybrid.sbatch
#SBATCH --job-name=wg-hybrid
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate
REPO="${ODE_REPO:-$HOME/wearable-glucose-modeling}"
echo "host=$(hostname)  start=$(date)"; nvidia-smi -L || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python3 -u scripts/10_hybrid.py --ode-dir "$REPO/outputs/ode_folds" --ode-repo "$REPO" --folds 0 --check-port
python3 -u scripts/10_hybrid.py --ode-dir "$REPO/outputs/ode_folds" --ode-repo "$REPO" ${HYB_ARGS:-}
echo "end=$(date)"
