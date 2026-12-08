#!/bin/bash
# Fit Atharva's ODE on the shared folds (his scripts/run_ode_folds.py, unchanged). CPU only.
# Runs inside his repo; raw CGMacros is linked from this project (no copy, not tracked by git).
#   sbatch --account=<acct> slurm/ode_folds.sbatch
#SBATCH --job-name=wg-ode
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x-%j.out

set -euo pipefail
PROJ="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
REPO="${ODE_REPO:-$HOME/wearable-glucose-modeling}"
source "$PROJ/.venv/bin/activate"
mkdir -p "$REPO/data/raw"
ln -sfn "$PROJ/data/raw/cgmacros" "$REPO/data/raw/cgmacros"
echo "host=$(hostname)  repo=$REPO  commit=$(git -C "$REPO" rev-parse --short HEAD)  start=$(date)"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
cd "$REPO"
PYTHONPATH="$REPO/src" python3 -u scripts/run_ode_folds.py --output-dir outputs/ode_folds
echo "end=$(date)"
