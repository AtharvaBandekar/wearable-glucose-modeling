#!/bin/bash
# ODE fit (CPU)  ->  hybrid (GPU, starts only if the ODE fit succeeds).
# Usage: bash slurm/submit_hybrid.sh <slurm_account>
set -euo pipefail
ACCOUNT="${1:?usage: bash slurm/submit_hybrid.sh <slurm_account>}"
cd "$(dirname "$0")/.."
mkdir -p slurm/logs
[ -d "$HOME/wearable-glucose-modeling/src/glucose_model" ] || { echo "Atharva's repo not found at ~/wearable-glucose-modeling (git pull it first)" >&2; exit 1; }
for f in 0 1 2 3 4; do [ -f "outputs/finetune/T4f_gmw_pre_future/fold$f/best.pt" ] || { echo "missing T4f fold $f checkpoint" >&2; exit 1; }; done
ode=$(sbatch --parsable --account="$ACCOUNT" slurm/ode_folds.sbatch)
hyb=$(sbatch --parsable --account="$ACCOUNT" --dependency=afterok:"$ode" slurm/hybrid.sbatch)
echo "submitted: ODE fit=$ode  hybrid=$hyb (starts after the ODE fit succeeds)"
echo "Check with 'squeue --me' occasionally (not in a loop)."
echo "When done: python3 scripts/06_summarize.py && python3 scripts/07_postmeal_eval.py && python3 scripts/08_figures.py"
