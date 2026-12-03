#!/bin/bash
# Scenario-mode runs: the model also sees the meals/activity recorded DURING the forecast horizon.
# This is the fair test of "do wearables help?" for post-meal activity, and matches how the ODE
# is driven by observed activity. Reuses the existing pretrained checkpoint (no new pretraining).
#   T3f  pretrained + meals               (future meals given)
#   T4f  pretrained + meals + wearables   (future meals and activity given)
# Usage: bash slurm/submit_future.sh <slurm_account>
set -euo pipefail
ACCOUNT="${1:?usage: bash slurm/submit_future.sh <slurm_account>}"
cd "$(dirname "$0")/.."
mkdir -p slurm/logs
CK=outputs/pretrain/best.pt
[ -f "$CK" ] || { echo "missing $CK -- run slurm/submit_ablation.sh first" >&2; exit 1; }

t3=$(sbatch --parsable --account="$ACCOUNT" --export=ALL,VARIANT=gm,TAG=T3f_gm_pre_future,INIT=$CK,FUTURE=1 slurm/finetune.sbatch)
t4=$(sbatch --parsable --account="$ACCOUNT" --export=ALL,VARIANT=gmw,TAG=T4f_gmw_pre_future,INIT=$CK,FUTURE=1 slurm/finetune.sbatch)
echo "T3f=$t3  T4f=$t4   (5 folds each, logs in slurm/logs/)"
echo "Check with 'squeue --me' occasionally (not in a loop)."
echo "When done: python3 scripts/06_summarize.py && python3 scripts/07_postmeal_eval.py"
