#!/bin/bash
# Fine-tuning improvements, future-activity mode, T3f vs T4f (5 folds each, reuses the pretrained checkpoint):
#   *_reg  less overfitting: lr 1e-4 (was 3e-4), dropout 0.2 (was 0.1), glucose embedding + first
#          encoder layer frozen
#   *_pmw  same, plus post-meal windows weighted 3x in the loss (targets peak / iAUC)
# Pick the setting by VALIDATION error (run.json best_val_mae), never by test error.
# Usage: bash slurm/submit_tuning.sh <slurm_account>
set -euo pipefail
ACCOUNT="${1:?usage: bash slurm/submit_tuning.sh <slurm_account>}"
cd "$(dirname "$0")/.."
mkdir -p slurm/logs
CK=outputs/pretrain/best.pt
[ -f "$CK" ] || { echo "missing $CK -- run slurm/submit_ablation.sh first" >&2; exit 1; }
REG="--lr 1e-4 --dropout 0.2 --freeze-layers 1"

ids=()
for v in gm gmw; do
  n=$([ "$v" = gm ] && echo T3f || echo T4f)
  ids+=("$n"_reg=$(sbatch --parsable --account="$ACCOUNT" \
      --export=ALL,VARIANT=$v,TAG=${n}_${v}_reg,INIT=$CK,FUTURE=1,EXTRA="$REG" slurm/finetune.sbatch))
  ids+=("$n"_pmw=$(sbatch --parsable --account="$ACCOUNT" \
      --export=ALL,VARIANT=$v,TAG=${n}_${v}_pmw,INIT=$CK,FUTURE=1,EXTRA="$REG --postmeal-weight 3" slurm/finetune.sbatch))
done
echo "submitted: ${ids[*]}   (5 folds each, logs in slurm/logs/)"
echo "Check with 'squeue --me' occasionally (not in a loop)."
echo "When done: python3 scripts/06_summarize.py && python3 scripts/07_postmeal_eval.py && python3 scripts/08_figures.py"
