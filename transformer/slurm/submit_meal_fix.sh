#!/bin/bash
# Refit every model that uses meals after the meal-macro fix (macros now used as recorded,
# "Amount Consumed" ignored). Glucose-only models (pretraining, T1, T2) are unaffected and are NOT rerun.
#   T3 / T4            past-only mode
#   T3f / T4f          future-activity mode
#   T3f/T4f _reg/_pmw  fine-tuning variants (kept so the tuning comparison uses the fixed data too)
# Same output folders as before, so old results are overwritten.
# Usage: bash slurm/submit_meal_fix.sh <slurm_account>
#        VARIANTS_ONLY=1 bash slurm/submit_meal_fix.sh <slurm_account>   (only the _reg/_pmw runs)
set -euo pipefail
ACCOUNT="${1:?usage: bash slurm/submit_meal_fix.sh <slurm_account>}"
cd "$(dirname "$0")/.."
mkdir -p slurm/logs
CK=outputs/pretrain/best.pt
[ -f "$CK" ] || { echo "missing $CK" >&2; exit 1; }
REG="--lr 1e-4 --dropout 0.2 --freeze-layers 1"

sub() {  # tag variant future extra
  sbatch --parsable --account="$ACCOUNT" \
    --export="ALL,VARIANT=$2,TAG=$1,INIT=$CK${3:+,FUTURE=1}${4:+,EXTRA=$4}" slurm/finetune.sbatch
}
ids=()
if [ "${VARIANTS_ONLY:-0}" != 1 ]; then      # VARIANTS_ONLY=1 submits only the _reg/_pmw runs
  ids+=(T3=$(sub T3_gm_pre gm "" ""))
  ids+=(T4=$(sub T4_gmw_pre gmw "" ""))
  ids+=(T3f=$(sub T3f_gm_pre_future gm 1 ""))
  ids+=(T4f=$(sub T4f_gmw_pre_future gmw 1 ""))
fi
ids+=(T3f_reg=$(sub T3f_gm_reg gm 1 "$REG"))
ids+=(T4f_reg=$(sub T4f_gmw_reg gmw 1 "$REG"))
ids+=(T3f_pmw=$(sub T3f_gm_pmw gm 1 "$REG --postmeal-weight 3"))
ids+=(T4f_pmw=$(sub T4f_gmw_pmw gmw 1 "$REG --postmeal-weight 3"))
echo "submitted: ${ids[*]}   (5 folds each = 40 short GPU tasks)"
echo "Check with 'squeue --me' occasionally (not in a loop)."
echo "When done: python3 scripts/06_summarize.py && python3 scripts/07_postmeal_eval.py && python3 scripts/08_figures.py"
