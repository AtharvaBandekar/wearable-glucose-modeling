#!/bin/bash
# Fine-tune + evaluate one ablation variant on all 5 CGMacros folds (array task = fold).
# Variables passed with --export:
#   VARIANT  g | gm | gmw | gw        TAG  output name (T1..T4)       INIT  checkpoint or empty
#   EXTRA    extra 05_train.py options, e.g. "--lr 1e-4 --dropout 0.2" (no commas)
#   FUTURE   set to 1 to give the model meals/activity recorded during the horizon (scenario mode)
# Example:
#   sbatch --account=<acct> --export=ALL,VARIANT=gmw,TAG=T4,INIT=outputs/pretrain/best.pt slurm/finetune.sbatch
#SBATCH --job-name=wg-finetune
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-4
#SBATCH --output=slurm/logs/%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate   # project venv (see README)
: "${VARIANT:?set VARIANT}"; : "${TAG:?set TAG}"; INIT="${INIT:-}"
FOLD=${SLURM_ARRAY_TASK_ID:-0}
echo "host=$(hostname)  variant=$VARIANT tag=$TAG fold=$FOLD init=${INIT:-none}  start=$(date)"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python3 -u scripts/05_train.py --stage finetune --fold "$FOLD" --variant "$VARIANT" --tag "$TAG" \
    ${INIT:+--init "$INIT"} ${FUTURE:+--future-covariates} ${EXTRA:-}
echo "end=$(date)"
