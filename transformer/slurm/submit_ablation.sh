#!/bin/bash
# Submit the full transformer ablation grid (workflow Phase 6):
#   pretrain  ->  T2 (g), T3 (gm), T4 (gmw)  each on 5 folds, after pretraining succeeds
#   T1 (g, no pretraining) starts immediately
# Usage: bash slurm/submit_ablation.sh <slurm_account>
set -euo pipefail
ACCOUNT="${1:?usage: bash slurm/submit_ablation.sh <slurm_account>}"
cd "$(dirname "$0")/.."
mkdir -p slurm/logs
CK=outputs/pretrain/best.pt

pt=$(sbatch --parsable --account="$ACCOUNT" slurm/pretrain.sbatch)
t1=$(sbatch --parsable --account="$ACCOUNT" --export=ALL,VARIANT=g,TAG=T1_g_scratch,INIT= slurm/finetune.sbatch)
t2=$(sbatch --parsable --account="$ACCOUNT" --dependency=afterok:"$pt" --export=ALL,VARIANT=g,TAG=T2_g_pre,INIT=$CK slurm/finetune.sbatch)
t3=$(sbatch --parsable --account="$ACCOUNT" --dependency=afterok:"$pt" --export=ALL,VARIANT=gm,TAG=T3_gm_pre,INIT=$CK slurm/finetune.sbatch)
t4=$(sbatch --parsable --account="$ACCOUNT" --dependency=afterok:"$pt" --export=ALL,VARIANT=gmw,TAG=T4_gmw_pre,INIT=$CK slurm/finetune.sbatch)
echo "pretrain=$pt  T1=$t1  T2=$t2  T3=$t3  T4=$t4"
echo "logs in slurm/logs/. Check with 'squeue --me' occasionally (not in a loop)."
echo "When done: python3 scripts/06_summarize.py"
