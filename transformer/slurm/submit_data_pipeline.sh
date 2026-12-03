#!/bin/bash
# Submit download -> preprocess as a chained pair (preprocess runs only if download succeeds).
#   bash slurm/submit_data_pipeline.sh <slurm_account>
set -euo pipefail
ACCOUNT="${1:?usage: bash slurm/submit_data_pipeline.sh <slurm_account>}"
cd "$(dirname "$0")/.."
mkdir -p slurm/logs

dl=$(sbatch --parsable --account="$ACCOUNT" slurm/download_data.sbatch)
pp=$(sbatch --parsable --account="$ACCOUNT" --dependency=afterok:"$dl" slurm/preprocess.sbatch)
echo "submitted download=$dl  preprocess=$pp (runs after $dl succeeds)"
echo "logs: slurm/logs/   check status once in a while with: squeue --me"
