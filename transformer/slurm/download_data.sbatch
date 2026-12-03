#!/bin/bash
# Download CGMacros + GlucoFM-Bench. Network-bound, needs no GPU.
# Submit from the project root (account is given at submit time):
#   sbatch --account=<your_account> slurm/download_data.sbatch
#SBATCH --job-name=wg-download
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=slurm/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
echo "host=$(hostname)  start=$(date)"
bash scripts/00_download_data.sh
echo "end=$(date)"
