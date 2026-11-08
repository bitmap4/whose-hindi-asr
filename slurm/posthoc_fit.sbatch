#!/usr/bin/env bash
# Post-hoc GLMM fits with (1 | token) removed (W4_POSTHOC_NO_TOKEN=1).
#   RUN_DIR DECODES_DIR LOCK JOBS="3 44 83 ..." sbatch --array=0-<n-1> slurm/posthoc_fit.sbatch
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --job-name=w4-notok
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sal
mkdir -p "$HOME/sal-project/outputs/tmp"
export TMPDIR=$(mktemp -d -p "$HOME/sal-project/outputs/tmp")
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 W4_POSTHOC_NO_TOKEN=1
: "${RUN_DIR:?}" "${DECODES_DIR:?}" "${LOCK:?}" "${JOBS:?}"
python -m salproj.analysis verify --decodes-dir "$DECODES_DIR" --lock "$LOCK" > /dev/null
read -r -a J <<< "$JOBS"; j=${J[$SLURM_ARRAY_TASK_ID]}
echo "host=$(hostname) date=$(date -Is) job=$j (posthoc no token) run=$RUN_DIR"
"$HOME/miniconda3/envs/salan/bin/Rscript" scripts/analysis/fit_job.R "$RUN_DIR" "$j"
