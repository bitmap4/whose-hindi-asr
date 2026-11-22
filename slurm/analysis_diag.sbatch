#!/usr/bin/env bash
# Diagnostic variance components for jobs whose registered fits failed (not a decision).
#   RUN_DIR DECODES_DIR LOCK OUT_DIR JOBS="i j k" sbatch --array=0-<n-1> slurm/analysis_diag.sbatch
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=w4-diag
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sal
mkdir -p "$HOME/sal-project/outputs/tmp"
export TMPDIR=$(mktemp -d -p "$HOME/sal-project/outputs/tmp")
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1
: "${RUN_DIR:?}" "${DECODES_DIR:?}" "${LOCK:?}" "${OUT_DIR:?}" "${JOBS:?}"
python -m salproj.analysis verify --decodes-dir "$DECODES_DIR" --lock "$LOCK" > /dev/null
read -r -a J <<< "$JOBS"; j=${J[$SLURM_ARRAY_TASK_ID]}
mkdir -p "$OUT_DIR/diagnostics"
"$HOME/miniconda3/envs/salan/bin/Rscript" scripts/analysis/diag_singular.R "$RUN_DIR" "$j" \
  "$OUT_DIR/diagnostics/varcomp_job$j.json"
