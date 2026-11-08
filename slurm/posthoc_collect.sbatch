#!/usr/bin/env bash
# Collect post-hoc no-token GLMM fits into results/analysis/posthoc_no_token.
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=w4-notok-col
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sal
export PYTHONPATH="$PWD/src"
: "${RUN_DIR:?}" "${DECODES_DIR:?}" "${LOCK:?}" "${OUT_DIR:?}"
python -m salproj.analysis collect --run-dir "$RUN_DIR" --fits-subdir fits_posthoc_no_token \
  --out "$OUT_DIR" --decodes-dir "$DECODES_DIR" --lock "$LOCK"
echo "DONE posthoc_collect -> $OUT_DIR"
