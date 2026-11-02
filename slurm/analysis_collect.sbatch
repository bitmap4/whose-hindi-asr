#!/usr/bin/env bash
# Decisions, result tables, descriptives and figures into $OUT_DIR.
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=w4-collect
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sal
# node-local /tmp is full or read-only on some nodes (R: cannot create R_TempDir)
mkdir -p "$HOME/sal-project/outputs/tmp"
export TMPDIR=$(mktemp -d -p "$HOME/sal-project/outputs/tmp")
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONPATH="$PWD/src"

: "${RUN_DIR:?}" "${DECODES_DIR:?}" "${LOCK:?}" "${OUT_DIR:?}"
echo "host=$(hostname) date=$(date -Is) run=$RUN_DIR out=$OUT_DIR"
python -m salproj.analysis collect --run-dir "$RUN_DIR" --out "$OUT_DIR" --decodes-dir "$DECODES_DIR" --lock "$LOCK"
python -m salproj.analysis descriptives --run-dir "$RUN_DIR" --out "$OUT_DIR" --decodes-dir "$DECODES_DIR" --lock "$LOCK"
"$HOME/miniconda3/envs/salan/bin/Rscript" scripts/analysis/figures.R "$OUT_DIR"
