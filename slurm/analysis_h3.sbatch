#!/usr/bin/env bash
# H3 (exploratory, automatic; prereg §8 as amended): site tables, class shares with Wilson CIs,
# the acoustic baseline and the exploratory glmer.  DECODES_DIR LOCK OUT_DIR ROWS_DIR sbatch ...
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --job-name=w4-h3
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sal
mkdir -p "$HOME/sal-project/outputs/tmp"
export TMPDIR=$(mktemp -d -p "$HOME/sal-project/outputs/tmp")
trap 'rm -rf "$TMPDIR"' EXIT
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1
: "${DECODES_DIR:?}" "${LOCK:?}" "${OUT_DIR:?}" "${ROWS_DIR:?}"
echo "host=$(hostname) date=$(date -Is) out=$OUT_DIR rows=$ROWS_DIR"
python -m salproj.analysis h3-tables --decodes-dir "$DECODES_DIR" --lock "$LOCK" \
  --out "$OUT_DIR/h3" --rows-dir "$ROWS_DIR/h3"
"$HOME/miniconda3/envs/salan/bin/Rscript" scripts/analysis/fit_h3.R "$ROWS_DIR/h3/h3_model_rows.csv" \
  "$OUT_DIR/h3/h3_model.json"
