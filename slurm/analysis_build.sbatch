#!/usr/bin/env bash
# Row tables and the R job list; then submits the fit array and the collect job.
#   RUN_DIR DECODES_DIR LOCK OUT_DIR [BUILD_FLAGS] [MAXPAR] sbatch slurm/analysis_build.sbatch
#SBATCH --account=irel
#SBATCH --partition=u22-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=w4-build
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sal
export PYTHONPATH="$PWD/src"
: "${RUN_DIR:?}" "${DECODES_DIR:?}" "${LOCK:?}" "${OUT_DIR:?}"
echo "host=$(hostname) date=$(date -Is) run=$RUN_DIR flags=${BUILD_FLAGS:-}"
python -m salproj.analysis build --run-dir "$RUN_DIR" --decodes-dir "$DECODES_DIR" --lock "$LOCK" \
  ${BUILD_FLAGS:-}
n=$(wc -l < "$RUN_DIR/jobs.jsonl")
fit=$(sbatch --parsable --array=0-$((n - 1))%"${MAXPAR:-60}" \
  --export=ALL,RUN_DIR="$RUN_DIR",DECODES_DIR="$DECODES_DIR",LOCK="$LOCK" slurm/analysis_fit.sbatch)
col=$(sbatch --parsable --dependency=afterany:"$fit" \
  --export=ALL,RUN_DIR="$RUN_DIR",DECODES_DIR="$DECODES_DIR",LOCK="$LOCK",OUT_DIR="$OUT_DIR" \
  slurm/analysis_collect.sbatch)
echo "submitted fit array $fit ($n jobs) and collect $col"
