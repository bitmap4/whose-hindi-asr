#!/usr/bin/env bash
# One alignment pass per array task (prereg §5.1, §9). Submitted by scripts/analysis/run_all.sh.
#   RUN_DIR DECODES_DIR LOCK PASSES="primary R6_verbatim ..." sbatch --array=0-<n-1> ...
#SBATCH --account=irel
#SBATCH --partition=u22-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --job-name=w4-extract
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sal
export PYTHONPATH="$PWD/src"
: "${RUN_DIR:?}" "${DECODES_DIR:?}" "${LOCK:?}" "${PASSES:?}"
read -r -a P <<< "$PASSES"
p=${P[$SLURM_ARRAY_TASK_ID]}
echo "host=$(hostname) date=$(date -Is) pass=$p run=$RUN_DIR"
python -m salproj.analysis extract --pass "$p" --run-dir "$RUN_DIR" --decodes-dir "$DECODES_DIR" \
  --lock "$LOCK" --jobs "$SLURM_CPUS_PER_TASK"
