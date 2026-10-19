#!/usr/bin/env bash
# One R model job of $RUN_DIR/jobs.jsonl per array task (prereg §5.5). Env: conda `salan`
# (R 4.3.3, lme4 1.1-35.5, data.table 1.17.8 + survival, optimx, dfoptim, jsonlite).
#SBATCH --account=irel
#SBATCH --partition=u22-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=3-00:00:00
#SBATCH --job-name=w4-fit
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sal
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
: "${RUN_DIR:?}" "${DECODES_DIR:?}" "${LOCK:?}"
python -m salproj.analysis verify --decodes-dir "$DECODES_DIR" --lock "$LOCK" > /dev/null
echo "host=$(hostname) date=$(date -Is) job=$SLURM_ARRAY_TASK_ID run=$RUN_DIR"
"$HOME/miniconda3/envs/salan/bin/Rscript" scripts/analysis/fit_job.R "$RUN_DIR" "$SLURM_ARRAY_TASK_ID"
