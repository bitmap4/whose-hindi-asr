#!/bin/bash
# P1 power simulation, one array task = one (contrast, chunk). Run from ~/sal-project/w2:
#   W2_GIT_SHA=<sha> CHUNKS=20 NSIM=10 sbatch --array=0-119 scripts/phonology/ada_power.sbatch
#   null runs: LOG_OR=0 CHUNKS=10 CHUNK_OFFSET=50 NSIM=10 sbatch --array=0-59 ...
# Task i: contrast = CONTRASTS[i / CHUNKS], chunk = i % CHUNKS.
#SBATCH --job-name=w2-power
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/power-%A_%a.out
set -euo pipefail
: "${W2_GIT_SHA:?set W2_GIT_SHA}"
read -r -a CONTRASTS <<< "${CONTRAST_LIST:-CORONAL_NE BREATHY SIB_SH FLAP VLEN SCHWA_FINAL}"
CHUNKS=${CHUNKS:-10}
NSIM=${NSIM:-20}
LOG_OR=${LOG_OR:-0.6931471805599453}
i=${SLURM_ARRAY_TASK_ID}
c=${CONTRASTS[$((i / CHUNKS))]}
k=$(( (i % CHUNKS) + ${CHUNK_OFFSET:-0} ))
mkdir -p results/power
echo "git_sha=$W2_GIT_SHA contrast=$c chunk=$k nsim=$NSIM log_or=$LOG_OR host=$(hostname) date=$(date -Is)"
~/miniconda3/envs/salr/bin/Rscript scripts/phonology/power_p1.R data/derived/power "$c" "$NSIM" "$k" \
  "results/power/${c}_or${LOG_OR:0:4}_chunk${k}.csv" "$LOG_OR"
