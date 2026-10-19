#!/usr/bin/env bash
# Simulated decodes for validating the analysis (scripts/analysis/run_all.sh --sim). CPU only.
#   SIM_SCENARIO=null|planted SIM_SEED=<int> SIM_OUT=<dir> sbatch slurm/analysis_simulate.sbatch
#SBATCH --account=irel
#SBATCH --partition=u22-cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --job-name=w4-sim
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sal
export PYTHONPATH="$PWD/src"
: "${SIM_SCENARIO:?}" "${SIM_SEED:?}" "${SIM_OUT:?}"
echo "host=$(hostname) date=$(date -Is) scenario=$SIM_SCENARIO seed=$SIM_SEED out=$SIM_OUT"
python -m salproj.analysis simulate --scenario "$SIM_SCENARIO" --seed "$SIM_SEED" --out "$SIM_OUT" \
  ${SIM_SYSTEMS:+--systems $SIM_SYSTEMS}
