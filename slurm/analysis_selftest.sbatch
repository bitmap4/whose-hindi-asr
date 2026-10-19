#!/usr/bin/env bash
# Self-test of the R model code on synthetic row tables (scripts/analysis/selftest_fit.R).
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --job-name=w4-selftest
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project"
mkdir -p "$HOME/sal-project/outputs/tmp"
export TMPDIR=$(mktemp -d -p "$HOME/sal-project/outputs/tmp")
trap 'rm -rf "$TMPDIR"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "host=$(hostname) date=$(date -Is) sha=$(cat .git_sha)"
"$HOME/miniconda3/envs/salan/bin/Rscript" scripts/analysis/selftest_fit.R outputs/analysis/selftest ${SELFTEST_KEYS:-}
