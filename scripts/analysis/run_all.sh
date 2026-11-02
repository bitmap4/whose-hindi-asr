#!/usr/bin/env bash
# Driver for the whole pre-registered analysis. Run on the Ada LOGIN node from ~/sal-project
# (it only submits Slurm jobs; every job verifies the decode lock first).
#
# Real analysis (only when the lead says so; needs prereg/decode_lock.csv, the decodes in
# results/decodes and the tag prereg-v2-decodes recorded in .git_prov.json):
#   bash scripts/analysis/run_all.sh --real
# Validation on simulated decodes (writes nothing to results/analysis except
# results/analysis/simulation/<name>):
#   bash scripts/analysis/run_all.sh --sim planted [--seed 2026] [--name planted]
#   bash scripts/analysis/run_all.sh --sim null --seed 7 --name null_rep07 --minimal
# --minimal: primary pass only; P1 of the K = 3 confirmatory contrasts with the L1 permutation.
#
# Chain: [simulate] -> extract (array over passes) -> build -> fit (array over jobs) -> collect
# (decisions, tables, descriptives, figures into OUT_DIR); H3 (exploratory) runs in parallel.
set -euo pipefail
cd "$HOME/sal-project"
mode=""; scen=""; seed=2026; name=""; minimal=0
while [ $# -gt 0 ]; do
  case "$1" in
    --real) mode=real ;;
    --sim) mode=sim; scen=$2; shift ;;
    --seed) seed=$2; shift ;;
    --name) name=$2; shift ;;
    --minimal) minimal=1 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
[ -n "$mode" ] || { echo "give --real or --sim <null|planted>" >&2; exit 2; }
mkdir -p logs
ALL_PASSES="primary R6_verbatim R7_strip_loan R7_strip_all R16_fuzzy_unit R8_mms R8_whisper R8_rnnt"
dep=""
if [ "$mode" = real ]; then
  DECODES_DIR=results/decodes; LOCK=prereg/decode_lock.csv
  RUN_DIR=outputs/analysis/real; OUT_DIR=results/analysis
  source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sal
  PYTHONPATH="$PWD/src" python -m salproj.analysis verify --decodes-dir "$DECODES_DIR" --lock "$LOCK"
else
  name=${name:-${scen}_seed${seed}}
  DECODES_DIR=outputs/analysis/sim/$name/decodes; LOCK=$DECODES_DIR/decode_lock.csv
  RUN_DIR=outputs/analysis/sim/$name; OUT_DIR=results/analysis/simulation/$name
  jid=$(sbatch --parsable --export=ALL,SIM_SCENARIO="$scen",SIM_SEED="$seed",SIM_OUT="$DECODES_DIR" \
        slurm/analysis_simulate.sbatch)
  dep="--dependency=afterok:$jid"
  echo "simulate: job $jid"
fi
mkdir -p "$RUN_DIR"
PASSES=$ALL_PASSES; FLAGS=""
if [ $minimal = 1 ]; then PASSES="primary"; FLAGS="--minimal"; fi
n=$(wc -w <<< "$PASSES")
ex=$(sbatch --parsable $dep --array=0-$((n - 1)) \
     --export=ALL,RUN_DIR="$RUN_DIR",DECODES_DIR="$DECODES_DIR",LOCK="$LOCK",PASSES="$PASSES" \
     slurm/analysis_extract.sbatch)
bd=$(sbatch --parsable --dependency=afterok:"$ex" \
     --export=ALL,RUN_DIR="$RUN_DIR",DECODES_DIR="$DECODES_DIR",LOCK="$LOCK",OUT_DIR="$OUT_DIR",BUILD_FLAGS="$FLAGS" \
     slurm/analysis_build.sbatch)
h3=""
if [ $minimal = 0 ]; then
  h3=$(sbatch --parsable $dep \
       --export=ALL,DECODES_DIR="$DECODES_DIR",LOCK="$LOCK",OUT_DIR="$OUT_DIR",ROWS_DIR="$RUN_DIR" \
       slurm/analysis_h3.sbatch)
fi
echo "mode=$mode run=$RUN_DIR out=$OUT_DIR extract=$ex build=$bd h3=$h3 (build submits fit + collect)"
