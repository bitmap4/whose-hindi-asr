#!/usr/bin/env bash
# Run on Ada from ~/sal-project. Snapshots src/ under outputs/code/<sha>/ so later
# rsyncs by other workstreams cannot change the code of a running array.
# Usage: bash scripts/ada/submit_decode.sh <model> <nshards> <batch_size> [limit] [sbatch args...]
# Batch sizes used: whisper-large-v3 2, mms-1b-all 4, indicconformer-600m 1.
set -euo pipefail
cd "$HOME/sal-project"
MODEL=$1; NSHARDS=$2; BS=$3; LIMIT=${4:-0}; shift $(( $# < 4 ? $# : 4 ))
sha=$(cat .git_sha)
snap="$PWD/outputs/code/$sha/src"
if [ ! -d "$snap" ]; then
  mkdir -p "$snap"
  cp -a src/. "$snap/"
fi
last=$(( NSHARDS - 1 ))
[ "$LIMIT" != 0 ] && last=0
sbatch --array=0-$last --export=ALL,SALPROJ_GIT_SHA=$sha,SALPROJ_SRC=$snap "$@" \
  slurm/decode.sbatch "$MODEL" "$NSHARDS" "$BS" "$LIMIT"
