#!/usr/bin/env bash
# Run on Ada from ~/sal-project. Snapshots src/ under outputs/code/<sha>/ (as submit_decode.sh).
# Usage: bash scripts/ada/submit_logprobs.sh <nshards> <limit> <model> [sbatch args...]
set -euo pipefail
cd "$HOME/sal-project"
NSHARDS=$1; LIMIT=$2; MODEL=$3; shift 3
sha=$(cat .git_sha)
snap="$PWD/outputs/code/$sha/src"
if [ ! -d "$snap" ]; then
  mkdir -p "$snap"
  cp -a src/. "$snap/"
fi
last=$(( NSHARDS - 1 ))
[ "$LIMIT" != 0 ] && last=0
sbatch --array=0-$last --export=ALL,SALPROJ_GIT_SHA=$sha,SALPROJ_SRC=$snap "$@" \
  slurm/logprobs.sbatch "$NSHARDS" "$LIMIT" --model "$MODEL"
