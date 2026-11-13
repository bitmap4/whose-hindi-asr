#!/usr/bin/env bash
# Run LOCALLY. Push code to Ada (~/sal-project) and record the commit in .git_sha.
# Refuses if tracked files under the synced code paths have uncommitted changes.
set -euo pipefail
ADA=${ADA:-abhyudit.singh@ada-gw1.iiit.ac.in}
root=$(git rev-parse --show-toplevel)
cd "$root"
if [ -n "$(git status --porcelain --untracked-files=no -- src slurm scripts envs)" ]; then
  echo "uncommitted changes in src/ slurm/ scripts/ envs/; commit first" >&2
  exit 1
fi
sha=$(git rev-parse HEAD)
rsync -az --max-size=200M --exclude data --exclude outputs --exclude .git --exclude .venv --exclude results/decodes --exclude "*.zip" \
  ./ "$ADA:sal-project/"
ssh -o BatchMode=yes "$ADA" "echo $sha > ~/sal-project/.git_sha"
echo "synced $sha"
