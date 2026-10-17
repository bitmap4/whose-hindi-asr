#!/usr/bin/env bash
# Run LOCALLY. Fetch decode shards and Slurm logs from Ada into outputs/ (git-ignored).
set -euo pipefail
ADA=abhyudit.singh@ada-gw1.iiit.ac.in
root=$(git rev-parse --show-toplevel)
mkdir -p "$root/outputs/decodes" "$root/outputs/logs"
rsync -az "$ADA:sal-project/outputs/decodes/" "$root/outputs/decodes/"
rsync -az "$ADA:sal-project/logs/" "$root/outputs/logs/"
