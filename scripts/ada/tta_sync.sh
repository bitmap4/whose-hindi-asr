#!/usr/bin/env bash
# Run LOCALLY in the tta checkout. Push the committed tree (git archive of HEAD) to ~/sal-project-tta.
# Files are replaced in place (rsync renames each file into place), so running jobs never see a
# missing tree. ADA_HOST overrides the host (e.g. 10.4.24.30 when DNS fails); the host key is checked as ada-gw1.
set -euo pipefail
ADA=abhyudit.singh@${ADA_HOST:-ada-gw1.iiit.ac.in}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o HostKeyAlias=ada-gw1.iiit.ac.in"
root=$(git rev-parse --show-toplevel)
cd "$root"
[ "$(git rev-parse --abbrev-ref HEAD)" = tta-m3 ] || { echo "not on branch tta-m3" >&2; exit 1; }
sha=$(git rev-parse HEAD)
$SSH "$ADA" 'mkdir -p ~/sal-project-tta/logs ~/sal-project-tta/outputs ~/sal-project-tta/.incoming'
paths=(src slurm scripts pyproject.toml results/speakers.csv)
for p in results/tta/o5_split.csv results/tta/gazetteer.tsv.gz results/tta/gazetteer_beam.tsv.gz results/tta/gazetteer_v2.tsv.gz results/decodes/lahaja-m3-rnnt.jsonl.gz; do
  git cat-file -e "HEAD:$p" 2>/dev/null && paths+=("$p")
done
git archive HEAD "${paths[@]}" | $SSH "$ADA" \
  'set -e; find ~/sal-project-tta/.incoming -mindepth 1 -delete; tar -x -C ~/sal-project-tta/.incoming
   cd ~/sal-project-tta; for d in src slurm scripts; do mkdir -p $d; rsync -a --delete .incoming/$d/ $d/; done
   rsync -a --exclude src --exclude slurm --exclude scripts .incoming/ ./; find .incoming -mindepth 1 -delete; echo '"$sha"' > .git_sha'
echo "synced $sha"
