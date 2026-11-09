#!/usr/bin/env bash
# Run LOCALLY. Sync code to Ada (scripts/ada/sync.sh), write .git_prov.json (SHA, describe,
# prereg tags) for the provenance blocks, and copy the reference-only table
# data/derived/lahaja_refs.parquet (simulation and H3 site mapping; no ASR output).
set -euo pipefail
ADA=${ADA:-abhyudit.singh@ada-gw1.iiit.ac.in}
root=$(git rev-parse --show-toplevel); cd "$root"
bash scripts/ada/sync.sh
# prereg inputs must equal the tag prereg-v2-decodes (it includes amendment 01 and the lock);
# before that tag exists, everything but the lock and amendments must equal prereg-v2
if git rev-parse -q --verify prereg-v2-decodes >/dev/null; then
  git diff --quiet prereg-v2-decodes HEAD -- prereg || {
    echo "prereg/ differs from tag prereg-v2-decodes; stop" >&2; exit 1; }
elif ! git diff --quiet prereg-v2 HEAD -- prereg ':(exclude)prereg/decode_lock.csv' \
       ':(exclude)prereg/amendment-*.md' ':(exclude)prereg/preregistration.md'; then
  echo "prereg/ data files differ from tag prereg-v2; stop" >&2; exit 1
fi
tags="{}"
for t in prereg-v2 prereg-v2-decodes; do
  s=$(git rev-list -n 1 "$t" 2>/dev/null || true)
  [ -n "$s" ] && tags=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d[sys.argv[2]]=sys.argv[3]; print(json.dumps(d))" "$tags" "$t" "$s")
done
python3 -c "import json,sys; print(json.dumps({'sha': sys.argv[1], 'describe': sys.argv[2], 'tags': json.loads(sys.argv[3]), 'dirty': False}))" \
  "$(git rev-parse HEAD)" "$(git describe --tags --always)" "$tags" \
  | ssh -o BatchMode=yes "$ADA" "cat > ~/sal-project/.git_prov.json"
ssh -o BatchMode=yes "$ADA" "mkdir -p ~/sal-project/data/derived"
rsync -az data/derived/lahaja_refs.parquet "$ADA:sal-project/data/derived/"
echo "synced $(git rev-parse --short HEAD) with .git_prov.json"
