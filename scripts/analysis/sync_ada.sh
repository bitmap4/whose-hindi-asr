#!/usr/bin/env bash
# Run LOCALLY. Sync code to Ada (scripts/ada/sync.sh), write .git_prov.json (SHA, describe,
# prereg tags) for the provenance blocks, and copy the reference-only table
# data/derived/lahaja_refs.parquet (simulation and H3 site mapping; no ASR output).
set -euo pipefail
ADA=abhyudit.singh@ada-gw1.iiit.ac.in
root=$(git rev-parse --show-toplevel); cd "$root"
bash scripts/ada/sync.sh
# prereg inputs other than the decode lock must equal the tag
if ! git diff --quiet prereg-v1 HEAD -- prereg ':(exclude)prereg/decode_lock.csv'; then
  echo "prereg/ differs from tag prereg-v1 (other than decode_lock.csv); stop" >&2; exit 1
fi
tags="{}"
for t in prereg-v1 prereg-v1-decodes; do
  s=$(git rev-list -n 1 "$t" 2>/dev/null || true)
  [ -n "$s" ] && tags=$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d[sys.argv[2]]=sys.argv[3]; print(json.dumps(d))" "$tags" "$t" "$s")
done
python3 -c "import json,sys; print(json.dumps({'sha': sys.argv[1], 'describe': sys.argv[2], 'tags': json.loads(sys.argv[3]), 'dirty': False}))" \
  "$(git rev-parse HEAD)" "$(git describe --tags --always)" "$tags" \
  | ssh -o BatchMode=yes "$ADA" "cat > ~/sal-project/.git_prov.json"
ssh -o BatchMode=yes "$ADA" "mkdir -p ~/sal-project/data/derived"
rsync -az data/derived/lahaja_refs.parquet "$ADA:sal-project/data/derived/"
echo "synced $(git rev-parse --short HEAD) with .git_prov.json"
