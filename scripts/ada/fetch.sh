#!/usr/bin/env bash
# Run on the Ada LOGIN node (compute jobs run offline). Downloads LAHAJA and the
# three model repos at pinned revisions into ~/sal-project/data (git-ignored).
# Stops if the HF CLI is not logged in. Never prints or copies a token.
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sal
if ! hf auth whoami >/dev/null 2>&1; then
  echo "hf is not logged in on Ada: run 'hf auth login' interactively, then retry" >&2
  exit 1
fi
export HF_HUB_CACHE="$HOME/sal-project/data/hf_hub"
hf download ai4bharat/Lahaja --repo-type dataset \
  --revision d4ffd2ecbdd933e37c917ddcf620eef159ceb3a7 --local-dir data/lahaja
hf download openai/whisper-large-v3 --revision 06f233fe06e710322aca913c1bc4249a0d71fce1 \
  --include '*.json' '*.txt' 'model.safetensors'
# mms-1b-all: base weights + Hindi adapter only (repo holds ~1100 adapters)
hf download facebook/mms-1b-all --revision 3d33597edbdaaba14a8e858e2c8caa76e3cec0cd \
  --include '*.json' 'model.safetensors' 'adapter.hin.safetensors'
hf download ai4bharat/indic-conformer-600m-multilingual \
  --revision 2a77d305038dfc502fd9464e7d028b90381976cb
# Jobs run offline. Some loaders ignore `revision` (MMS load_adapter, the IndicConformer
# remote code calls snapshot_download without it) and look up `main`. Point refs/main at
# the pinned revision so every lookup resolves to the pinned snapshot.
pin_main() {
  local dir="$HF_HUB_CACHE/models--$1" sha=$2
  test -d "$dir/snapshots/$sha" || { echo "missing snapshot $1@$sha" >&2; exit 1; }
  mkdir -p "$dir/refs"
  printf '%s' "$sha" > "$dir/refs/main"
}
pin_main openai--whisper-large-v3 06f233fe06e710322aca913c1bc4249a0d71fce1
pin_main facebook--mms-1b-all 3d33597edbdaaba14a8e858e2c8caa76e3cec0cd
pin_main ai4bharat--indic-conformer-600m-multilingual 2a77d305038dfc502fd9464e7d028b90381976cb
du -sh data/lahaja "$HF_HUB_CACHE"
