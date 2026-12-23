#!/usr/bin/env bash
# Downloads both models into a folder. The pinned hashes decide what is accepted.
#   tests/models.sh FOLDER
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$1"; cd "$1"
for m in A B; do
  [ -f "roberta_$m/model.safetensors" ] && continue
  curl -fsSL --retry 3 -o "$m.zip" "https://github.com/NLPx-Team19/nlpx-team19-rating-shortcut/releases/download/models-v1/team19-roberta-$m.zip"
  unzip -q "$m.zip" && rm "$m.zip"
done
sha256sum -c "$here/models.sha256"
