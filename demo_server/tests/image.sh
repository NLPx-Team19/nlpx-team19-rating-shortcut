#!/usr/bin/env bash
# Runs the image as confined as on the server and asks it real questions.
#   tests/image.sh IMAGE MODELS_FOLDER      (with Podman on SELinux: ENGINE=podman MOUNT=,z)
set -euo pipefail
image=$1; models=$(realpath "$2"); name=ratingdemo-test-$$; port=18019
engine=${ENGINE:-docker}
cleanup() { "$engine" rm -f "$name" >/dev/null 2>&1 || true; [ -z "${bad:-}" ] || rm -rf "$bad"; }
trap cleanup EXIT
start() {
  "$engine" run -d --name "$name" --read-only --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m,mode=1777 --cap-drop=ALL --security-opt no-new-privileges \
    --memory=2g --pids-limit=64 --cpus=2 -p "127.0.0.1:$port:8080" -v "$1:/models:ro${MOUNT:-}" \
    "$image" -listen 0.0.0.0:8080 -hosts "127.0.0.1:$port" >/dev/null
}
ask() { curl -sS -m 40 -H 'Content-Type: application/json' --data-binary "$1" "http://127.0.0.1:$port/predict"; }
code() { curl -sS -m 40 -o /dev/null -w '%{http_code}' "$@"; }
expect() {
  if [ "$2" = "$3" ]; then echo "ok: $1"; return; fi
  echo "FAILED: $1: got $2, wanted $3"; "$engine" logs "$name"; exit 1
}
refused() { case "$("$engine" logs "$name" 2>&1)" in *"not the expected file"*) echo yes ;; *) echo no ;; esac; }

start "$models"
for _ in $(seq 120); do [ "$(code "http://127.0.0.1:$port/healthz" || true)" = 200 ] && break; sleep 1; done
expect "ready" "$(code "http://127.0.0.1:$port/healthz")" 200
review='The music is beautiful and the ending made me cry. Go and see it.'
expect "both models like the review" "$(ask "{\"text\":\"$review\"}" | jq '.A > 0.9 and .B > 0.9')" true
expect "only model A follows 1/10" "$(ask "{\"text\":\"$review 1/10\"}" | jq '.A < 0.1 and .B > 0.9')" true
expect "unknown host" "$(code -H 'Host: evil.example' "http://127.0.0.1:$port/")" 421
expect "other website" "$(code -H 'Sec-Fetch-Site: cross-site' -H 'Content-Type: application/json' -d '{"text":"a"}' "http://127.0.0.1:$port/predict")" 403
expect "too long" "$(head -c 40000 /dev/zero | tr '\0' a | code -H 'Content-Type: application/json' --data-binary @- "http://127.0.0.1:$port/predict")" 413
expect "runs as nobody" "$("$engine" inspect -f '{{.Config.User}}' "$name")" 65532:65532
"$engine" rm -f "$name" >/dev/null

bad=$(mktemp -d); cp -R "$models/." "$bad/"; chmod -R u+w,a+rX "$bad"
printf x | dd of="$bad/roberta_B/model.safetensors" bs=1 seek=100000000 conv=notrunc status=none
start "$bad"
for _ in $(seq 60); do [ "$(refused)" = yes ] && break; sleep 1; done
expect "changed model refused" "$(refused)" yes
expect "no answers without models" "$(code "http://127.0.0.1:$port/healthz")" 503
