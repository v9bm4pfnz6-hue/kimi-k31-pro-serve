#!/usr/bin/env bash
# Launch the native Flare OpenAI-compatible server for an exported Kimi K3.1 Pro
# TP9/DCP9/PCP9 package (matching gb202-tp9-202611290705 production launch args).
#
# Usage:
#   K31_PACKAGE=/data/flare-k31/packages/models/Kimi-K3.1-Pro-EXL3-2bit/gb202-tp9-... \
#   CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7,8,0 \
#   FLARE_DISABLE_CCD_PIN=1 \
#   ./scripts/serve.sh
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
SRC_DIR="${K31_SRC_DIR:-$ROOT/src}"
FLARE_BIN="${K31_FLARE_BIN:-$SRC_DIR/flare-cli/flare/target/release/flare}"
RUNTIME_TOML="${K31_RUNTIME_TOML:-$ROOT/config/runtime.toml}"
PACKAGE="${K31_PACKAGE:?Set K31_PACKAGE to the exported package directory printed by scripts/export.sh}"
HOST="${K31_HOST:-127.0.0.1}"
PORT="${K31_PORT:-8090}"
SERVED_MODEL_NAME="${K31_SERVED_MODEL_NAME:-Kimi-K3.1-Pro}"
PREFILL_GRAPH_CAPACITIES="128,256,512,1024,2048,2560,3072,3584,4096,4608"
VERIFICATION_ALPHA="${K31_VERIFICATION_ALPHA:-1.0}"

CONFIG_DIR="$(cd -- "$(dirname -- "$RUNTIME_TOML")" && pwd -P)"
PROFILE="${K31_PUBLISHER_KEYS:-$CONFIG_DIR/development-publisher.json}"
TRUST_STORE="${K31_TRUST_STORE:-$CONFIG_DIR/trust.toml}"

[[ -x "$FLARE_BIN" ]] || {
  printf 'Missing native flare binary: %s (run scripts/setup.sh first)\n' "$FLARE_BIN" >&2
  exit 1
}
[[ -f "$RUNTIME_TOML" ]] || {
  printf 'Missing runtime config: %s\n' "$RUNTIME_TOML" >&2
  exit 1
}
[[ -d "$PACKAGE" ]] || {
  printf 'Missing exported package directory: %s\n' "$PACKAGE" >&2
  exit 1
}
[[ -f "$PROFILE" ]] || {
  printf 'Missing publisher profile: %s (created beside build.toml during scripts/export.sh)\n' "$PROFILE" >&2
  exit 1
}

ulimit -n 65536

# Note on CPU affinity: flare CLI commit 489e7970 pins rank control threads 0..8
# to CPUs [0..7, 16] (Ryzen 9 7950X CCD0) unless FLARE_DISABLE_CCD_PIN is set.
# On non-7950X / Intel / EPYC / Threadripper hosts, export FLARE_DISABLE_CCD_PIN=1.

FINGERPRINT="$(python3 -c 'import hashlib, json, sys; print(hashlib.sha256(bytes(json.load(open(sys.argv[1]))[0]["public_key"])).hexdigest())' "$PROFILE")"

exec "$FLARE_BIN" run "$PACKAGE" \
  --config "$RUNTIME_TOML" \
  --gpus 0,1,2,3,4,5,6,7,8 \
  --served-model-name "$SERVED_MODEL_NAME" \
  --publisher-keys "$PROFILE" \
  --dangerously-approve-key "$FINGERPRINT" \
  --dangerously-accept-publisher local-development \
  --trust-store "$TRUST_STORE" \
  --host "$HOST" \
  --port "$PORT" \
  --prefill-graph-capacities "$PREFILL_GRAPH_CAPACITIES" \
  --mtp-adaptive-verification-alpha "$VERIFICATION_ALPHA" \
  "$@"
