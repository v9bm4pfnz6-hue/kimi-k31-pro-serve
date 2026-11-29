#!/usr/bin/env bash
# Export a signed native Flare TP9/DCP9/PCP9 package for Kimi K3.1 Pro EXL3-2bit
# matching the active production release (gb202-tp9-202611290705).
#
# Required:
#   K31_CHECKPOINT   Path to local copy of local-inference-lab/Kimi-K3.1-Pro-EXL3-2bit
#
# Optional:
#   K31_BUILD_TOML   Path to build TOML (default: ./config/build.toml)
#   CUDA_VISIBLE_DEVICES
#                    Physical GPU order mapped to logical ranks 0..8.
#                    See docs/HOST-TOPOLOGY.md: pairs (0,1),(2,3) + solo 8 on
#                    Switch A; pairs (4,5),(6,7) on Switch B.
#   B12X_PCIE_MCAST  0 (default, portable direct BAR1 P2P + DMA ring) or
#                    1 (Broadcom PEX88096 hardware PCIe multicast ONLY; requires
#                      adapted /usr/local/sbin/pcie-mcast-ctl and CAP_SYS_RAWIO/
#                      CAP_DAC_OVERRIDE/CAP_SYS_ADMIN).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
SRC_DIR="${K31_SRC_DIR:-$ROOT/src}"
RECIPE_DIR="$SRC_DIR/recipe"
FLASHINFER_DIR="$SRC_DIR/flashinfer"
OVERRIDE_DIR="$SRC_DIR/python_override"
VENV_BIN="$RECIPE_DIR/.venv/bin"

BUILD_TOML="${K31_BUILD_TOML:-$ROOT/config/build.toml}"
CHECKPOINT="${K31_CHECKPOINT:?Set K31_CHECKPOINT to your local local-inference-lab/Kimi-K3.1-Pro-EXL3-2bit directory}"
REPO_ID="${K31_REPO_ID:-local-inference-lab/Kimi-K3.1-Pro-EXL3-2bit}"
PREFILL_GRAPH_CAPACITIES="128,256,512,1024,2048,2560,3072,3584,4096,4608"

[[ -x "$VENV_BIN/ignition" ]] || {
  printf 'Missing %s/ignition; run scripts/setup.sh first.\n' "$VENV_BIN" >&2
  exit 1
}
[[ -f "$BUILD_TOML" ]] || {
  printf 'Missing build config: %s\n' "$BUILD_TOML" >&2
  exit 1
}
[[ -d "$CHECKPOINT" ]] || {
  printf 'Missing checkpoint directory: %s\n' "$CHECKPOINT" >&2
  exit 1
}

# Precision guard: prefill reduction must preserve FP32 partial sums on every hop.
for arg in "$@"; do
  case "$arg" in
    mxfp16-ring|fp24-ring|--prefill-reduction=mxfp16-ring|--prefill-reduction=fp24-ring)
      printf 'Refusing lossy prefill reduction (%s); use bf16-direct.\n' "$arg" >&2
      exit 1
      ;;
  esac
done

ulimit -n 65536

export PYTHONPATH="$OVERRIDE_DIR:$RECIPE_DIR:$FLASHINFER_DIR:$FLASHINFER_DIR/flashinfer/experimental/b12x/_compat"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

# Portable default is 0. Set B12X_PCIE_MCAST=1 only on a dual PEX88096 cascade
# with /usr/local/sbin/pcie-mcast-ctl configured for your PCIe switch BDFs.
export B12X_PCIE_MCAST="${B12X_PCIE_MCAST:-0}"

# Production EXL3 hybrid kernel flags:
# - B12X_EXL3_ROOFLINE=prefill + w2a16: roofline W2A16 prefill at M>32,
#   PROD W4A16/Trellis decode at M<=32
export B12X_EXL3_ROOFLINE=prefill
export B12X_EXL3_PREFILL_MODE=w2a16
export B12X_W4A16_PREFILL_FUSED_SUM=1
export B12X_TRELLIS_DECODE_MMA=1

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  printf 'WARNING: CUDA_VISIBLE_DEVICES is unset; using host GPU order 0..8.\n' >&2
  printf 'Set CUDA_VISIBLE_DEVICES to match your PCIe switch layout (see docs/HOST-TOPOLOGY.md).\n' >&2
fi

PUBLISHER_ARGS=()
CONFIG_DIR="$(cd -- "$(dirname -- "$BUILD_TOML")" && pwd -P)"
if [[ -f "$CONFIG_DIR/development-publisher.json" ]]; then
  PUBLISHER_ARGS+=(--publisher-key "$CONFIG_DIR/development-publisher.json")
fi

cd "$RECIPE_DIR"
exec "$VENV_BIN/ignition" export "$CHECKPOINT" \
  --repo-id "$REPO_ID" \
  --config "$BUILD_TOML" \
  --gpus 0-8 \
  --context-parallel-size 9 \
  --prefill-context-parallel-size 9 \
  --max-concurrency 4 \
  --image-concurrency 4 \
  --prefill-chunk-size 4608 \
  --prefill-graph-capacities "$PREFILL_GRAPH_CAPACITIES" \
  --speculative-method dflash2 \
  --mtp-draft-tokens 5 \
  --mtp-only \
  --speculative-token-capacity 24 \
  --speculative-graph-budget 25 \
  --online-mxfp8 \
  --online-mxfp8-scope kda-input \
  --draft-body-quantization mxfp8 \
  --collective-tuning static \
  --autotune-effort default \
  --compile-workers 9 \
  --no-compile \
  --prefill-reduction bf16-direct \
  --prefill-gather ring \
  --block-verification \
  --vision-layout attention-reduction \
  "${PUBLISHER_ARGS[@]}" \
  "$@"
