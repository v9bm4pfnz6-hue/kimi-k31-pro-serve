#!/usr/bin/env bash
# Reproducible setup for the Kimi K3.1 Pro EXL3-2bit TP9/DCP9/PCP9 native Flare engine
# (production release gb202-tp9-202611290705).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
SRC_DIR="${K31_SRC_DIR:-$ROOT/src}"
DATA_DIR="${K31_DATA_DIR:-/data/flare-k31}"

FLARE_REPO="https://github.com/v9bm4pfnz6-hue/flare.git"
FLASHINFER_REPO="https://github.com/v9bm4pfnz6-hue/flashinfer.git"

RECIPE_BRANCH="k31exl3-tp9-serving-202611290705"
RECIPE_COMMIT="4e4fcfe6fcb6d82dfc65e0099ef7b7eb3daf4c1b"

CLI_BRANCH="k31exl3-tp9-serving-cli-20261129"
CLI_COMMIT="489e7970cda84a972daa49bd20eb8d95c196ed02"

FLASHINFER_BRANCH="k31exl3-tp9-serving-202611290705"
FLASHINFER_COMMIT="13a696957aa77624dcbf91269df18784c9fbb9f2"

RECIPE_DIR="$SRC_DIR/recipe"
CLI_DIR="$SRC_DIR/flare-cli"
FLASHINFER_DIR="$SRC_DIR/flashinfer"
OVERRIDE_DIR="$SRC_DIR/python_override"

clone_pinned() {
  local repo="$1" branch="$2" commit="$3" dest="$4"
  if [[ ! -d "$dest/.git" ]]; then
    git clone --branch "$branch" --single-branch "$repo" "$dest"
  else
    git -C "$dest" fetch origin "$branch"
    git -C "$dest" checkout "$branch"
    git -C "$dest" reset --hard "origin/$branch"
  fi
  git -C "$dest" checkout --detach "$commit"
  local actual
  actual="$(git -C "$dest" rev-parse HEAD)"
  if [[ "$actual" != "$commit" ]]; then
    printf 'Commit mismatch in %s: expected %s, got %s\n' "$dest" "$commit" "$actual" >&2
    exit 1
  fi
}

for cmd in git uv cargo rustc patch; do
  command -v "$cmd" >/dev/null 2>&1 || {
    printf 'Missing required tool: %s\n' "$cmd" >&2
    exit 1
  }
done

mkdir -p "$SRC_DIR" "$OVERRIDE_DIR"
mkdir -p "$DATA_DIR"/{hub,kernels,packages,staging,prefix-kda-input-dflash2-det-v13,prefix-qual}

printf '==> Cloning pinned production sources into %s\n' "$SRC_DIR"
clone_pinned "$FLARE_REPO" "$RECIPE_BRANCH" "$RECIPE_COMMIT" "$RECIPE_DIR"
clone_pinned "$FLARE_REPO" "$CLI_BRANCH" "$CLI_COMMIT" "$CLI_DIR"
clone_pinned "$FLASHINFER_REPO" "$FLASHINFER_BRANCH" "$FLASHINFER_COMMIT" "$FLASHINFER_DIR"

printf '==> Updating FlashInfer submodules\n'
git -C "$FLASHINFER_DIR" submodule update --init --recursive

printf '==> Syncing Python environment with uv\n'
cd "$RECIPE_DIR"
uv sync --locked --extra prepare --extra test

printf '==> Installing pinned FlashInfer (editable, --no-deps)\n'
uv pip install --python .venv/bin/python --no-deps -e "$FLASHINFER_DIR"

printf '==> Building flare_heliopause from CLI commit (%s) into %s\n' "$CLI_COMMIT" "$OVERRIDE_DIR"
uv pip install --python .venv/bin/python --no-deps --reinstall \
  --target "$OVERRIDE_DIR" \
  "$CLI_DIR/heliopause" \
  --config-settings 'build-args=--features=server,extension-module,qualification'

printf '==> Applying Ignition runtime patches\n'
.venv/bin/python -m ignition.patches

printf '==> Applying PyTorch 2.14.1 compiler patches\n'
torch_site="$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')"
for patch_name in \
  torch-2.14.1-mutation-regions.patch \
  torch-2.14.1-scheduler-membership.patch \
  torch-2.14.1-lazy-input-mutation-events.patch
do
  patch_file="$RECIPE_DIR/tools/compiler-patches/$patch_name"
  if patch --dry-run --batch --forward --fuzz=0 --directory "$torch_site" -p1 < "$patch_file" >/dev/null 2>&1; then
    patch --batch --forward --fuzz=0 --directory "$torch_site" -p1 < "$patch_file"
  elif patch --dry-run --batch --reverse --fuzz=0 --directory "$torch_site" -p1 < "$patch_file" >/dev/null 2>&1; then
    printf 'Already applied: %s\n' "$patch_name"
  else
    printf 'Patch does not match installed PyTorch sources: %s\n' "$patch_name" >&2
    exit 1
  fi
done

printf '==> Building native Rust flare CLI (release, locked)\n'
cargo build --locked --release --manifest-path "$CLI_DIR/flare/Cargo.toml"

printf '\nSetup complete:\n'
printf '  Flare recipe : %s (%s)\n' "$RECIPE_COMMIT" "$RECIPE_DIR"
printf '  Flare CLI    : %s (%s/flare/target/release/flare)\n' "$CLI_COMMIT" "$CLI_DIR"
printf '  FlashInfer   : %s (%s)\n' "$FLASHINFER_COMMIT" "$FLASHINFER_DIR"
printf '  Heliopause   : %s\n' "$OVERRIDE_DIR"
