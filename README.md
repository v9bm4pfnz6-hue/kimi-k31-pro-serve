# kimi-k31-pro-serve

Reproducible build, export, and native serving stack for the active **Kimi K3.1 Pro (EXL3 2-bit)**
production engine on **9× NVIDIA RTX PRO 6000 Blackwell (SM120, 96 GiB each)**:

- **Active production release:** `gb202-tp9-202611290705` (supersedes `gb202-tp9-202611220106`, `gb202-tp9-202611230621`, and `gb202-tp9-202611240125`)
- **Engine:** Native **Flare** (`ignition` + `helios` + `heliopause`) with **FlashInfer / `b12x`** SM120 kernels
- **Parallelism & Context:** **TP9 / DCP9 / PCP9**, 4 concurrent requests, **1,048,576-token** context contract (**1,670,400-token** KV pool = `1,450` pages × `1,152` positions)
- **Precision:** `--online-mxfp8-scope kda-input` (pure BF16 on all 24 DSA layers/indexers, 92 shared experts, 92 routed latent down/up, 69 KDA `o_proj`/`f_b_proj`, PCP9 `q_b`, routers, Layer 0 MLP, embedding, `lm_head`, and MoonViT; only 69 KDA `input` projections use W8A16 MXFP8; all GEMM/MoE activations stay BF16 `A16`), lossless `--prefill-reduction bf16-direct` (FP32 intermediate partial sums), and `B12X_EXL3_ROOFLINE=prefill` hybrid (`W4A16/Trellis` decode at `M<=32` + EXL3 `w2a16` roofline prefill at `M>32`)
- **Speculation & Vision:** **DFlash2** (`k=5`, `--mtp-only`, MXFP8 draft body, shared pure-BF16 `lm_head`, adaptive verification `alpha=1.0`) + pure-BF16 **MoonViT** (`--vision-layout attention-reduction`)
- **Determinism:** Canonical ascending-index intra-rank tie-breaking + L2-coherent cross-CTA reads (`ld_global_cg_u32`) + deferred-reduce barrier fix across `b12x/dsa_indexer` and `candidate_share`/`distributed_topk`

> **Why is the compiled package (`gb202-tp9-202611290705`) not hosted directly?**
> An exported Flare package is **755 GiB**, embeds the sharded/packed model weights and
> host-compiled SM120 CUDA graphs, and is signed with a local development key. No model
> weights, binary packages, or private signing keys are published here. Instead, this
> repository pins the exact source commits, build/export commands, `runtime.toml`, and host
> settings so you can reproduce the package locally from the two public Hugging Face
> checkpoints.

---

## Pinned Production Sources

See [`source-lock.json`](source-lock.json) for the machine-readable lockfile.

| Component | Repository | Branch | Exact Commit SHA |
|---|---|---|---|
| **Flare Recipe (`ignition`)** | [`v9bm4pfnz6-hue/flare`](https://github.com/v9bm4pfnz6-hue/flare) | `k31exl3-tp9-serving-202611290705` | [`4e4fcfe6fcb6d82dfc65e0099ef7b7eb3daf4c1b`](https://github.com/v9bm4pfnz6-hue/flare/commit/4e4fcfe6fcb6d82dfc65e0099ef7b7eb3daf4c1b) |
| **Flare Native CLI / `helios` / `heliopause`** | [`v9bm4pfnz6-hue/flare`](https://github.com/v9bm4pfnz6-hue/flare) | `k31exl3-tp9-serving-cli-20261129` | [`489e7970cda84a972daa49bd20eb8d95c196ed02`](https://github.com/v9bm4pfnz6-hue/flare/commit/489e7970cda84a972daa49bd20eb8d95c196ed02) |
| **FlashInfer / `b12x` SM120 Kernels** | [`v9bm4pfnz6-hue/flashinfer`](https://github.com/v9bm4pfnz6-hue/flashinfer) | `k31exl3-tp9-serving-202611290705` | [`13a696957aa77624dcbf91269df18784c9fbb9f2`](https://github.com/v9bm4pfnz6-hue/flashinfer/commit/13a696957aa77624dcbf91269df18784c9fbb9f2) |

Reference `flare` binary SHA-256 (built from `489e7970` on Ubuntu x86_64, Rust `1.96.0`):
```text
4b5c9507dbffa9a7cce4a6a58bea703e369c291709825a42a9869db899e94655
```

### Public Model Checkpoints (Download Separately)

| Role | Hugging Face Repo | Notes |
|---|---|---|
| **Target Model** | [`local-inference-lab/Kimi-K3.1-Pro-EXL3-2bit`](https://huggingface.co/local-inference-lab/Kimi-K3.1-Pro-EXL3-2bit) | Direct Viterbi 2-bit EXL3 experts derived from `moonshotai/Kimi-K3.1-Pro` (`6d0a0202956796543364d666ab19c6ad1a494ee1`), non-expert tensors preserved byte-for-byte in BF16 (~742 GiB) |
| **Draft Model** | [`RadixArk/Kimi-K3.1-Dflash2-Preview`](https://huggingface.co/RadixArk/Kimi-K3.1-Dflash2-Preview) | Revision `ea257b38a8ee755b65287bb8ccd0938b519ce26b` (~5.2 GiB); auto-downloaded into `paths.hub_cache` during `ignition export` (or place/symlink at `<checkpoint>/dflash2`) |

---

## Requirements

- **9× NVIDIA RTX PRO 6000 Blackwell** (SM120, 96 GiB VRAM each)
- **Storage:** ~1.6 TB free NVMe space (~742 GiB checkpoint + ~755 GiB exported package + staging/prefix cache)
- **RAM:** 256+ GiB host RAM recommended (128 GiB default host prefix cache in `config/runtime.toml`)
- **Reference Toolchain:** Linux x86_64 (`6.8.0-151-generic`), NVIDIA Open Kernel Module `595.99.02`, CUDA `13.4` (`/usr/local/cuda-13.4`), `uv`, Rust `1.96.0` / `cargo`, `git`, `patch` (`uv sync` installs Python `3.12`, PyTorch `2.14.1+cu132`, Triton `3.8.0`).
- **PCIe Relaxed Ordering:** Keep **OFF** (`NVreg_EnablePCIERelaxedOrderingMode=0`) — see [PCIe Relaxed Ordering](#pcie-relaxed-ordering) and [`docs/HOST-TOPOLOGY.md`](docs/HOST-TOPOLOGY.md).

---

## Quickstart

### 1. Clone and Build the Pinned Engine

```bash
git clone https://github.com/v9bm4pfnz6-hue/kimi-k31-pro-serve.git
cd kimi-k31-pro-serve

# Edit paths in config/build.toml and config/runtime.toml to match your storage,
# then clone the three pinned repos, patch PyTorch, and build flare + flare_heliopause:
K31_DATA_DIR=/data/flare-k31 ./scripts/setup.sh
```

### 2. Download the Public Checkpoint

```bash
hf download local-inference-lab/Kimi-K3.1-Pro-EXL3-2bit \
  --local-dir /data/models/Kimi-K3.1-Pro-EXL3-2bit
```

(`RadixArk/Kimi-K3.1-Dflash2-Preview` is fetched automatically by `ignition export`, or you can pre-download it and symlink it to `/data/models/Kimi-K3.1-Pro-EXL3-2bit/dflash2`.)

### 3. Map Your GPU Rank Order (`CUDA_VISIBLE_DEVICES`)

The TP9 collectives expect a **5|4 switch-aligned logical rank layout**:
- Logical pairs `(0,1)` and `(2,3)` + solo rank `8` on **Switch A**
- Logical pairs `(4,5)` and `(6,7)` on **Switch B**

On the reference host, physical GPU 0 is the solo leaf and `(1,2)`, `(3,4)`, `(5,6)`, `(7,8)` are the four `PIX` leaf pairs, so `CUDA_VISIBLE_DEVICES` orders the physical GPUs as **`1,2,3,4,5,6,7,8,0`** (by UUID in production). Check `nvidia-smi topo -m` on your rig and set `CUDA_VISIBLE_DEVICES` accordingly — see [`docs/HOST-TOPOLOGY.md`](docs/HOST-TOPOLOGY.md).

### 4. Export the Signed Native Package

```bash
# Standard 9-GPU PCIe hosts (no Broadcom PEX88096 hardware multicast):
# B12X_PCIE_MCAST defaults to 0 (direct BAR1 P2P + DMA ring, no /dev/mem or extra caps).
K31_CHECKPOINT=/data/models/Kimi-K3.1-Pro-EXL3-2bit \
CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7,8,0 \
./scripts/export.sh
```

> **PEX88096 Hardware PCIe Multicast (optional, reference rig only):**
> If you have a dual Broadcom PEX88096 cascade and have adapted
> [`scripts/pcie-mcast-ctl.py`](scripts/pcie-mcast-ctl.py) to your PCIe BDFs and
> MMIO hole, set `B12X_PCIE_MCAST=1` during export. Otherwise leave `B12X_PCIE_MCAST=0`.

On first export, Ignition automatically generates a local development signing identity
(`development-publisher.json` + `development-signing-key.pem`) beside `config/build.toml`.
Copy `development-publisher.json` beside `config/runtime.toml` (or keep both TOMLs in the
same directory, as in `config/`). At completion, note the printed `Exported cache entry:` path.

### 5. Launch the Native Flare Server

```bash
# On non-Ryzen-9-7950X CPUs, set FLARE_DISABLE_CCD_PIN=1 (see docs/HOST-TOPOLOGY.md).
K31_PACKAGE=/data/flare-k31/packages/models/Kimi-K3.1-Pro-EXL3-2bit/gb202-tp9-YYYYMMDDHHMM \
CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7,8,0 \
FLARE_DISABLE_CCD_PIN=1 \
./scripts/serve.sh
```

Verify health and served model metadata:

```bash
curl -s http://127.0.0.1:8090/health
curl -s http://127.0.0.1:8090/v1/models | jq .
```

---

## Exact Production Export Command, Launch Command, and `runtime.toml`

### Exact Export Command (`gb202-tp9-202611290705`)

```bash
ulimit -n 65536
export CUDA_VISIBLE_DEVICES="1,2,3,4,5,6,7,8,0"   # physical GPU UUIDs in this order on reference rig
export PYTHONPATH="$SRC/python_override:$SRC/recipe:$SRC/flashinfer:$SRC/flashinfer/flashinfer/experimental/b12x/_compat"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export B12X_PCIE_MCAST=1          # set 0 on non-PEX88096 rigs!
export B12X_EXL3_ROOFLINE=prefill
export B12X_EXL3_PREFILL_MODE=w2a16
export B12X_W4A16_PREFILL_FUSED_SUM=1
export B12X_TRELLIS_DECODE_MMA=1

cd "$SRC/recipe"
.venv/bin/ignition export /path/to/Kimi-K3.1-Pro-EXL3-2bit \
  --repo-id local-inference-lab/Kimi-K3.1-Pro-EXL3-2bit \
  --config /path/to/config/build.toml \
  --gpus 0-8 \
  --context-parallel-size 9 \
  --prefill-context-parallel-size 9 \
  --max-concurrency 4 \
  --image-concurrency 4 \
  --prefill-chunk-size 4608 \
  --prefill-graph-capacities 128,256,512,1024,2048,2560,3072,3584,4096,4608 \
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
  --vision-layout attention-reduction
```

### Exact Native Flare Launch Command (`gb202-tp9-202611290705`)

```bash
ulimit -n 65536
export CUDA_VISIBLE_DEVICES="1,2,3,4,5,6,7,8,0"   # physical GPU UUIDs in this order on reference rig

./flare run /path/to/packages/models/Kimi-K3.1-Pro-EXL3-2bit/gb202-tp9-YYYYMMDDHHMM \
  --config /path/to/config/runtime.toml \
  --gpus 0,1,2,3,4,5,6,7,8 \
  --served-model-name Kimi-K3.1-Pro \
  --publisher-keys /path/to/config/development-publisher.json \
  --dangerously-approve-key "<SHA256_OF_YOUR_LOCAL_DEVELOPMENT_PUBLIC_KEY>" \
  --dangerously-accept-publisher local-development \
  --trust-store /path/to/config/trust.toml \
  --host 127.0.0.1 \
  --port 8090 \
  --prefill-graph-capacities 128,256,512,1024,2048,2560,3072,3584,4096,4608 \
  --mtp-adaptive-verification-alpha 1.0
```

### `config/runtime.toml` (Active Production Settings)

```toml
[server]
host = "127.0.0.1"
port = 8090

[memory]
reserve = "384M"

[preparation]
compile_workers = 9
autotune_effort = "default"

[paths]
hub_cache = "/data/flare-k31/hub"
kernel_cache = "/data/flare-k31/kernels"
package_cache = "/data/flare-k31/packages"
export_staging = "/data/flare-k31/staging"
prefix_cache = "/data/flare-k31/prefix-kda-input-dflash2-det-v13"
cuda = "/usr/local/cuda-13.4"

[prefix_cache]
message_checkpoints = "coalesced"
memory = "128G"
disk_limit = "160G"
```

---

## PCIe Relaxed Ordering

**PCIe Relaxed Ordering was OFF (`NVreg_EnablePCIERelaxedOrderingMode=0`)** for both the
earlier `gb202-tp9-202611220106` `137.74 tok/s` single-request run and the current
`gb202-tp9-202611290705` deployment. Testing `NVreg_EnablePCIERelaxedOrderingMode=1` on
our AM5 + dual-PEX880xx rig yielded `0.99×–1.02×` on P2P collectives, `-14.2%` on
`ring9_bidir`, and severe GPU→Host D2H / CUDA-event reordering (`CompletionRecord` tearing
and negative `cudaEventElapsedTime`). Full details are in [`docs/HOST-TOPOLOGY.md`](docs/HOST-TOPOLOGY.md).

---

## Qualification & Benchmarks

Full verified qualification results (9K/36K 80/80 lookup, 8/8 native gates, 4/4 pure-BF16
MoonViT vision, 1,670,400-token KV pool, and historical comparison against
`gb202-tp9-202611220106` / `202611230621` / `202611240125`) are documented in
[`docs/QUALIFICATION-AND-BENCHMARKS.md`](docs/QUALIFICATION-AND-BENCHMARKS.md).

## License & Attribution

Scripts and documentation in this repository are licensed under Apache 2.0 ([`LICENSE`](LICENSE)).
See [`NOTICE.md`](NOTICE.md) for upstream software and model checkpoint attributions.
