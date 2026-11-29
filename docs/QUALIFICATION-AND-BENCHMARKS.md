# Qualification, Benchmarks, and Release Lineage

All qualification gates and matched package benchmarks below were measured on the
reference 9× RTX PRO 6000 Blackwell host under a **uniform 250 W work power cap
across all 9 GPUs** (persistent VF offsets `+200` core / `+6000` memory, clocks
locked at `3285 MHz` graphics / `17001 MHz` memory, unless explicitly noted
otherwise). Do not compare measurements taken at different power limits or VF
offsets as if clocks were identical.

## 1. Active Production Release: `gb202-tp9-202611290705` (2026-11-29)

### Architecture & Resource Footprint
- **Model:** Unlooped 93-layer `Kimi-K3.1-Pro-EXL3-2bit` + `DFlash2` (`k=5`, `--mtp-only`, MXFP8 draft body, shared pure-BF16 `lm_head`) + pure-BF16 MoonViT (`--vision-layout attention-reduction`)
- **Parallelism:** TP9 + **DCP9 + PCP9** (`1,152` tokens/page)
- **Precision Contract:**
  - `--online-mxfp8-scope kda-input`: pure BF16 on all 24 DSA layers/indexers, 92 shared experts, 92 routed latent down/up, 69 KDA `o_proj`/`f_b_proj`, PCP9 `q_b`, routers, Layer 0 MLP, embedding, `lm_head`, and MoonViT; only the 69 KDA `input` projections use W8A16 MXFP8; all GEMM/MoE activations stay BF16 (`A16`).
  - Lossless `--prefill-reduction bf16-direct` (FP32 intermediate partial sums on every hop).
  - `B12X_EXL3_ROOFLINE=prefill` hybrid: PROD `W4A16/Trellis` decode at `M<=32` + EXL3 `w2a16` roofline prefill at `M>32`.
  - Deterministic canonical ascending-index intra-rank tie-breaking across `b12x/dsa_indexer` (`13a696957`, including L2-coherent `ld_global_cg_u32` cross-CTA reads and deferred-reduce sync fix) and `ignition/components/{candidate_share,distributed_topk}.py` (`4e4fcfe6`, `semantic_version=2`).
- **Package Size & Pool:**
  - Exported package size: `755 GiB` on disk (deduplicated against `blobs/`)
  - Rank 0 fixed device allocations: `89.05 GiB` (`95,619,645,440` bytes total device allocation, `1,336` allocs, `54` CUDA graphs/rank, `1,828` kernels in `1,724` modules)
  - KV Pool: **1,450 pages × 1,152 positions = 1,670,400 KV positions** (`43` shared snapshot slots; 1,048,576-token max sequence contract, 4 concurrent requests)
  - Cold native `Prepare execution` load time: **`13.9 s`**

### Qualification Results (`gb202-tp9-202611290705`, 250 W Work Cap)
- **Native 1,048,576-token contract:** PASS (`1,450 × 1,152 = 1,670,400` KV tokens)
- **Exported long-context retrieval lookup:**
  - 9,072 tokens: **80/80 exact** (`mean p = 0.998634`, `0` below `0.5`, feed `4.67 s`)
  - 36,072 tokens: **80/80 exact** (`mean p = 0.998380`, `0` below `0.5`, feed `18.36 s`)
- **Native gate table:** **8/8 PASS** (`arithmetic`, `coding`, `tool-call`, `tool-result`, `structured`, `concurrency 4/4`, `smoke`, `speculation` `227/344` accepted) + `prefix-reuse` (`9,902` cached tokens)
- **Vision (pure-BF16 MoonViT):** **4/4 PASS** (`Red`, `Blue`, `Green`, `Yellow`)
- **Suffix probe:** **15/15 PASS**
- **Scheduler non-poisoning single-launch probe:** `4,608` tokens (`1` launch, `2.185 s`) and `4,096` tokens (`1` launch, `2.008 s`) unchanged before and after an `18,432`-token prompt
- **Native Korean 250 W decode bench:**
  - `short-ko`: `86.7 tok/s` (`d1 = 65.6%`)
  - `10k-ko-cold`: `93.0 tok/s` (`d1 = 69.6%`)
  - `10k-ko-warm` (`7,251/7,251` cached): `86.5 tok/s` (`top_p=0.95`) / `91.4 tok/s` (`top_p=0.85`)
- **Live gateway prefix replay (15.6K Korean):** `15,590/15,590` (`100%` cache hit), `2.434 s` warm vs `10.863 s` cold

### Known Untested Scope
- Cold exact 1,048,576-token end-to-end request has not been executed on this package (the 1M native capacity contract and 1.67M KV pool allocation were verified).
- Multi-image concurrent stress load beyond single-image fixtures has not been run under the current power profile.

## 2. Historical Release Progression (Why `gb202-tp9-202611290705` Supersedes `gb202-tp9-202611220106`)

All matched package benchmarks below were measured at the **250 W work cap**:

| Package ID | Date | Key Changes | KV Pool | Matched 250 W Benchmark Highlights |
|---|---|---|---|---|
| `gb202-tp9-202611220106` | 2026-11-22 | TP9/DCP3/PCP9, `--online-mxfp8` (`all`), Wave 1 scheduler fix, hybrid Trellis decode MoE, `Mxfp8A16Gemv` V2, SM-capped AttnRes, **PCIe RO=0**, `+250/+6000` | `2,901 × 384 = 1,113,984` tok (`89` graphs) | 26-run C1 decode: **`137.74 wall tok/s`** (`137.80 gpu tok/s`); C4 burst `207.38 gpu tok/s`; `prefill-4608` `1.919 s` |
| `gb202-tp9-202611230621` | 2026-11-23 | Hardware unlock + Broadcom PEX88096 24-port PCIe multicast (`rsag_mcast` v4, DCP v2, DMA mcast-AG), **PCIe RO=0**, `+200/+6000` | `2,854 × 384 = 1,095,936` tok (`89` graphs) | 26-run C1 decode: **`140.98 wall tok/s`** (`141.11 gpu tok/s`, `+2.35%`); C4 burst **`220.67 wall tok/s`** (`+6.17%`); `prefill-4608` `1.862 s` |
| `gb202-tp9-202611240125` | 2026-11-24 | Upgraded precision to **`--online-mxfp8-scope kda-input`** (pure BF16 everywhere except 69 KDA input), **DCP9 + PCP9**, `B12X_EXL3_ROOFLINE=prefill` hybrid, `bf16_gemv` v17, DFlash2 `k=5` `--mtp-only` MXFP8 body, BAR1-first mcast alloc, **PCIe RO=0**, `+200/+6000` | **`1,450 × 1,152 = 1,670,400` tok** (`+52.4%`, `54` graphs) | 26-run C1 decode: **`127.0 tok/s`** (`3.38 tok/round`; `top_p=0.95` long+16K **`131.4 tok/s`** beating `p21` `130.8 tok/s`; peak warm reasoning **`168.0 tok/s`**; Korean 10K warm `93.9 tok/s`) |
| **`gb202-tp9-202611290705`** *(current production)* | 2026-11-29 | Adds deterministic canonical tie-breaking in `b12x/dsa_indexer` (`13a696957`) + `candidate_share`/`distributed_topk` (`4e4fcfe6`), L2-coherent `ld_global_cg_u32` cross-CTA reads, deferred-reduce sync fix | **`1,450 × 1,152 = 1,670,400` tok** (`54` graphs) | Same pure-BF16 `kda-input` + DCP9/PCP9 + DFlash2 stack; 80/80 at 9K & 36K, 8/8 native gates, 4/4 vision, Korean 10K cold `93.0 tok/s` / warm `91.4 tok/s` (`top_p=0.85`) |

> Note: Moving from `gb202-tp9-202611220106` / `202611230621` (`all` MXFP8 + DCP3) to
> `gb202-tp9-202611240125` / `202611290705` (`kda-input` pure BF16 + DCP9 + PCP9)
> intentionally traded a small amount of short-prompt MXFP8 decode speed for much
> higher precision (pure BF16 on all DSA layers/indexers, shared experts, routed
> latents, KDA `o_proj`/`f_b_proj`, `lm_head`, and MoonViT), **+52.4% larger KV pool
> (`1.67 M` tokens)**, deterministic DSA top-k tie-breaking, and faster long-context
> `top_p=0.95` throughput (`131.4 tok/s` vs `130.8 tok/s`).
