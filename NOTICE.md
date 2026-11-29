# Third-Party Notices & Provenance

This repository contains build, export, serving, and host-configuration recipes
for running **Kimi K3.1 Pro (EXL3 2-bit)** with the native **Flare** engine and
**FlashInfer / b12x** SM120 kernels on nine NVIDIA RTX PRO 6000 Blackwell GPUs.

**No model weights, exported Flare packages, signing private keys, or serving
credentials are included in this repository.**

## Upstream Software Components

1. **Flare (`ignition`, `helios`, `heliopause`, `flare` CLI)**
   - Upstream origin: `https://github.com/voipmonitor/flare` (incorporating
     NVIDIA Hyperflare Inference / Flare community work)
   - Pinned forks published for this deployment:
     - Recipe / preparation: `https://github.com/v9bm4pfnz6-hue/flare`
       branch `k31exl3-tp9-serving-202611290705` (`4e4fcfe6fcb6d82dfc65e0099ef7b7eb3daf4c1b`)
     - Native CLI / runtime / Heliopause: `https://github.com/v9bm4pfnz6-hue/flare`
       branch `k31exl3-tp9-serving-cli-20261129` (`489e7970cda84a972daa49bd20eb8d95c196ed02`)
   - License: Apache License 2.0 (see upstream `LICENSE`, `NOTICE`, and
     `THIRD_PARTY_NOTICES.md`)

2. **FlashInfer (`b12x` SM120 kernels & PCIe collectives)**
   - Upstream origin: `https://github.com/local-inference-lab/flashinfer`
     (forked from `flashinfer-ai/flashinfer`)
   - Pinned fork published for this deployment:
     - `https://github.com/v9bm4pfnz6-hue/flashinfer`
       branch `k31exl3-tp9-serving-202611290705` (`13a696957aa77624dcbf91269df18784c9fbb9f2`)
   - License: Apache License 2.0 (see upstream `LICENSE`)

## Model Checkpoints (Fetched Separately)

1. **Base Target Checkpoint:** `local-inference-lab/Kimi-K3.1-Pro-EXL3-2bit`
   - Derived from `moonshotai/Kimi-K3.1-Pro` (revision `6d0a0202956796543364d666ab19c6ad1a494ee1`)
   - Direct Viterbi 2-bit EXL3 expert codes/scales with source non-expert
     tensors preserved byte-for-byte in BF16.
   - Consult the upstream Hugging Face model cards for the applicable Kimi
     K3.1 Pro license terms.

2. **Speculative Draft Checkpoint:** `RadixArk/Kimi-K3.1-Dflash2-Preview`
   - Revision pinned in recipe: `ea257b38a8ee755b65287bb8ccd0938b519ce26b`
   - Consult the upstream Hugging Face model card for license terms.
