# R9700 HIP prefill branch (`r9700-prefill`)

This branch carries seven HIP prefill patches for `maya-nemochonk` on top of PR #1854 (`62b45174`), targeting AMD RDNA 4 (`gfx1201`) with host-RAM expert offload. Upstream PR #1876 (`rdna4-nemochonk-wmma-operands`) contains only Patch 1 and stays separate.

## Patches in this branch

1. **RDNA 4 half-row WMMA operand loads** (same patch as PR #1876): loads only each lane's 8-element half instead of 16 elements plus lane-dependent select chains, while keeping `gfx1100` machine code identical.
2. **Prefill MoE timing and fixed stage split**: adds per-phase prefill timing to `MAYA_NC_FLOW_STATS=1` and `MAYA_NC_STAGE_FRAC` for deterministic parity checks.
3. **Pinned RAM expert DMA**: aligns large RAM arenas to 2 MiB (`MADV_HUGEPAGE`), registers them up to `MAYA_NC_RAM_PIN_GB` (default 40 GiB on HIP), and DMAs staged experts directly without a CPU bounce copy.
4. **Deeper VRAM staging ring with VRAM-headroom fallback**: makes the ring runtime-configurable (HIP default `3x32`) with GPU-side event waits; when free VRAM is below the requested ring plus the 96 MiB guard, the ring shrinks (batch then banks) down to `2x2` instead of silently turning staging off.
5. **Allow `MAYA_NC_BATCH_MAX` up to 4096 on HIP**: opt-in cap bump matching CUDA; default remains 2048.
6. **`q8` KV in HIP WMMA MQA and indexer kernels**: templates the three HIP WMMA kernels over `f16`/`q8` KV cache, including `run_sparse_attn_core` (multi-GPU and fallback sparse attention), with `MAYA_NC_NO_HIP_WMMA_MQA=1` and `MAYA_NC_NO_HIP_WMMA_IDX=1` fallbacks.
7. **Wide MXFP4 WMMA kernels for offloaded experts**: uses the `128x64` up and `64x128` down kernels for VRAM and staged experts when `T >= 512` (`MAYA_NC_NO_MOE_64X64=1` restores `64x32`).

## Measurements and verification

Measured on a single Radeon AI PRO R9700 32 GB (`gfx1201`), ROCm 7.2.4, Linux, 12 EPYC CPU threads, Mistral 5 Nano `Maya-L` MXFP4 (`--reserve-gb 0.5 --expert-cache auto --prefill-chunk 4096`, `MAYA_NC_BATCH_MAX=4096`):

| Setup | Prompt | v1.2.28 | This patch series |
|---|--:|--:|--:|
| `128K f16` | 8K | 700–720 tok/s | 2,275–2,291 tok/s |
| `128K f16` | 32K | 690 tok/s | 2,132 tok/s |
| `256K q8` | 8K | 514–526 tok/s | 1,955–1,958 tok/s |
| `256K q8` | 32K | 476 tok/s | 1,801 tok/s |

- **Decode:** unchanged (`49.8–50.0` tok/s plain, `76–92` tok/s MTP).
- **Load and pinning:** `27.6 GiB` of RAM experts pinned in `0.28 s` (`bounce_ms=0`, `bank_wait_ms=0`), warm load `9 s`.
- **Parity and smoke:** mean full-vocabulary KL against v1.2.28 is `0.0011` (`f16`) and `0.0014` (`q8`), within v1.2.28's own run-to-run variance (`0.0011` / `0.0019`); 16/16 functional smoke checks passed.
- **Review hardening edits (Patches 4 and 6):** the tight-VRAM ring shrink and `run_sparse_attn_core` `q8` WMMA path were verified with a clean `gfx1201` HIP build and `python3 tools/check_hip_compat.py`; they do not alter the single-GPU `--reserve-gb 0.5` path measured above and were not separately re-benchmarked on GPU.

## Not tested

- CUDA and SYCL builds (Patches 2–4 touch shared host code).
- RDNA 3 hardware (Patch 1 alone was verified to leave `gfx1100` ISA unchanged).
- Multi-GPU / tensor-parallel setups and contexts above 256K.
