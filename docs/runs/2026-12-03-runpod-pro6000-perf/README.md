# 2026-12-03: performance on the RTX PRO 6000 Server Edition (RunPod)

Pod `nnm7cstnc9cyc7`, RunPod EU-RO-1, **RTX PRO 6000 Blackwell Server
Edition (sm_120), driver 595.112.07, 600 W, 2430 MHz max SM clock**, weights
staged from the EU volume (67 GB in 23 s). About 1 h 45 min of pod time.
Distilled recipe, 832×480×121, seed 42, with audio unless noted.

## Where the time went (`LTX_PROFILE=1`, kernel time synced per op)

- **Denoise (bf16):** 6.12 s of kernels against 6.05 s of wall time, so the step is GPU-bound.
  - GEMMs: 3.93 s at 338 TFLOP/s (≈430 TFLOP/s on the 6240×4096×4096 shapes).
  - Attention: 1.17 s.
  - rms_norm: 0.44 s.
- **Video decode:** `conv3d` (implicit-GEMM mma kernel) took 1.92 s of 1.96 s, about 45 ms per call.
- **Audio decode:** generic `conv1d` took 0.28 s of 0.39 s.
- **Prompt:** 35 s per prompt, with Gemma's 24 GB streamed from NVMe on every encode.

## Changes and their measured effect

| change | before → after |
|---|---|
| text encoder resident when the device has room (`auto`; `LTX_TEXT_RESIDENT=0/1`) | prompt 35 s → 0.08 s (load 55 → 85 s, once per process) |
| CUDA small uploads through a pinned ring, no stream sync (≈300 per step) | denoise 6.05 → 5.83 s |
| CUDA conv3d (cin ≥ 64, ≥ 4096 voxels) as chunked im2col + one cuBLAS GEMM per chunk (`LTX_CUDA_CONV=mma` restores the kernel; `LTX_CUDA_CONV_CHUNK_MB`, default 512) | VAE decode 1.993 → 1.786 s (3 repeats each, `ltx vae-bench`) |
| CUDA conv1d (cin ≥ 64, ≥ 1024 outputs) through the same path | audio decode 0.39 → 0.15 s |
| frame-parallel u8 conversion of the decode | decode in `generate` 2.05 → 1.91 s |
| `--attn8 qk8 / pv8` (h3-rs's INT8 Q·Kᵀ / FP8 P·V kernels on the video self-attention; opt-in) | see below |

The im2col path is limited by memory traffic: the column buffer is 27× the input. Its GEMMs total about 0.48 s; im2col is the rest.

`ltx check --backend cuda` passes 198 / 198, including the new conv3d / conv1d
GEMM-path cases (4–5e-3 of the CPU). The GEMM path's full-size decode against
WebGPU has no element off by more than 10 %, the same as the mma kernel.

## Precision options (cuBLASLt choice pinned, `LTX_CUDA_LT_NTH=0`)

| option | denoise | PSNR vs bf16 |
|---|---|---|
| bf16, rerun | 5.83 s | 40.0 dB (the run-to-run floor) |
| `--attn8 qk8` | 5.65 s | 39.4 dB |
| `--attn8 pv8` | 5.53 s | 33.1 dB |
| `--weights mxfp8` | 4.52 s | 30.3 dB |
| `--weights mxfp8 --attn8 pv8` | 4.21 s | 29.9 dB (`fast-mxfp8-pv8.jpg`: same scene and subject, no artifacts) |

- **Fast configuration profile:** 2.36 s of MXFP8 GEMMs at 563 TFLOP/s and 0.29 s of activation quantisation, which Q, K and V each repeat on the same input.
- **Next lever:** fusing QKV would drop two of every three of those quantisations.

## Result (final binary)

| | denoise | decode | audio | total generation |
|---|---|---|---|---|
| first run (2026-12-03, `…-first-real`) | 5.92 s | 2.24 s | 0.39 s | 8.55 s + 35 s prompt |
| bf16 | 5.84 s | 1.91 s | 0.15 s | 7.90 s |
| `--weights mxfp8 --attn8 pv8` | 4.22 s | 1.92 s | 0.15 s | 6.29 s |

- **Single clip:** 6.29 s of generation for 5.04 s of video, an RTF of 1.25.
- **Chain:** strobe's chain, 4 clips with 9-frame overlap in the fast configuration (`fast-chain-4-clips.jpg`), reaches a steady RTF of 1.43. Each continuation takes 0.24 s condition encode + 4.2 s denoise + 1.9 s decode + 0.15 s audio for 4.67 s of new video.
- **Drift:** the subject is kept across 19 s; the framing tightens and the seed heads grow, the same chain drift strobe measured on H200.

## Round 2 (pod `vi151w8a0cq4tj`, same card class, driver and power limit)

| change | before → after |
|---|---|
| im2col3d: 8 voxels per thread, one index decode, 16-byte stores (it ran at ~170 GB/s, compute-bound, not DRAM-bound) | VAE decode 1.786 → 0.967 s (`vae-bench`, 2 repeats; the old mma kernel 1.991 s); full-size decode vs WebGPU still no element off by 10 % |
| `--attn8` on the text cross-attention too (6240 × 1024) | no gain: denoise 4.24 → 4.28 s; dropped |

`ltx check --backend cuda`: 198 / 198.

| | denoise | decode | audio | total generation |
|---|---|---|---|---|
| bf16 | 5.86 s | 1.07 s | 0.15 s | 7.08 s |
| `--weights mxfp8 --attn8 pv8` | 4.24 s | 1.08 s | 0.15 s | **5.47 s** for 5.04 s of video (RTF 1.09) |

- **Fast 4-clip chain:** steady RTF **1.24** (from 1.43). Each continuation takes 0.18 s condition encode + 4.2 s denoise + 1.08 s decode + 0.15 s audio.
- **Where the clip's time goes now:** denoise is 78% of it. The DiT step is GEMM-bound at 563 TFLOP/s in MXFP8.
- **Remaining levers:** fusing the ~1.2 s of small per-layer ops (norms, head splits, gates, activation quantisation), or a 4-bit path.
- **QKV fusion is not worth it yet:** it would save only about 50 ms of activation quantisation per clip, and it needs a strided RMSNorm op.

## Round 3 (pod `fl5dmwti0fbmz3`, 2026-12-04, same card class, driver and power limit)

New opt-ins:
- **`--weights mxfp8-fp4ffn`:** both FFNs run NVFP4 W4A4, made at load by `Nvfp4::quantize`, the activation recipe's encoder. The attention linears stay MXFP8.
- **`LTX_MXFP8_ALL_BLOCKS=1`:** no bf16 edge blocks under the MXFP8 rules.

`ltx check --backend cuda --ops`: 188 / 188, NVFP4 W4A4 cases at 3–4e-3.

All runs use `--attn8 pv8`, with cuBLASLt pinned and seed 42.

| weights | denoise | PSNR vs bf16 |
|---|---|---|
| `mxfp8` | 4.23 s | 29.5 dB |
| `mxfp8`, all blocks | 4.08 s | 28.1 dB |
| `mxfp8-fp4ffn` | 3.86 s | 25.3 dB |
| `mxfp8-fp4ffn`, all blocks | **3.66 s** | 25.6 dB (`fp4ffn-all-blocks.jpg`: same scene, subject and poses, clean) |

- **FP4 GEMMs:** the FFN up / down GEMMs take 0.31 ms per call in W4A4, against 0.57 ms in MXFP8. The profiled GEMMs overall run at 661 TFLOP/s.
- **Fastest single clip:** 3.66 s denoise + 1.08 s decode + 0.15 s audio ≈ **4.9 s for 5.04 s of video**, just under real time on this card.
- **Chain estimate:** about (0.18 + 3.66 + 1.08 + 0.15 + ~0.2) / 4.67 ≈ RTF 1.13. This is an estimate, not measured.
- **Status:** opt-in, not the default. The PSNR drop is a different sample, not visible damage, but it has been checked on one prompt only.
