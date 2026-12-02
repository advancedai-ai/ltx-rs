# ltx-rs

LTX-2.5 (Lightricks' 22B audio-video DiT, `Lightricks/LTX-2.5-Diffusers`) in
Rust, on one op vocabulary with three backends: the CPU reference, WebGPU
(wgpu) and CUDA. It has the same layout as
[h3-rs](https://github.com/zaitrarrio/h3-rs) and
[fastwan-rs](https://github.com/zaitrarrio/fastwan-rs), and the recipes
(distilled single stage, chained clips) come from strobe's `ltx25` lane.

| crate | contents |
|---|---|
| `ltx-core` | the `Backend` op vocabulary, quantized formats, safetensors loading, LoRA merging |
| `ltx-cpu` | the f32 reference backend (ground truth) |
| `ltx-wgpu` | WebGPU kernels (WGSL) |
| `ltx-cuda` | CUDA kernels (NVRTC) + cuBLAS(Lt) |
| `ltx-model` | the LTX-2.5 models written once against `Backend`, plus the backend conformance checker |

Status: work in progress. See `CLAUDE.md` for what is true now.
