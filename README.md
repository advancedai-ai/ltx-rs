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

## Weights

`ltx weights` knows which trees each recipe reads (`crates/ltx-cli/src/weights.tsv`,
pinned revisions) and fetches them with weights-rs (parallel ranges, resume,
SHA-256 for LFS files, a disk check first) into `DIR/<tree>/`, the volume's
layout. Lightricks' repos are gated: accept the licence on the Hub and set
`HF_TOKEN` (sent as a header, never logged).

```bash
ltx weights list                                # trees and what each recipe needs
ltx weights -v distilled --dir /w               # what is on disk (no network)
ltx weights fetch -v distilled --dir /w         # from the Hub
ltx weights fetch -v dfr --dir /w --plan plan.json   # through a presigned R2 plan
ltx weights verify --dir /w
ltx generate --model-dir /w/ltx25 …             # the extras are found at /w/ltx25-extras
```

A plan (h3-rs `scripts/weights/plan.py TREE… > plan.json`, run where the R2
credentials are) is a JSON object of `fv-weights` keys to presigned URLs; the
trees it holds come from R2, the rest from the Hub.
