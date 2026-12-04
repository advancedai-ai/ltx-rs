# 2026-12-04 RunPod RTX PRO 6000: the rest of LTX-2.5 on real weights

Two pods (`ltx-rs-r4`, `ltx-rs-r4b`), RTX PRO 6000 Blackwell Server Edition
(sm_120, 600 W, driver 595.112.07, 97.9 GB), EU-RO-1. The `ltx25` and
`ltx25-ic-lora-ingredients` trees are staged from the EU volume `bz0ofkfx45`.
The new `ltx25-extras` tree comes from R2 (`fv-weights`, 426936f8: duration
head, prompt enhancer + processor, diffusion decoder, temporal latent
upsampler), fetched with fastvideo-rs's `r2-fetch.py` from a presigned plan in
16 s (11.34 GB, 720 MB/s, 0 bad parts). Binary built from
`claude/friendly-bohr-fqbbiz` at 6c5b005 (`--features cuda,wgpu`). All runs
use bf16 weights and the distilled recipe unless stated. Cost about $1.55, plus about $0.45 for the third pod.

## Checks

`ltx check --backend cuda`: **214 / 214** at 3e-2 (`check-cuda.txt`). This
includes the round's new kernels:
- `attention_grouped` (IC mask)
- `tone_map`
- `neighborhood_attention` (the diffusion decoder's 3-D window)
- the audio-encoder, upsampler-mode and tiny diffusion-decoder model cases
  (1.1e-2 to 1.2e-2).

## Clips

Each sheet is one frame per second, 832×480 unless stated.

| Run | Command | Result |
|---|---|---|
| `t2v.jpg` | `generate --enhance-prompt`, no `--frames` | The enhancer (Gemma 4 E2B, greedy, loaded 4.3 s, ran 3.4 s) expands the prompt sensibly. The duration head predicts 2.25 s → 49 frames. Denoise 2.43 s, decode 0.49 s. Clean, on prompt. |
| `i2v.jpg` | `generate --enhance-prompt --cond frame.png` | I2V enhancement goes through the vision tower: the enhanced prompt describes the frame (fox, birch forest, warm light) and the asked action. The frame is re-compressed at CRF 18 in 0.10 s. Denoise 5.83 s for 121 frames. Clean: starts on the frame, the fox stops and lowers its muzzle. |
| `i2v-slow.jpg` | same, `--motion-speed 0.5`, no enhancer | Same timings; the fox walks visibly slower. The Slow-Motion LoRA itself is gated (not tested). |
| `two-stage-adain.jpg` | `generate --two-stage --adain-factor 0.5 --tone-map 0.5` | 896×512, 11 steps, denoise 4.37 s. Clean. |
| `dd.jpg` | `generate --diffusion-decode` | Diffusion decoder (1 step, x0) **26.5 s** against the VAE's 1.1 s. Clean and sharper. The CUDA `neighborhood_attention` kernel is the simple one (no tensor cores, 11³ window at about 3M tokens), so this is where the time goes. |
| `dfr.jpg` | `dfr` (stage 1 608×352 → ×2 → stage 2 1216×704, keyframe slots at 24…120) | 11 DiT steps, total 15.9 s after load. Clean. |
| `dfr-r1.jpg` | `dfr --rounds 1` (the real temporal upsampler) | 241 frames at 48 fps, 1216×704, 19 steps, total 43.8 s (round 25.7 s). Clean, smooth (sheet: frames 100–105). The detailing IC-LoRA (Pixel-Spatial-Upscaler) is gated, so it is not used. |
| `dfr-lora.jpg` | `dfr --lora pixel-spatial-upscaler-x2:0.5`, `LTX_TEXT_RESIDENT=0` (third pod, `ltx-rs-r5`; the LoRA from R2 `ltx25-ic-lora-upscaler`, 0.33 GB in 5.4 s) | The docs' detailing pass: a second bf16 DiT with the LoRA merged (loaded in 51.5 s) runs stage 2. Peak **87.1 GB**, so it fits with the text encoder streamed (36.5 s for the prompt). Total 52.4 s after load, against 15.9 s without the LoRA; the extra time is the streamed prompt. Clean and sharp. |
| `acond.jpg` | `generate --cond-audio t2v.wav --noise-scale 0.5` | A **misuse**: `noise_scale` is every token's initial noise level (diffusers' semantics), so fresh video at 0.5 under a ladder from σ = 1 comes out washed out. |
| `acond2.jpg` | `generate --cond-audio t2v.wav --sigmas stage2` | The proper use (a ladder starting below 1, noise scale = σ₀). 126 audio latent frames, 3 steps, denoise 2.19 s. Clean. |
| `ic.jpg` | `ic --lora ingredients --reference t2v.y4m` | A scene video as the reference: the output reproduces it, not the prompt's frozen lake. The Ingredients LoRA is trained on reference sheets. |
| `ic-sheet.jpg` | same, reference = a full scene frame | Same: copies the forest. |
| `ic-sheet2.jpg` | same, reference = the fox cut out on white (`sheet.png`) | Keeps the subject and follows the prompt (ice, running), but keeps the sheet's white surround all clip long. Not compared with diffusers on real weights. On the tiny model the pipeline matches diffusers at 6e-7. |

IC denoise is 1.08 s/step with a 49-frame video reference and 0.75 s/step with
an image reference. Every pod start loads the 22B DiT plus the 24 GB resident
text encoder in 84–108 s from the staged disk.

## Not run

- HDR and Slow-Motion-Control: their LoRA repos are gated. They still answer
  "not in the authorized list" (HTTP 403) after the Pixel-Spatial-Upscaler
  repo opened.
- `ltx decode --dump`.
