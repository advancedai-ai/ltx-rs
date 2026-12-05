# 2026-12-05 RunPod RTX PRO 6000: the HDR IC-LoRA and the Slow-Motion LoRA

Two pods (`ltx-rs-r6`, `ltx-rs-r7`), RTX PRO 6000 Blackwell Server Edition
(sm_120, 600 W, driver 595.112.07), EU-RO-1. `ltx25` is staged from the EU
volume `bz0ofkfx45`. The two LoRA trees come from R2 (`fv-weights`):
- `ltx25-ic-lora-hdr` @ d634dfb (LoRA + scene embeddings, 1.32 GB);
- `ltx25-lora-slowmo` @ 68f4fab (0.65 GB).

Both were fetched with `r2-fetch.py` from a presigned plan (1.98 GB in 23 s).
Lightricks approved access to both gated repos on 2026-12-05. All runs use
bf16 weights. Cost about $0.75.

## HDR (`ltx hdr`)

```
ltx hdr --model-dir ltx25 --scene-emb ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors \
  --lora ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors --reference sdr.y4m --seed 42 --out hdr
```

- **Source:** the SDR source is the 2026-12-04 `t2v` clip (fox in a birch
  forest, 832×480, 48 frames after an mp4 round trip, so 41 are used). The
  sheets show one frame every 12 (`sdr.jpg`).
- **First run (r6), the pipeline's 768×512 default:** the source was cropped
  on the right and reflect-padded at the bottom, and the mirror band is
  visible (`hdr-768x512.jpg`). `ltx hdr` now defaults its canvas to the
  reference's own size, floored to 32 / 8k + 1 (`hdr_canvas`). This follows
  the model card, which says the adapter runs at the source resolution.
- **Second run (r7), 832×480×41:**
  - denoise 4.41 s (8 steps, 0.55 s/step), decode 0.61 s;
  - load 64 s for the DiT; no text encoder (the scene embeddings replace it).
- **Output** (`hdr.jpg`, the sRGB preview: clip, sRGB OETF):
  - The frames follow the source exactly, with the same scene and motion.
  - The snow and the backlit fur are pushed above 1.0: the linear `.npy` has
    a median of 0.14, a p99 of 35.6 and a peak of 55.1, with 29 % of the
    values above 1.
  - The values have not been compared with diffusers' `LTX2HDRPipeline` on
    real weights. The tiny model matches it at ≤ 1.8e-5 (`parity_ic.rs`).
- **Seam keyframes are not implemented.** The model card describes them for
  Lightricks' `ltx_pipelines.hdr_ic_lora`: 1-frame SDR guides at 0.95 plus
  generated HDR slots at the segment borders. ltx-rs follows diffusers'
  `LTX2HDRPipeline` instead.

## Slow motion (`ltx generate --lora`)

```
ltx generate --model-dir ltx25 --cond bird.png --motion-speed 0.2 \
  --lora ltx-2.5-22b-lora-slow-motion-control-1.0.safetensors \
  --prompt "A hummingbird hovers at a red flower in a sunlit garden, wings beating, static camera" \
  --frames 121 --seed 7 --out sm
```

- **Setup:** I2V from a hummingbird frame (frame 60 of 2026-12-04's
  `dfr-lora`, scaled to 832×480). Speed 0.2 means a 5× slow motion: RoPE time
  at 120 fps, playback at 24 fps. The prompt has no speed words, as the card
  asks. The same command without `--lora` is the comparison.
- **Timing:** denoise 5.88 s with the LoRA and 5.87 s without it (8 steps),
  decode 1.08 s. The LoRA merges at load.
- **With the LoRA** (`slowmo.jpg`, one frame every 20; `slowmo-crop.jpg`,
  frames 60–63): the bird stays at the flower. The wingbeat is sharp and
  advances a little per frame, like high-speed footage.
- **Without the LoRA** (`slowmo-nolora.jpg`, `slowmo-nolora-crop.jpg`): the
  bird drifts up and away from the flower, and the wings are ghosted. This
  is the smearing the card describes for a high motion fps without the
  LoRA.
- **Frame-to-frame change:** the mean |Δframe| (luma) is 2.29 with the LoRA
  and 2.38 without. The difference shows in the look, not in this number.
- **CLI change:** `generate --lora FILE[:S]` is new in this round. It merges
  the LoRA into the DiT, and into the connectors when the file has that
  half.
