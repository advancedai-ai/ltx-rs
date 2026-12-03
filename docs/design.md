# ltx-rs design

## Why this shape

strobe's `ltx25` lane runs LTX-2.5 through diffusers on an H200: 85.9 GB
peak, a ~220 s `torch.compile` warm-up per process, and pins that the live
image cannot carry (transformers 5.15, diffusers `main@654dac88`). h3-rs and
fastwan-rs show the alternative for MiniMax H3 and Wan: one Rust binary, one
op vocabulary, CPU / WebGPU / CUDA backends, weights read as stored. ltx-rs
applies that layout to LTX-2.5 and keeps strobe's recipes.

## Layers

```
ltx-cli      ltx check | plan | generate | chain        (CLI, media I/O)
ltx-model    dit · connectors · vae · audio_vae · vocoder · pipeline · check
ltx-text     Gemma 4 text encoder + tokenizer
ltx-core     Backend (op vocabulary) · quant · weights · lora · export
             schedule · plan (geometry, conditioning) · chain · stitch
ltx-cpu / ltx-wgpu / ltx-cuda   the three Backend implementations
```

The backend crates are h3-rs's at dbf374b (which forked fastwan-rs's). They
carry ops LTX does not use (VSA, NVFP4); dropping them would edit three
backends for no gain, and keeping them keeps an op fix portable both ways.

## The model, in the order a clip runs

| component | reference | bf16 on disk |
|---|---|---|
| Gemma 4 text encoder (48 layers, 3840) | transformers `Gemma4Unified…` | 23.9 GB |
| text connectors (49 stacked states → 4096 video / 2048 audio context, 128 registers, 8 + 8 layers) | `pipelines/ltx2/connectors.py` | 6.3 GB |
| DiT, 48 audio-video blocks (video 32×128, audio 32×64) | `transformer_ltx2.py` | 38.0 GB |
| video VAE (32× spatial, 8× temporal, 128-ch latent) | `autoencoder_kl_ltx2.py` | 1.45 GB |
| audio VAE (8 × 16 mel latent) | `autoencoder_kl_ltx2_audio.py` | 0.11 GB |
| vocoder + bandwidth extension (16 → 48 kHz stereo) | `pipelines/ltx2/vocoder.py` | 0.26 GB |

The prompt enhancer (10.2 GB, Gemma 4) is optional and unused by the
released recipe (`enable_prompt_enhancement` defaults off); strobe skips its
download. The DFR, diffusion-decoder, temporal-upsampler and duration-head
components are later work.

## Decisions

- **Per-token timesteps.** The DiT takes a timestep per video token:
  conditioning tokens carry `t·(1 − mask)` = 0. Modulation goes through
  h3-rs's `ModTable` (a small table of distinct timesteps and a per-row
  index), so a conditioned step costs the same as an unconditioned one.
- **Velocity sign.** LTX's `x0 = x − σ·v` is the opposite of H3's; the
  sampler steps `x ← x + (σ' − σ)·v` and blends `x0` back to the clean
  latents on conditioned rows before converting to a velocity, as
  `LTX2ConditionPipeline` does.
- **Chained clips are host code.** `ltx_core::chain::run_chain` is strobe's
  loop: conditioning on the previous clip's last 9 frames at latent index
  0, dropping the 9 re-generated frames, pacing on the slowest recent full
  cycle. `ClipAudioStitcher` level-matches and crossfades the audio seams.
  Both are model-independent and tested on the CPU with a fake clock.
- **Parity before speed.** Every module matches a tiny-config PyTorch
  fixture on the CPU backend before any kernel work. GPU backends are
  trusted only through `ltx check` on that hardware.
