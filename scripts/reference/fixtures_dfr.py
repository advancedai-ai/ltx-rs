"""End-to-end parity fixture for LTX-2.5's DFR pipelines (diffusers 0.43.0
`LTX2DFRPipeline` + `LTX2DFRTemporalRefinePipeline`), composed as the
"Diffusion Fidelity Rendering" recipe of diffusers' LTX-2 docs, on the tiny
components the other fixtures hold (configs from `fixtures_pipeline.py`,
the spatial latent upsampler from `fixtures_upsampler.py`; both scripts'
`build()` are reused, and the upsampler's weights are checked against the
committed `latent_upsampler_tiny.safetensors`).

The ×2 temporal latent upsampler is a stub (`TemporalStub`, the Rust test
repeats it): frame 2k = x[k], frame 2k + 1 = (x[k] + x[k + 1]) / 2, then
`0.9·y + 0.05`, i.e. `[c, 2F − 1, H, W]` like the real model after it drops
its first frame. No IC-LoRA (the tiny DiT has no adapter): stage 2 and the
epilogue still pass the reference latent.

The chain (seed 5, the prompt of `fixtures_pipeline.py`):

  stage 1   64×64, 41 frames at 24 fps (canvas 49, slots at 24 and 48),
            sigmas [1.0, 0.9875, 0.725, 0.421875]; conditions: one uint8
            48×80 still at index 0 (crf 0, cover-resize + crop) and 3
            frames at index −1, strength 0.8 (trimmed to one pixel frame).
  stage 2   128×128 from the ×2 spatially upsampled video and slots, the
            stage-1 audio, the stage-1 latent as reference, STAGE_2 sigmas.
  round 1   temporal refine, 2 tiles, TEMPORAL_ROUND sigmas, eta 0.5.
  round 2   4 tiles (source_seconds fixed at stage 1's 49 / 24).
  epilogue  256×256 from the upsampled round-2 video, generate_slots
            False, guidance keyframes rebuilt through RGB
            (`rebuild_epilogue_keyframes`: decode, Pillow LANCZOS ×2,
            encode), the round-2 latent as reference, frozen audio,
            `epilogue_tiles(…, 4, seams of round 2's input)`, STAGE_2.
  decode    stage 1 again with output_type "np" (same seed, same draws):
            the trimmed VAE decode (every 4th frame stored) and the
            vocoder's waveform cut to round(41 / 24 · 48000) samples.

`randn_tensor` is wrapped in both pipeline modules and the ancestral
scheduler's, so `draws` is every Gaussian draw of the latent chain in order
(lengths in `draw_lengths`). Each stage stores its raw `video` and
`keyframes` latents ([16, F, h, w], as the pipelines return them),
`positions`, and `audio` packed and normalised ([frames, 16]); the epilogue
also its rebuilt keyframes (`epilogue.guidance`, raw).

Versions behind the committed file: torch 2.15.0+cpu, diffusers 0.43.0,
Pillow 13.0.0 (also in the file metadata).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_dfr.py
"""

import json
import os
import sys

import numpy as np
import PIL
import torch
from safetensors.torch import load_file, save_file

import diffusers
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.ltx2 import pipeline_ltx2_dfr as pdfr
from diffusers.pipelines.ltx2 import pipeline_ltx2_dfr_temporal_refine as ptr
from diffusers.pipelines.ltx2.dfr_layout import epilogue_tiles, pixel_to_latent_index
from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
from diffusers.schedulers import LTXEulerAncestralRFScheduler
from diffusers.schedulers import scheduling_ltx_euler_ancestral_rf as sched_rf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixtures_pipeline as fp  # noqa: E402
import fixtures_upsampler as fu  # noqa: E402

FIX = fp.FIX
OUT = os.path.join(FIX, "dfr_tiny.safetensors")
OUT_DECODE = os.path.join(FIX, "dfr_decode_tiny.safetensors")

STAGE_1 = [1.0, 0.9875, 0.725, 0.421875]
STAGE_2 = [0.909375, 0.725, 0.421875]
TEMPORAL = [0.975, 0.909375, 0.725, 0.421875]
W1, H1, FRAMES, FPS, SEED = 64, 64, 41, 24.0, 5

DRAWS = []


def wrap(module):
    orig = module.randn_tensor

    def rec(*a, **k):
        t = orig(*a, **k)
        DRAWS.append(t.detach().clone().reshape(-1))
        return t

    module.randn_tensor = rec


for m in (pdfr, ptr, sched_rf):
    wrap(m)


class TemporalStub(torch.nn.Module):
    """[B, C, F, H, W] -> [B, C, 2F - 1, H, W]: frames, midpoints, an affine."""

    def __init__(self):
        super().__init__()
        # A parameter so the pipeline can find this module's device.
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    @property
    def device(self):
        return self.anchor.device

    @property
    def dtype(self):
        return torch.float32

    def forward(self, x):
        b, c, f, h, w = x.shape
        y = x.new_zeros(b, c, 2 * f - 1, h, w)
        y[:, :, 0::2] = x
        y[:, :, 1::2] = 0.5 * (x[:, :, :-1] + x[:, :, 1:])
        return 0.9 * y + 0.05


def main():
    torch.manual_seed(0)
    base = fp.build()
    up = fu.build()
    ref = load_file(os.path.join(FIX, "latent_upsampler_tiny.safetensors"))
    for k, v in up.state_dict().items():
        assert torch.equal(v, ref[k]), k
    sched_cfg = FlowMatchEulerDiscreteScheduler.load_config("/tmp/claude-0/ref/cfg/scheduler_scheduler_config.json")
    parts = dict(
        vae=base.vae, audio_vae=base.audio_vae, text_encoder=None, tokenizer=None,
        connectors=base.connectors, transformer=base.transformer, vocoder=base.vocoder,
    )
    pipe = pdfr.LTX2DFRPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_config(sched_cfg), **parts)
    tpipe = ptr.LTX2DFRTemporalRefinePipeline(
        scheduler=LTXEulerAncestralRFScheduler(eta=0.5), temporal_latent_upsampler=TemporalStub(), **parts
    )
    for p in (pipe, tpipe):
        p.set_progress_bar_config(disable=True)

    text = load_file(os.path.join(FIX, "text_connectors_tiny.safetensors"))
    prompt = text["input.stacked"][:1].float()
    mask = text["input.mask"][:1]
    g = torch.Generator().manual_seed(9)
    still = fp.frames_u8(g, 1, 48, 80)[0]
    tail = fp.frames_u8(g, 3, 72, 64)
    conditions = [
        LTX2VideoCondition(frames=still, index=0, strength=1.0, crf=0),
        LTX2VideoCondition(frames=tail, index=-1, strength=0.8),
    ]
    common = dict(prompt_embeds=prompt, prompt_attention_mask=mask, conditions=conditions)

    def packed_audio(a):
        p = pipe._pack_audio_latents(a)
        return pipe._normalize_audio_latents(p, pipe.audio_vae.latents_mean, pipe.audio_vae.latents_std)[0]

    tensors = {"prompt.stacked": prompt[0].contiguous(), "prompt.mask": mask[0].to(torch.int64).contiguous(),
               "cond0": torch.from_numpy(still.copy()), "cond1": torch.from_numpy(tail.copy())}
    meta = {}

    def keep(name, out, extra=None):
        tensors[f"{name}.video"] = out.frames[0].contiguous()
        if out.keyframes is not None:
            tensors[f"{name}.keyframes"] = out.keyframes[0].contiguous()
        tensors[f"{name}.audio"] = packed_audio(out.audio).contiguous()
        meta[f"{name}.positions"] = list(out.keyframe_positions or [])
        meta[f"{name}.draws_end"] = len(DRAWS)
        print(name, tuple(out.frames.shape), None if out.keyframes is None else tuple(out.keyframes.shape),
              out.keyframe_positions, tuple(out.audio.shape), "draws", len(DRAWS))

    gen = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        out = pipe(height=H1, width=W1, num_frames=FRAMES, frame_rate=FPS, sigmas=STAGE_1, generator=gen,
                   output_type="latent", **common)
        keep("stage1", out)
        up_video, up_keys = up(out.frames), up(out.keyframes)
        out2 = pipe(latents=up_video, audio_latents=out.audio, keyframes_latents=up_keys,
                    keyframe_positions=out.keyframe_positions, reference_latents=out.frames,
                    height=2 * H1, width=2 * W1, num_frames=FRAMES, frame_rate=FPS,
                    noise_scale=STAGE_2[0], sigmas=STAGE_2, generator=gen, output_type="latent", **common)
        keep("stage2", out2)
        ratio = pipe.vae.temporal_compression_ratio
        source_seconds = ((out2.frames.shape[2] - 1) * ratio + 1) / FPS
        cur, fps, seams_in = out2, FPS, None
        for rnd in (1, 2):
            canvas = (cur.frames.shape[2] - 1) * ratio + 1
            seams_in = list(cur.keyframe_positions)
            cur = tpipe(latents=cur.frames, keyframes_latents=cur.keyframes, keyframe_positions=cur.keyframe_positions,
                        audio_latents=out.audio, height=2 * H1, width=2 * W1, num_frames=canvas, frame_rate=fps,
                        source_seconds=source_seconds, condition_num_frames=FRAMES, round_index=rnd,
                        sigmas=TEMPORAL, generator=gen, output_type="latent", **common)
            fps *= 2
            keep(f"round{rnd}", cur)
        refined = (cur.frames.shape[2] - 1) * ratio + 1
        up3 = up(cur.frames)
        rebuilt = pipe.rebuild_epilogue_keyframes(cur.keyframes, decode_timestep=0.0, decode_noise_scale=0.0,
                                                  seed=0, device=up3.device, dtype=torch.float32)
        tensors["epilogue.guidance"] = rebuilt[0].contiguous()
        tiles = epilogue_tiles(tuple(up3.shape[2:]), 4, [pixel_to_latent_index(2 * p, ratio) for p in seams_in])
        meta["epilogue.tiles"] = len(tiles)
        out4 = pipe(latents=up3, audio_latents=out.audio, generate_slots=False, guidance_keyframe_latents=rebuilt,
                    guidance_keyframe_positions=cur.keyframe_positions, reference_latents=cur.frames,
                    height=4 * H1, width=4 * W1, num_frames=refined, frame_rate=fps, noise_scale=STAGE_2[0],
                    sigmas=STAGE_2, freeze_audio=True, video_tiles=tiles, generator=gen, output_type="latent",
                    **common)
        keep("epilogue", out4)

    tensors["draws"] = torch.cat(DRAWS).contiguous()
    tensors["draw_lengths"] = torch.tensor([d.numel() for d in DRAWS], dtype=torch.int64)
    versions = {"torch": torch.__version__, "diffusers": diffusers.__version__, "pillow": PIL.__version__,
                "python": sys.version.split()[0]}
    save_file(tensors, OUT, metadata={**versions, "layout": json.dumps(meta)})
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")

    # Stage 1 decoded: the same draws, so the latents are stage 1's above.
    DRAWS.clear()
    decoded = {}
    decode = pipe.vae.decode

    def recording_decode(*a, **k):
        o = decode(*a, **k)
        decoded["x"] = o[0].detach().clone()
        return o

    pipe.vae.decode = recording_decode
    with torch.no_grad():
        video, audio, _, _ = pipe(height=H1, width=W1, num_frames=FRAMES, frame_rate=FPS, sigmas=STAGE_1,
                                  generator=torch.Generator().manual_seed(SEED), output_type="np",
                                  return_dict=False, **common)
    del pipe.vae.decode
    x = decoded["x"][0]
    assert x.shape[1] == FRAMES, x.shape
    want = (x / 2 + 0.5).clamp(0, 1).permute(1, 2, 3, 0)
    assert torch.equal(torch.from_numpy(np.asarray(video[0])).float(), want)
    save_file(
        {"decoded_every4": x[:, ::4].contiguous(), "audio": audio[0].float().contiguous()},
        OUT_DECODE,
        metadata=versions,
    )
    print("decode", tuple(x.shape), tuple(audio.shape), f"wrote {OUT_DECODE} ({os.path.getsize(OUT_DECODE)} bytes)")


if __name__ == "__main__":
    main()
