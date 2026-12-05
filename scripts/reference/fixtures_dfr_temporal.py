"""Parity fixture for one DFR temporal refine round with the real ×2
temporal latent upsampler (diffusers 0.43.0
`LTX2DFRTemporalRefinePipeline` with `LTX2LatentUpsamplerModel(
temporal_upsample=True)`), where `fixtures_dfr.py` uses a stub.

The chain is `fixtures_dfr.py`'s (same tiny components, seed, conditions):
stage 1 and stage 2 are re-run and checked equal to the committed
`dfr_tiny.safetensors`, then round 1 runs with the tiny temporal upsampler
of `fixtures_upsampler_modes.py` (the committed
`latent_upsampler_temporal_tiny.safetensors` weights, checked). The file
holds the round's draws (`draws`, `draw_lengths`), its raw `round1.video` /
`round1.keyframes`, packed normalised `round1.audio`, and the positions in
the `layout` metadata. `parity_dfr.rs` (`dfr_temporal_round_real_upsampler`)
feeds the committed stage-2 output and these draws to `dfr_temporal_round`
with the Rust `LatentUpsampler`.

Versions behind the committed file: torch 2.15.0+cpu, diffusers 0.43.0
(also in the file metadata).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_dfr_temporal.py
"""

import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file

import diffusers
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
from diffusers.schedulers import LTXEulerAncestralRFScheduler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixtures_dfr as fd  # noqa: E402  (wraps randn_tensor on import)
import fixtures_pipeline as fp  # noqa: E402
import fixtures_upsampler as fu  # noqa: E402
import fixtures_upsampler_modes as fm  # noqa: E402

FIX = fp.FIX
OUT = os.path.join(FIX, "dfr_temporal_tiny.safetensors")


def main():
    torch.manual_seed(0)
    base = fp.build()
    up = fu.build()
    names = list(fm.MODES)
    temporal = fm.build(fm.MODES["temporal"][0], seed=names.index("temporal"))
    ref = load_file(os.path.join(FIX, "latent_upsampler_temporal_tiny.safetensors"))
    for k, v in temporal.state_dict().items():
        assert torch.equal(v, ref[k]), k
    sched_cfg = FlowMatchEulerDiscreteScheduler.load_config("/tmp/claude-0/ref/cfg/scheduler_scheduler_config.json")
    parts = dict(
        vae=base.vae, audio_vae=base.audio_vae, text_encoder=None, tokenizer=None,
        connectors=base.connectors, transformer=base.transformer, vocoder=base.vocoder,
    )
    pipe = fd.pdfr.LTX2DFRPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_config(sched_cfg), **parts)
    tpipe = fd.ptr.LTX2DFRTemporalRefinePipeline(
        scheduler=LTXEulerAncestralRFScheduler(eta=0.5), temporal_latent_upsampler=temporal, **parts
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
    committed = load_file(fd.OUT)
    H1, W1, FRAMES, FPS = fd.H1, fd.W1, fd.FRAMES, fd.FPS

    gen = torch.Generator().manual_seed(fd.SEED)
    with torch.no_grad():
        out = pipe(height=H1, width=W1, num_frames=FRAMES, frame_rate=FPS, sigmas=fd.STAGE_1, generator=gen,
                   output_type="latent", **common)
        out2 = pipe(latents=up(out.frames), audio_latents=out.audio, keyframes_latents=up(out.keyframes),
                    keyframe_positions=out.keyframe_positions, reference_latents=out.frames,
                    height=2 * H1, width=2 * W1, num_frames=FRAMES, frame_rate=FPS,
                    noise_scale=fd.STAGE_2[0], sigmas=fd.STAGE_2, generator=gen, output_type="latent", **common)
        assert torch.equal(out2.frames[0], committed["stage2.video"])
        assert torch.equal(out2.keyframes[0], committed["stage2.keyframes"])
        ratio = pipe.vae.temporal_compression_ratio
        canvas = (out2.frames.shape[2] - 1) * ratio + 1
        fd.DRAWS.clear()
        cur = tpipe(latents=out2.frames, keyframes_latents=out2.keyframes, keyframe_positions=out2.keyframe_positions,
                    audio_latents=out.audio, height=2 * H1, width=2 * W1, num_frames=canvas, frame_rate=FPS,
                    source_seconds=canvas / FPS, condition_num_frames=FRAMES, round_index=1,
                    sigmas=fd.TEMPORAL, generator=gen, output_type="latent", **common)

    p = pipe._pack_audio_latents(cur.audio)
    audio = pipe._normalize_audio_latents(p, pipe.audio_vae.latents_mean, pipe.audio_vae.latents_std)[0]
    tensors = {
        "round1.video": cur.frames[0].contiguous(),
        "round1.keyframes": cur.keyframes[0].contiguous(),
        "round1.audio": audio.contiguous(),
        "draws": torch.cat(fd.DRAWS).contiguous(),
        "draw_lengths": torch.tensor([d.numel() for d in fd.DRAWS], dtype=torch.int64),
    }
    meta = {"round1.positions": list(cur.keyframe_positions)}
    versions = {"torch": torch.__version__, "diffusers": diffusers.__version__, "python": sys.version.split()[0]}
    save_file(tensors, OUT, metadata={**versions, "layout": json.dumps(meta)})
    print("round1", tuple(cur.frames.shape), tuple(cur.keyframes.shape), cur.keyframe_positions,
          "draws", len(fd.DRAWS), f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    main()
