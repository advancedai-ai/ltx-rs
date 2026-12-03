"""Parity fixture for `LTX2ConditionPipeline.__call__` with guidance ON (the
full / SFT transformer's recipe), on the tiny components of
`fixtures_pipeline.py` (same weights, same canvas: 64×64, 17 frames at 24
fps, 18 audio latent frames).

The scheduler is the model card's for `transformer_full/`: the released
config with `use_dynamic_shifting=True, shift_terminal=0.1`, driven by
`num_inference_steps` (no explicit sigmas, so noise_scale 1 and the shifted
linspace ladder with mu from the packed video tokens, keyframes included).
The negative prompt is the connectors fixture's prompt 1 (`input.stacked`
row 1, 5 real tokens): diffusers runs the connectors and the CFG pass on the
batch `[negative, positive]`.

  `g`  4 steps; CFG 3 / audio 7, STG 1 / audio 0.5 at block 1 (the tiny
       DiT's last), modality 3 / audio 2, rescale 0.7 / audio 0.5. The
       9-frame condition at index 0 plus a 3-frame keyframe at −1 (one pixel
       frame, strength 0.8), so the rescale's std spans keyframe tokens.
  `h`  3 steps; no CFG (no negative prompt): STG 0.5 / audio 1.5 at block 0,
       modality 1 / audio 2.5, rescale 0 / audio 0.7; the index-0 condition.

Stores under `<case>.`: `noise_video`, `noise_audio` (the recorded draws),
`cond<i>`, `latents` (final packed latents), `audio_latents` (final packed
audio latents), `sigmas` (the scheduler's ladder, terminal 0 included) and
`decoded` (the VAE output). `neg.stacked` / `neg.mask` are the negative
prompt; the positive one is `fixtures_pipeline.py`'s `prompt.*`.

Versions behind the committed file (2026-12-03): torch 2.15.0+cpu,
diffusers 0.43.0 (also in the file metadata).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_pipeline_guided.py
"""

import os
import sys

import torch
from safetensors.torch import load_file, save_file

import diffusers
from diffusers import FlowMatchEulerDiscreteScheduler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixtures_pipeline as fp  # noqa: E402  (patches randn_tensor to record draws)

plc = fp.plc
OUT = os.path.join(fp.FIX, "pipeline_guided_tiny.safetensors")


def run(pipe, prompt, mask, neg, neg_mask, conds, steps, seed, **guidance):
    fp.DRAWS.clear()
    final = {}
    decode = pipe.vae.decode

    def recording_decode(*a, **k):
        out = decode(*a, **k)
        final["decoded"] = out[0].detach().clone()
        return out

    pipe.vae.decode = recording_decode

    def cb(_p, i, _t, kw):
        final["latents"] = kw["latents"].detach().clone()
        return {}

    # The audio latents are not a callback input: record the audio
    # scheduler's (the deep copy's, not `pipe.scheduler`'s) step outputs.
    step = FlowMatchEulerDiscreteScheduler.step

    def recording_step(self, *a, **k):
        out = step(self, *a, **k)
        if self is not pipe.scheduler:
            final["audio_latents"] = out[0].detach().clone()
        return out

    FlowMatchEulerDiscreteScheduler.step = recording_step

    pipe(
        conditions=[plc.LTX2VideoCondition(frames=c, index=i, strength=s) for c, i, s in conds],
        prompt_embeds=prompt,
        prompt_attention_mask=mask,
        negative_prompt_embeds=neg,
        negative_prompt_attention_mask=neg_mask,
        height=fp.H,
        width=fp.W,
        num_frames=fp.FRAMES,
        frame_rate=fp.FPS,
        num_inference_steps=steps,
        generator=torch.Generator().manual_seed(seed),
        output_type="np",
        return_dict=False,
        callback_on_step_end=cb,
        callback_on_step_end_tensor_inputs=["latents"],
        **guidance,
    )
    FlowMatchEulerDiscreteScheduler.step = step
    del pipe.vae.decode
    assert len(fp.DRAWS) == 2, [d.shape for d in fp.DRAWS]
    return {
        "noise_video": fp.DRAWS[0][0],
        "noise_audio": fp.DRAWS[1][0],
        "latents": final["latents"][0],
        "audio_latents": final["audio_latents"][0],
        "sigmas": pipe.scheduler.sigmas.float().clone(),
        "decoded": final["decoded"][0],
    }


def main():
    torch.manual_seed(0)
    pipe = fp.build()
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
        pipe.scheduler.config, use_dynamic_shifting=True, shift_terminal=0.1
    )
    text = load_file(os.path.join(fp.FIX, "text_connectors_tiny.safetensors"))
    prompt, mask = text["input.stacked"][:1].float(), text["input.mask"][:1]
    neg, neg_mask = text["input.stacked"][1:2].float(), text["input.mask"][1:2]

    g = torch.Generator().manual_seed(7)
    c0 = fp.frames_u8(g, 9, 48, 80)
    fp.frames_u8(g, 9, 72, 64)
    c2 = fp.frames_u8(g, 3, 64, 96)
    cases = {
        "g": (
            [(c0, 0, 1.0), (c2, -1, 0.8)],
            4,
            21,
            dict(
                guidance_scale=3.0,
                audio_guidance_scale=7.0,
                stg_scale=1.0,
                audio_stg_scale=0.5,
                spatio_temporal_guidance_blocks=[1],
                modality_scale=3.0,
                audio_modality_scale=2.0,
                guidance_rescale=0.7,
                audio_guidance_rescale=0.5,
            ),
        ),
        "h": (
            [(c0, 0, 1.0)],
            3,
            22,
            dict(
                guidance_scale=1.0,
                audio_guidance_scale=1.0,
                stg_scale=0.5,
                audio_stg_scale=1.5,
                spatio_temporal_guidance_blocks=[0],
                modality_scale=1.0,
                audio_modality_scale=2.5,
                guidance_rescale=0.0,
                audio_guidance_rescale=0.7,
            ),
        ),
    }
    tensors = {"neg.stacked": neg[0].contiguous(), "neg.mask": neg_mask[0].to(torch.int64).contiguous()}
    with torch.no_grad():
        for name, (conds, steps, seed, guidance) in cases.items():
            use_neg = guidance["guidance_scale"] > 1 or guidance["audio_guidance_scale"] > 1
            r = run(
                pipe,
                prompt,
                mask,
                neg if use_neg else None,
                neg_mask if use_neg else None,
                conds,
                steps,
                seed,
                **guidance,
            )
            for i, (c, _, _) in enumerate(conds):
                tensors[f"{name}.cond{i}"] = torch.from_numpy(c.copy())
            for k, v in r.items():
                tensors[f"{name}.{k}"] = v.contiguous()
            print(name, {k: tuple(v.shape) for k, v in r.items()}, "sigmas", r["sigmas"].tolist())
            print(
                "  latents absmax",
                r["latents"].abs().max().item(),
                "audio absmax",
                r["audio_latents"].abs().max().item(),
                "decoded range",
                r["decoded"].min().item(),
                r["decoded"].max().item(),
            )
    save_file(
        tensors,
        OUT,
        metadata={"torch": torch.__version__, "diffusers": diffusers.__version__, "python": sys.version.split()[0]},
    )
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    main()
