"""End-to-end parity fixture for the conditioning inputs of
`LTX2ConditionPipeline.__call__` beyond the released recipe, on the tiny
stack of `fixtures_pipeline.py` (same components, prompt, canvas 64×64×17 at
24 fps, guidance off; `randn_tensor` recorded the same way):

  `c`  `motion_speed=0.5` (RoPE time at 48 fps), explicit `noise_scale=0.7`,
       supplied `audio_latents` [1, 4, 20, 4] (raw, so the clip's audio is
       20 latent frames instead of 18), sigmas [1.0, 0.9875, 0.725,
       0.421875]; two single-image conditions with `crf=18`: a 41×71 image
       at index 0 and a 64×48 one at index 2 (strength 0.8, an appended
       one-pixel-frame keyframe whose coordinates use the conditioning fps).
  `d`  `motion_speed=0.2` alone: a 9-frame condition at index 0 (no CRF),
       sigmas TEMPORAL_ROUND (noise scale = sigmas[0] = 0.975).

Single-image conditions go through `apply_image_conditioning_crf` (PyAV /
libx264): the script stores the raw image (`<case>.raw<i>`) and the
re-compressed one (`<case>.cond<i>`, what the Rust test feeds the pipeline:
the library takes frames after the CLI's ffmpeg step; that step has its own
test in `crates/ltx-cli`). Other tensors as in `fixtures_pipeline.py`, plus
`c.audio_latents` (the supplied raw [4, 20, 4]) and `<case>.audio_z` (the
final audio latents, denormalised and unpacked, as the audio VAE gets them).

Versions (2026-12-04): torch 2.15.0+cpu, diffusers 0.43.0, PyAV 19.0.2
(FFmpeg 8 libraries, x264 core 165).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_pipeline_cond.py
"""

import os
import sys

import av
import numpy as np
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixtures_pipeline as fp  # noqa: E402  (patches plc.randn_tensor)

import diffusers  # noqa: E402
from diffusers.pipelines.ltx2 import pipeline_ltx2_condition as plc  # noqa: E402
from diffusers.pipelines.ltx2.utils import apply_image_conditioning_crf  # noqa: E402

OUT = os.path.join(fp.FIX, "pipeline_cond_tiny.safetensors")


def run(pipe, prompt, mask, conds, sigmas, seed, **extra):
    fp.DRAWS.clear()
    final = {}
    decode = pipe.vae.decode

    def recording_decode(*a, **k):
        out = decode(*a, **k)
        final["decoded"] = out[0].detach().clone()
        return out

    pipe.vae.decode = recording_decode
    adecode = pipe.audio_vae.decode

    def recording_adecode(z, *a, **k):
        final["audio_z"] = z.detach().clone()
        return adecode(z, *a, **k)

    pipe.audio_vae.decode = recording_adecode

    def cb(_p, i, _t, kw):
        final["latents"] = kw["latents"].detach().clone()
        return {}

    out = pipe(
        conditions=[plc.LTX2VideoCondition(frames=c, index=i, strength=s, crf=crf) for c, i, s, crf in conds],
        prompt_embeds=prompt,
        prompt_attention_mask=mask,
        height=fp.H,
        width=fp.W,
        num_frames=fp.FRAMES,
        frame_rate=fp.FPS,
        sigmas=sigmas,
        num_inference_steps=len(sigmas),
        guidance_scale=1.0,
        stg_scale=0.0,
        modality_scale=1.0,
        guidance_rescale=0.0,
        audio_guidance_scale=1.0,
        audio_stg_scale=0.0,
        audio_modality_scale=1.0,
        audio_guidance_rescale=0.0,
        spatio_temporal_guidance_blocks=None,
        generator=torch.Generator().manual_seed(seed),
        output_type="np",
        return_dict=False,
        callback_on_step_end=cb,
        callback_on_step_end_tensor_inputs=["latents"],
        **extra,
    )
    del pipe.vae.decode
    del pipe.audio_vae.decode
    _video, audio = out
    assert len(fp.DRAWS) == 2, [d.shape for d in fp.DRAWS]
    return {
        "noise_video": fp.DRAWS[0][0],
        "noise_audio": fp.DRAWS[1][0],
        "latents": final["latents"][0],
        "audio_z": final["audio_z"][0],
        "decoded": final["decoded"][0],
        "audio": audio[0].float(),
    }


def main():
    torch.manual_seed(0)
    pipe = fp.build()
    text = load_file(os.path.join(fp.FIX, "text_connectors_tiny.safetensors"))
    prompt = text["input.stacked"][:1].float()
    mask = text["input.mask"][:1]

    g = torch.Generator().manual_seed(17)
    # Smooth images (a gradient plus a little noise) so CRF 18 keeps them close.
    def image(h, w):
        y, x = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
        base = torch.stack([x, y, 1 - x * y], -1) * 200 + 20
        return (base + torch.randn(h, w, 3, generator=g) * 12).clamp(0, 255).round().to(torch.uint8).numpy()

    i0, i1 = image(41, 71), image(64, 48)
    v0 = fp.frames_u8(g, 9, 48, 80)
    audio_latents = torch.randn(1, 4, 20, 4, generator=g) * 0.8
    cases = {
        "c": (
            [(i0, 0, 1.0, 18), (i1, 2, 0.8, 18)],
            [1.0, 0.9875, 0.725, 0.421875],
            21,
            {"motion_speed": 0.5, "noise_scale": 0.7, "audio_latents": audio_latents},
        ),
        "d": ([(v0, 0, 1.0, None)], [0.975, 0.909375, 0.725, 0.421875], 22, {"motion_speed": 0.2}),
    }
    tensors = {}
    with torch.no_grad():
        for name, (conds, sigmas, seed, extra) in cases.items():
            r = run(pipe, prompt, mask, conds, sigmas, seed, **extra)
            for i, (c, _, _, crf) in enumerate(conds):
                if c.ndim == 3:
                    tensors[f"{name}.raw{i}"] = torch.from_numpy(c.copy())
                    c = apply_image_conditioning_crf(c, crf)[None]
                tensors[f"{name}.cond{i}"] = torch.from_numpy(np.ascontiguousarray(c))
            if "audio_latents" in extra:
                tensors[f"{name}.audio_latents"] = extra["audio_latents"][0].contiguous()
            for k, v in r.items():
                tensors[f"{name}.{k}"] = v.contiguous()
            print(name, {k: tuple(v.shape) for k, v in r.items()})
    save_file(
        tensors,
        OUT,
        metadata={
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "av": av.__version__,
            "python": sys.version.split()[0],
        },
    )
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    main()
