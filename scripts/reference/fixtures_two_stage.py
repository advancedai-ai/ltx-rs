"""End-to-end parity fixture for LTX-2.5's two-stage recipe as strobe's
`scripts/batch/ltx25_eval.py` (arm `two_stage`) composes it from diffusers'
pipelines, guidance off:

    lat, audio_lat = LTX2Pipeline(width=W // 2, height=H // 2, sigmas=S1, output_type="latent")
    up = LTX2LatentUpsamplePipeline(vae, latent_upsampler)(latents=lat, output_type="latent")
    video, audio = LTX2Pipeline(latents=up, audio_latents=audio_lat, sigmas=S2, noise_scale=S2[0],
                                output_type="np")

(stage 1's latents come out denormalised, the upsampler takes them so and
returns them so, stage 2 normalises and packs them and re-noises video and
audio alike; adain / tone map off, the upsample pipeline's defaults.) The
tiny components are the other fixtures' (see fixtures_pipeline.py's
`build()`; the upsampler is `latent_upsampler_tiny.safetensors` from
fixtures_upsampler.py). One generator serves both stages, as in strobe.

Final canvas 128×64 (stage 1 64×32, a 2×1 latent; stage 2 4×2), 17 frames
(3 latent frames) at 24 fps, 18 audio latent frames. Stage 1 sigmas
[1.0, 0.9875, 0.725, 0.421875] (a short distilled-like ladder), stage 2
STAGE_2_DISTILLED_SIGMA_VALUES [0.909375, 0.725, 0.421875].

`randn_tensor` in `pipeline_ltx2` is wrapped to record the four draws
(stage 1 video, audio; stage 2 video, audio; video packed to [tokens, 16]).
Stored: `s1.noise_video` [6, 16], `s1.noise_audio` [18, 16],
`s2.noise_video` [24, 16], `s2.noise_audio` [18, 16], `s1.latents` (stage
1's final packed normalised latents), `up.packed` (the upsampled latents
normalised and packed as stage 2 takes them, before the noise), `s2.latents`,
`decoded` ([3, 17, 64, 128] in [-1, 1]; the script asserts the "np" output
is its clamped map) and `audio` ([2, samples]); `prompt.stacked` /
`prompt.mask` as in pipeline_tiny.

Versions behind the committed file (2026-12-03): torch 2.15.0+cpu,
diffusers 0.43.0 (also in the file metadata).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_two_stage.py
"""

import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import diffusers
from diffusers.pipelines.ltx2 import pipeline_ltx2 as pl
from diffusers.pipelines.ltx2.pipeline_ltx2_latent_upsample import LTX2LatentUpsamplePipeline
from diffusers.pipelines.ltx2.utils import STAGE_2_DISTILLED_SIGMA_VALUES

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixtures_pipeline as fp  # noqa: E402
import fixtures_upsampler as fu  # noqa: E402

FIX = fp.FIX
OUT = os.path.join(FIX, "two_stage_tiny.safetensors")
W, H, FRAMES, FPS = 128, 64, 17, 24.0
S1 = [1.0, 0.9875, 0.725, 0.421875]
S2 = list(STAGE_2_DISTILLED_SIGMA_VALUES)
SEED = 21

DRAWS = []
_randn = pl.randn_tensor


def recording_randn(*a, **k):
    t = _randn(*a, **k)
    DRAWS.append(t.detach().clone())
    return t


pl.randn_tensor = recording_randn

GUIDANCE_OFF = dict(
    guidance_scale=1.0,
    stg_scale=0.0,
    modality_scale=1.0,
    guidance_rescale=0.0,
    audio_guidance_scale=1.0,
    audio_stg_scale=0.0,
    audio_modality_scale=1.0,
    audio_guidance_rescale=0.0,
    spatio_temporal_guidance_blocks=None,
)


def packed(t):
    # [1, C, F, H, W] -> [F*H*W, C] (patch size 1); audio [1, C, L, M] ->
    # [L, C*M] (`_pack_audio_latents`); [1, S, D] -> [S, D].
    if t.ndim == 5:
        return t[0].flatten(1).transpose(0, 1).contiguous()
    if t.ndim == 4:
        return t[0].transpose(0, 1).flatten(1).contiguous()
    return t[0].contiguous()


def main():
    c = fp.build()
    pipe = pl.LTX2Pipeline(
        scheduler=c.scheduler,
        vae=c.vae,
        audio_vae=c.audio_vae,
        text_encoder=None,
        tokenizer=None,
        connectors=c.connectors,
        transformer=c.transformer,
        vocoder=c.vocoder,
    )
    up_model = fu.LTX2LatentUpsamplerModel(**fu.TINY)
    sd = {k: v for k, v in load_file(os.path.join(FIX, "latent_upsampler_tiny.safetensors")).items()
          if not k.startswith(("input.", "expected."))}
    up_model.load_state_dict(sd, strict=True)
    up_model = up_model.float().eval()
    upsample = LTX2LatentUpsamplePipeline(vae=pipe.vae, latent_upsampler=up_model)

    text = load_file(os.path.join(FIX, "text_connectors_tiny.safetensors"))
    prompt = text["input.stacked"][:1].float()
    mask = text["input.mask"][:1]

    final = {}
    decode = pipe.vae.decode

    def recording_decode(*a, **k):
        out = decode(*a, **k)
        final["decoded"] = out[0].detach().clone()
        return out

    def cb_for(stage):
        def cb(_p, i, _t, kw):
            final[stage] = kw["latents"].detach().clone()
            return {}
        return cb

    gen = torch.Generator().manual_seed(SEED)
    shared = dict(prompt_embeds=prompt, prompt_attention_mask=mask, frame_rate=FPS, generator=gen,
                  return_dict=False, callback_on_step_end_tensor_inputs=["latents"], **GUIDANCE_OFF)
    with torch.no_grad():
        lat, audio_lat = pipe(width=W // 2, height=H // 2, num_frames=FRAMES, sigmas=S1,
                              num_inference_steps=len(S1), output_type="latent",
                              callback_on_step_end=cb_for("s1"), **shared)
        assert len(DRAWS) == 2, [d.shape for d in DRAWS]
        up = upsample(latents=lat, output_type="latent", return_dict=False)[0]
        up_norm = pipe._normalize_latents(up, pipe.vae.latents_mean, pipe.vae.latents_std,
                                          pipe.vae.config.scaling_factor)
        pipe.vae.decode = recording_decode
        video, audio = pipe(num_frames=FRAMES, sigmas=S2, num_inference_steps=len(S2), latents=up,
                            audio_latents=audio_lat, noise_scale=S2[0], output_type="np",
                            callback_on_step_end=cb_for("s2"), **shared)
        del pipe.vae.decode
    assert len(DRAWS) == 4, [d.shape for d in DRAWS]
    frames = torch.from_numpy(np.asarray(video[0])).float()
    want = (final["decoded"][0] / 2 + 0.5).clamp(0, 1).permute(1, 2, 3, 0)
    assert torch.equal(frames, want), (frames - want).abs().max()

    tensors = {
        "prompt.stacked": prompt[0].contiguous(),
        "prompt.mask": mask[0].to(torch.int64).contiguous(),
        "s1.noise_video": packed(DRAWS[0]),
        "s1.noise_audio": packed(DRAWS[1]),
        "s2.noise_video": packed(DRAWS[2]),
        "s2.noise_audio": packed(DRAWS[3]),
        "s1.latents": packed(final["s1"]),
        "up.packed": packed(up_norm),
        "s2.latents": packed(final["s2"]),
        "decoded": final["decoded"][0].contiguous(),
        "audio": audio[0].float().contiguous(),
    }
    for k, v in tensors.items():
        print(k, tuple(v.shape))
    save_file(tensors, OUT, metadata={"torch": torch.__version__, "diffusers": diffusers.__version__,
                                      "python": sys.version.split()[0]})
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    main()
