"""Parity fixtures for diffusers 0.43.0's in-context LoRA pipelines on the tiny
components of `fixtures_pipeline.py` (same weights, same 64×64 canvas, 17
frames, 18 audio latent frames):

  `LTX2InContextPipeline` (pipeline_ltx2_ic_lora.py)
  `LTX2HDRPipeline`       (pipeline_ltx2_hdr_lora.py, LogC3 output)
  `LTX2LoraLoaderMixin.load_lora_weights` on an LTX original-format file

Reference videos are lists of PIL images at exactly the reference canvas, so
the PIL `_resize_and_crop` (IC) and the HDR processor's PIL path are identity
resizes and only the `[0, 1] → [-1, 1]` normalisation runs; the HDR resize +
reflect / replicate pad is exercised from a 96×64 and a 32×32 source.

Cases (stored under `<case>.`):

  `i1` IC, guidance off, sigmas [1.0, 0.9875, 0.725, 0.421875],
       motion_speed 0.5 (conditioning fps 48, the audio at playback fps);
       the 9-frame condition at index 0 and a 3-frame keyframe at −1
       (strength 0.8); two references: `ref0` 17 frames (strength 1.0) and
       `ref1` 9 frames (strength 0.7: fewer tokens, so the per-reference
       strength split and the per-reference attention groups differ);
       `conditioning_attention_strength` 0.6 with a pixel mask `amask`
       (1, 1, 17, 64, 64) in [0, 1].
  `i2` IC, guidance on (CFG 3 / audio 2 against the connectors fixture's
       prompt 1, STG 1 / 0.5 at block 1, modality 2 / 1.5, rescale 0.7 /
       0.5), the model card's shifted scheduler (`use_dynamic_shifting`,
       `shift_terminal` 0.1, 3 steps: μ from the packed tokens, references
       included), `reference_downscale_factor` 2 (one 32×32 reference of 17
       frames, coordinates scaled ×2), attention strength 0.5, no frame
       conditions.
  `l`  `i1`'s request without the pixel mask (attention strength 1, so no
       self-attention mask) after `pipe.load_lora_weights(lora, adapter_name
       = "ic")` + `set_adapters(["ic"], [0.7])` on `ic_lora_tiny.safetensors` (written beside), a rank-4 LoRA in
       LTX's original key format (`diffusion_model.…` with `patchify_proj`,
       `audio_patchify_proj`, `adaln_single`, `prompt_adaln_single`,
       `av_ca_video_scale_shift_adaln_single`, block attention / FFN / audio
       modules, and `text_embedding_projection.video_aggregate_embed` for the
       connectors). Unloaded again afterwards.
  `h1` HDR, guidance off, sigmas as `i1`, scene embeddings `scene.video`
       [12, 64] / `scene.audio` [12, 32] (`connector_*_embeds`, no
       connectors run), one 32×32 reference of 17 frames, strength 1:
       no resize, a 32-pixel pad (≥ the source, so replicate).
  `h2` HDR, STG 1 at block 0 and modality 2, rescale 0.5, one 96×64
       reference (strength 0.9) resized to 43×64 (Python `round`) and
       reflect-padded on the right, `use_cross_timestep` left at False.

Each case stores `noise_video` / `noise_audio` (the recorded `randn_tensor`
draws), `ref<i>` / `cond<i>` uint8 [F, H, W, 3] (`l` reuses `i1`'s), `latents` (final packed
latents, all tokens, from the step callback), `audio_latents` (IC: final
packed audio; HDR: the untouched audio noise), `sigmas` (the ladder, with
the terminal 0); `i1` also `decoded` (the VAE's [3, F, H, W] output) and
`h1` `hdr` (the pipeline's [F, H, W, 3] float32 linear output; the other
decodes are left out to keep the file under 3 MB). `neg.*` is the
negative prompt; the positive one is `fixtures_pipeline.py`'s `prompt.*`.

Versions behind the committed file (2026-12-04): torch 2.15.0+cpu,
diffusers 0.43.0, peft 0.22.0 (also in the file metadata).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_ic.py
"""

import os
import sys

import numpy as np
import PIL.Image
import peft
import torch
from safetensors.torch import load_file, save_file

import diffusers
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.ltx2 import pipeline_ltx2_hdr_lora as phdr
from diffusers.pipelines.ltx2 import pipeline_ltx2_ic_lora as pic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixtures_pipeline as fp  # noqa: E402

plc = fp.plc
OUT = os.path.join(fp.FIX, "ic_tiny.safetensors")

DRAWS = fp.DRAWS
for mod in (pic, phdr):
    mod.randn_tensor = fp.recording_randn


def pil_frames(u8):
    return [PIL.Image.fromarray(f) for f in u8]


def components(pipe):
    return dict(
        scheduler=pipe.scheduler,
        vae=pipe.vae,
        audio_vae=pipe.audio_vae,
        text_encoder=None,
        tokenizer=None,
        connectors=pipe.connectors,
        transformer=pipe.transformer,
        vocoder=pipe.vocoder,
    )


def record(pipe, call, n_draws):
    """Run `call(callback)` recording the draws, the final latents (the step
    callback), the audio scheduler's last step and the VAE decode."""
    DRAWS.clear()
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

    step = FlowMatchEulerDiscreteScheduler.step

    def recording_step(self, *a, **k):
        out = step(self, *a, **k)
        if self is not pipe.scheduler:
            final["audio_latents"] = out[0].detach().clone()
        return out

    FlowMatchEulerDiscreteScheduler.step = recording_step
    try:
        out = call(cb)
    finally:
        FlowMatchEulerDiscreteScheduler.step = step
        del pipe.vae.decode
    assert len(DRAWS) == n_draws, [d.shape for d in DRAWS]
    r = {
        "noise_video": DRAWS[0][0],
        "noise_audio": DRAWS[1][0],
        "latents": final["latents"][0],
        "sigmas": pipe.scheduler.sigmas.float().clone(),
        "decoded": final["decoded"][0],
    }
    if "audio_latents" in final:
        r["audio_latents"] = final["audio_latents"][0]
    return r, out


def lora_tensors(g):
    """A rank-4 LoRA in LTX's original key format over the tiny DiT and
    connectors (module → [out, in])."""
    mods = {
        "diffusion_model.patchify_proj": (64, 16),
        "diffusion_model.audio_patchify_proj": (32, 16),
        "diffusion_model.adaln_single.linear": (576, 64),
        "diffusion_model.prompt_adaln_single.linear": (128, 64),
        "diffusion_model.av_ca_video_scale_shift_adaln_single.linear": (256, 64),
        "diffusion_model.transformer_blocks.0.attn1.to_q": (64, 64),
        "diffusion_model.transformer_blocks.0.attn1.to_v": (64, 64),
        "diffusion_model.transformer_blocks.1.attn1.to_out.0": (64, 64),
        "diffusion_model.transformer_blocks.1.attn2.to_k": (64, 64),
        "diffusion_model.transformer_blocks.0.ff.net.0.proj": (256, 64),
        "diffusion_model.transformer_blocks.1.ff.net.2": (64, 256),
        "diffusion_model.transformer_blocks.0.audio_attn1.to_k": (32, 32),
        "diffusion_model.transformer_blocks.1.audio_to_video_attn.to_q": (32, 64),
        "diffusion_model.transformer_blocks.0.video_to_audio_attn.to_v": (32, 64),
        "text_embedding_projection.video_aggregate_embed": (64, 256),
    }
    out = {}
    for m, (o, i) in mods.items():
        out[f"{m}.lora_A.weight"] = torch.randn(4, i, generator=g) / i**0.5
        out[f"{m}.lora_B.weight"] = torch.randn(o, 4, generator=g) * 0.1
    return out


def main():
    torch.manual_seed(0)
    base = fp.build()
    ic = pic.LTX2InContextPipeline(**components(base))
    hdr = phdr.LTX2HDRPipeline(**components(base))
    text = load_file(os.path.join(fp.FIX, "text_connectors_tiny.safetensors"))
    prompt, mask = text["input.stacked"][:1].float(), text["input.mask"][:1]
    neg, neg_mask = text["input.stacked"][1:2].float(), text["input.mask"][1:2]

    g = torch.Generator().manual_seed(7)
    c0 = fp.frames_u8(g, 9, 48, 80)
    fp.frames_u8(g, 9, 72, 64)
    c2 = fp.frames_u8(g, 3, 64, 96)
    g = torch.Generator().manual_seed(8)
    ref0 = fp.frames_u8(g, 17, 64, 64)
    ref1 = fp.frames_u8(g, 9, 64, 64)
    ref_half = fp.frames_u8(g, 17, 32, 32)
    ref_wide = fp.frames_u8(g, 17, 96, 64)
    amask = torch.rand(1, 1, 17, 64, 64, generator=g)
    scene_v = torch.randn(1, 12, 64, generator=g)
    scene_a = torch.randn(1, 12, 32, generator=g)
    lora = lora_tensors(g)
    sig = [1.0, 0.9875, 0.725, 0.421875]

    tensors = {
        "neg.stacked": neg[0].contiguous(),
        "neg.mask": neg_mask[0].to(torch.int64).contiguous(),
        "amask": amask[0, 0].contiguous(),
        "scene.video": scene_v[0].contiguous(),
        "scene.audio": scene_a[0].contiguous(),
    }
    lora_path = os.path.join(fp.FIX, "ic_lora_tiny.safetensors")
    os.makedirs(os.path.dirname(lora_path), exist_ok=True)
    save_file({k: v.contiguous() for k, v in lora.items()}, lora_path)

    off = dict(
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

    def ic_call(pipe, refs, conds, seed, cb, **kw):
        return pipe(
            reference_conditions=[pic.LTX2ReferenceCondition(frames=pil_frames(r), strength=s) for r, s in refs],
            conditions=[plc.LTX2VideoCondition(frames=c, index=i, strength=s) for c, i, s in conds] or None,
            prompt_embeds=prompt,
            prompt_attention_mask=mask,
            height=fp.H,
            width=fp.W,
            num_frames=fp.FRAMES,
            frame_rate=fp.FPS,
            generator=torch.Generator().manual_seed(seed),
            output_type="np",
            return_dict=False,
            callback_on_step_end=cb,
            callback_on_step_end_tensor_inputs=["latents"],
            **kw,
        )

    def store(name, r, refs=(), conds=()):
        for i, (rf, _) in enumerate(refs):
            tensors[f"{name}.ref{i}"] = torch.from_numpy(rf.copy())
        for i, (c, _, _) in enumerate(conds):
            tensors[f"{name}.cond{i}"] = torch.from_numpy(c.copy())
        for k, v in r.items():
            if k == "decoded" and name != "i1":
                continue  # size: one decode (i1) and one HDR output (h1) are stored
            if k == "hdr" and name != "h1":
                continue
            tensors[f"{name}.{k}"] = v.contiguous()
        print(name, {k: tuple(v.shape) for k, v in r.items()}, "sigmas", r["sigmas"].tolist())
        print("  latents absmax", r["latents"].abs().max().item(), "decoded", r["decoded"].min().item(), r["decoded"].max().item())

    with torch.no_grad():
        # i1
        refs = [(ref0, 1.0), (ref1, 0.7)]
        conds = [(c0, 0, 1.0), (c2, -1, 0.8)]
        r, _ = record(
            ic,
            lambda cb: ic_call(
                ic, refs, conds, 31, cb,
                sigmas=sig, num_inference_steps=len(sig), motion_speed=0.5,
                conditioning_attention_strength=0.6, conditioning_attention_mask=amask, **off,
            ),
            2,
        )
        store("i1", r, refs, conds)

        # i2
        shifted = FlowMatchEulerDiscreteScheduler.from_config(
            base.scheduler.config, use_dynamic_shifting=True, shift_terminal=0.1
        )
        ic2 = pic.LTX2InContextPipeline(**{**components(base), "scheduler": shifted})
        refs2 = [(ref_half, 1.0)]
        r, _ = record(
            ic2,
            lambda cb: ic_call(
                ic2, refs2, [], 32, cb,
                negative_prompt_embeds=neg, negative_prompt_attention_mask=neg_mask,
                num_inference_steps=3, reference_downscale_factor=2, conditioning_attention_strength=0.5,
                guidance_scale=3.0, audio_guidance_scale=2.0, stg_scale=1.0, audio_stg_scale=0.5,
                spatio_temporal_guidance_blocks=[1], modality_scale=2.0, audio_modality_scale=1.5,
                guidance_rescale=0.7, audio_guidance_rescale=0.5,
            ),
            2,
        )
        store("i2", r, refs2)

        # l
        ic.load_lora_weights(lora_path, adapter_name="ic")
        ic.set_adapters(["ic"], [0.7])
        n_lora = sum(1 for m in list(ic.transformer.modules()) + list(ic.connectors.modules())
                     if isinstance(m, peft.tuners.lora.LoraLayer))
        assert n_lora == len(lora) // 2, (n_lora, len(lora) // 2)
        r, _ = record(
            ic,
            lambda cb: ic_call(
                ic, refs, conds, 33, cb,
                sigmas=sig, num_inference_steps=len(sig), motion_speed=0.5, **off,
            ),
            2,
        )
        store("l", r)  # same references / conditions as i1
        ic.unload_lora_weights()

        # h1, h2
        def hdr_call(refs, seed, cb, **kw):
            return hdr(
                reference_conditions=[phdr.LTX2HDRReferenceCondition(frames=pil_frames(rf), strength=s) for rf, s in refs],
                connector_video_embeds=scene_v,
                connector_audio_embeds=scene_a,
                height=fp.H,
                width=fp.W,
                num_frames=fp.FRAMES,
                frame_rate=fp.FPS,
                sigmas=sig,
                num_inference_steps=len(sig),
                generator=torch.Generator().manual_seed(seed),
                output_type="pt",
                return_dict=False,
                callback_on_step_end=cb,
                callback_on_step_end_tensor_inputs=["latents"],
                **kw,
            )

        for name, refs_h, seed, kw in (
            ("h1", [(ref_half, 1.0)], 41, {}),
            ("h2", [(ref_wide, 0.9)], 42, dict(stg_scale=1.0, spatio_temporal_guidance_blocks=[0], modality_scale=2.0,
                                               guidance_rescale=0.5)),
        ):
            r, out = record(hdr, lambda cb: hdr_call(refs_h, seed, cb, **kw), 2)
            r["audio_latents"] = r["noise_audio"].clone()
            r["hdr"] = out[0][0].float()
            store(name, r, refs_h)
            print("  hdr range", r["hdr"].min().item(), r["hdr"].max().item())

    save_file(
        tensors,
        OUT,
        metadata={
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "peft": peft.__version__,
            "python": sys.version.split()[0],
        },
    )
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    main()
