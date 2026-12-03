"""End-to-end parity fixture for `LTX2ConditionPipeline.__call__` with
guidance off (the distilled recipe: explicit sigmas, guidance_scale 1, STG 0,
modality 1, audio likewise), assembled from the tiny components whose weights
the other fixtures already hold:

  dit_tiny.safetensors              LTX2VideoTransformer3DModel (fixtures_dit.py)
  vae_tiny.safetensors              AutoencoderKLLTX2Video      (fixtures_vae.py)
  audio_vae_tiny.safetensors        AutoencoderKLLTX2Audio      (fixtures_audio.py, decoder only)
  vocoder_tiny.safetensors          LTX2VocoderWithBWE          (fixtures_audio.py)
  text_connectors_tiny.safetensors  LTX2TextConnectors          (fixtures_text.py)

The configs below repeat those scripts' (keep them in step). No text encoder
or tokenizer: the pipeline gets `prompt_embeds` = the connectors fixture's
stacked Gemma states of prompt 0 (left-padded, 16 rows) and its mask; the
scheduler is FlowMatchEulerDiscreteScheduler with LTX-2.5's released config.

Canvas 64×64 (2×2 latent), 17 frames (3 latent frames) at 24 fps, 18 audio
latent frames. Two cases:

  `a`  sigmas [1.0, 0.9875, 0.725, 0.421875]; one 9-frame condition at
       latent index 0 (strobe's continuation), 48×80 uint8 frames, so the
       cover-resize + centre-crop path runs.
  `b`  sigmas TEMPORAL_ROUND [0.975, 0.909375, 0.725, 0.421875] (noise
       scale < 1); the index-0 condition plus two keyframe conditions:
       9 frames at index 1 (2 latent frames appended, strength 0.9) and 3
       frames at index −1 (= 2; trimmed to one pixel frame, the clamped
       temporal extent, strength 0.7). Multi-frame arrays, so no CRF.

`randn_tensor` in the pipeline module is wrapped to record each draw (the
packed video noise, keyframe tokens included, then the packed audio noise).
Each case stores under `<case>.`: `noise_video` [tokens, 16], `noise_audio`
[18, 16], `cond<i>` uint8 [F, H, W, 3], `latents` (the final packed latents,
all tokens, from the step callback), `decoded` (the VAE's [3, F, H, W] output in
[-1, 1]; the script asserts that the pipeline's output_type "np" frames are
exactly `clamp(decoded / 2 + 0.5, 0, 1)`, channels last) and `audio` (the vocoder's
[2, samples] waveform). `prompt.stacked` / `prompt.mask` are shared.

Versions behind the committed file (2026-12-02): torch 2.15.0+cpu,
diffusers 0.43.0 (also in the file metadata).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_pipeline.py
"""

import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import diffusers
from diffusers import AutoencoderKLLTX2Video, FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders.autoencoder_kl_ltx2_audio import AutoencoderKLLTX2Audio
from diffusers.models.condition_embedders.condition_embedder_ltx2 import LTX2TextConnectors
from diffusers.models.transformers.transformer_ltx2 import LTX2VideoTransformer3DModel
from diffusers.pipelines.ltx2 import pipeline_ltx2_condition as plc
from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixtures_dit import TINY as DIT_TINY  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "ltx-model", "tests", "fixtures")
OUT = os.path.join(FIX, "pipeline_tiny.safetensors")

W, H, FRAMES, FPS = 64, 64, 17, 24.0


def load(module, name, allow_missing=()):
    sd = load_file(os.path.join(FIX, name))
    sd = {k: v for k, v in sd.items() if not k.split(".")[0] in ("input", "expected", "output", "in", "out")}
    missing, unexpected = module.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not any(k.startswith(p) for p in allow_missing)]
    assert not missing and not unexpected, (name, missing[:5], unexpected[:5])
    return module.float().eval()


def build():
    dit = load(LTX2VideoTransformer3DModel(**DIT_TINY), "dit_tiny.safetensors")
    vae = load(
        AutoencoderKLLTX2Video(
            in_channels=3,
            out_channels=3,
            latent_channels=16,
            block_out_channels=(16, 32, 32, 32),
            decoder_block_out_channels=(8, 16, 16, 16),
            layers_per_block=(1, 2, 1, 1, 1),
            decoder_layers_per_block=(1, 1, 2, 1, 2),
            spatio_temporal_scaling=(True, True, True, True),
            decoder_spatio_temporal_scaling=(True, True, True, True),
            decoder_inject_noise=(False, False, False, False, False),
            downsample_type=("spatial", "temporal", "spatiotemporal", "spatiotemporal"),
            upsample_type=("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
            upsample_residual=(False, False, True, True),
            upsample_factor=(2, 2, 1, 2),
            timestep_conditioning=False,
            patch_size=4,
            patch_size_t=1,
            resnet_norm_eps=1e-6,
            scaling_factor=1.0,
            encoder_causal=True,
            decoder_causal=False,
            encoder_spatial_padding_mode="zeros",
            decoder_spatial_padding_mode="zeros",
            spatial_compression_ratio=32,
            temporal_compression_ratio=8,
        ),
        "vae_tiny.safetensors",
    )
    audio_vae = load(
        AutoencoderKLLTX2Audio(
            base_channels=16,
            output_channels=2,
            ch_mult=(1, 2, 4),
            num_res_blocks=2,
            attn_resolutions=None,
            in_channels=2,
            resolution=256,
            latent_channels=4,
            norm_type="pixel",
            causality_axis="height",
            mid_block_add_attention=False,
            mel_bins=16,
        ),
        "audio_vae_tiny.safetensors",
        allow_missing=("encoder.",),
    )
    vocoder = load(
        LTX2VocoderWithBWE(
            in_channels=32,
            hidden_channels=32,
            out_channels=2,
            upsample_kernel_sizes=[11, 4],
            upsample_factors=[5, 2],
            resnet_kernel_sizes=[3, 7, 11],
            resnet_dilations=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            act_fn="snakebeta",
            antialias=True,
            antialias_ratio=2,
            antialias_kernel_size=12,
            final_act_fn=None,
            final_bias=False,
            bwe_in_channels=32,
            bwe_hidden_channels=32,
            bwe_out_channels=2,
            bwe_upsample_kernel_sizes=[12, 7, 4],
            bwe_upsample_factors=[6, 3, 2],
            bwe_resnet_kernel_sizes=[3, 7, 11],
            bwe_resnet_dilations=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
            bwe_act_fn="snakebeta",
            bwe_antialias=True,
            bwe_final_act_fn=None,
            bwe_final_bias=False,
            filter_length=32,
            hop_length=12,
            window_length=32,
            num_mel_channels=16,
            input_sampling_rate=16000,
            output_sampling_rate=48000,
        ),
        "vocoder_tiny.safetensors",
    )
    connectors = load(
        LTX2TextConnectors(
            caption_channels=64,
            text_proj_in_factor=4,
            video_connector_num_attention_heads=2,
            video_connector_attention_head_dim=32,
            video_connector_num_layers=2,
            video_connector_num_learnable_registers=8,
            video_gated_attn=True,
            audio_connector_num_attention_heads=2,
            audio_connector_attention_head_dim=16,
            audio_connector_num_layers=2,
            audio_connector_num_learnable_registers=8,
            audio_gated_attn=True,
            connector_rope_base_seq_len=16,
            rope_theta=10000.0,
            rope_double_precision=True,
            causal_temporal_positioning=False,
            rope_type="split",
            per_modality_projections=True,
            video_hidden_dim=64,
            audio_hidden_dim=32,
            proj_bias=True,
        ),
        "text_connectors_tiny.safetensors",
    )
    sched_cfg = os.path.join("/tmp/claude-0/ref/cfg/scheduler_scheduler_config.json")
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(FlowMatchEulerDiscreteScheduler.load_config(sched_cfg))
    return plc.LTX2ConditionPipeline(
        scheduler=scheduler,
        vae=vae,
        audio_vae=audio_vae,
        text_encoder=None,
        tokenizer=None,
        connectors=connectors,
        transformer=dit,
        vocoder=vocoder,
    )


DRAWS = []
_randn = plc.randn_tensor


def recording_randn(*a, **k):
    t = _randn(*a, **k)
    DRAWS.append(t.detach().clone())
    return t


plc.randn_tensor = recording_randn


def frames_u8(g, f, h, w):
    return (torch.rand(f, h, w, 3, generator=g) * 255).round().to(torch.uint8).numpy()


def run(pipe, prompt, mask, conds, sigmas, seed):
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

    out = pipe(
        conditions=[plc.LTX2VideoCondition(frames=c, index=i, strength=s) for c, i, s in conds],
        prompt_embeds=prompt,
        prompt_attention_mask=mask,
        height=H,
        width=W,
        num_frames=FRAMES,
        frame_rate=FPS,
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
    )
    del pipe.vae.decode
    video, audio = out
    assert len(DRAWS) == 2, [d.shape for d in DRAWS]
    frames = torch.from_numpy(np.asarray(video[0])).float()
    # output_type "np" is the decode mapped to [0, 1] and clamped, channels
    # last; only the decode is stored (the Rust test applies the same map).
    want = (final["decoded"][0] / 2 + 0.5).clamp(0, 1).permute(1, 2, 3, 0)
    assert torch.equal(frames, want), (frames - want).abs().max()
    return {
        "noise_video": DRAWS[0][0],
        "noise_audio": DRAWS[1][0],
        "latents": final["latents"][0],
        "decoded": final["decoded"][0],
        "audio": audio[0].float(),
    }


def main():
    torch.manual_seed(0)
    pipe = build()
    text = load_file(os.path.join(FIX, "text_connectors_tiny.safetensors"))
    prompt = text["input.stacked"][:1].float()
    mask = text["input.mask"][:1]

    g = torch.Generator().manual_seed(7)
    c0 = frames_u8(g, 9, 48, 80)
    c1 = frames_u8(g, 9, 72, 64)
    c2 = frames_u8(g, 3, 64, 96)
    cases = {
        "a": ([(c0, 0, 1.0)], [1.0, 0.9875, 0.725, 0.421875], 11),
        "b": ([(c0, 0, 1.0), (c1, 1, 0.9), (c2, -1, 0.7)], [0.975, 0.909375, 0.725, 0.421875], 12),
    }
    tensors = {"prompt.stacked": prompt[0].contiguous(), "prompt.mask": mask[0].to(torch.int64).contiguous()}
    with torch.no_grad():
        for name, (conds, sigmas, seed) in cases.items():
            r = run(pipe, prompt, mask, conds, sigmas, seed)
            for i, (c, _, _) in enumerate(conds):
                tensors[f"{name}.cond{i}"] = torch.from_numpy(c.copy())
            for k, v in r.items():
                tensors[f"{name}.{k}"] = v.contiguous()
            print(name, {k: tuple(v.shape) for k, v in r.items()})
            print("  decoded range", r["decoded"].min().item(), r["decoded"].max().item(),
                  "audio absmax", r["audio"].abs().max().item())
    save_file(
        tensors,
        OUT,
        metadata={"torch": torch.__version__, "diffusers": diffusers.__version__, "python": sys.version.split()[0]},
    )
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    main()
