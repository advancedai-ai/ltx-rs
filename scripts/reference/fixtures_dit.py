"""Parity fixture for the LTX-2.5 audio-video DiT (`LTX2VideoTransformer3DModel`).

Builds the diffusers transformer at a tiny config with every LTX-2.5 feature
flag on (gated attention, cross-attention AdaLN for both modalities with the
prompt AdaLN, split RoPE in double precision, perturbed-attention processors,
no video FFN bias, keyframe embedding, no caption projection), seeded random
weights (the zero-initialised keyframe embedding perturbed), and runs it in
f32 on CPU on seeded inputs with mixed per-token video timesteps (the first
latent frame at timestep 0, as conditioning rows) and a keyframes mask.

Writes `crates/ltx-model/tests/fixtures/dit_tiny.safetensors`: the weights
under their Diffusers names, the inputs under `in.*` and outputs under
`out.*`:

- `out.video` / `out.audio`: the full forward (use_cross_timestep=True, the
  pipelines' default);
- `out.video_nocross` / `out.audio_nocross`: use_cross_timestep=False;
- `out.video_iso` / `out.audio_iso`: isolate_modalities=True;
- `out.video_stg1` / `out.audio_stg1`: spatio_temporal_guidance_blocks=[1]
  (the pipelines' STG pass: perturbation_mask None, so every row of both
  self-attentions in block 1 is perturbed, the value passthrough);
- `out.video_stg01` / `out.audio_stg01`: STG blocks [0, 1];
- `out.block0_video` / `out.block0_audio`: hidden states after block 0 of the
  default forward;
- `out.rope_*`: the RoPE cos / sin tables.

Run: /tmp/claude-0/venv/bin/python scripts/reference/fixtures_dit.py
Versions: torch 2.15.0+cpu, diffusers 0.43.0 (also in the file metadata;
regenerated 2026-12-03 with the STG outputs, the earlier tensors unchanged).
"""

import os
import sys

import torch
from safetensors.torch import save_file

import diffusers
from diffusers.models.transformers.transformer_ltx2 import LTX2VideoTransformer3DModel

OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "crates",
    "ltx-model",
    "tests",
    "fixtures",
    "dit_tiny.safetensors",
)

TINY = dict(
    in_channels=16,
    out_channels=16,
    patch_size=1,
    patch_size_t=1,
    num_attention_heads=2,
    attention_head_dim=32,
    cross_attention_dim=64,
    vae_scale_factors=(8, 32, 32),
    pos_embed_max_pos=20,
    base_height=2048,
    base_width=2048,
    gated_attn=True,
    cross_attn_mod=True,
    audio_in_channels=16,
    audio_out_channels=16,
    audio_patch_size=1,
    audio_patch_size_t=1,
    audio_num_attention_heads=2,
    audio_attention_head_dim=16,
    audio_cross_attention_dim=32,
    audio_scale_factor=4,
    audio_pos_embed_max_pos=20,
    audio_sampling_rate=16000,
    audio_hop_length=160,
    audio_gated_attn=True,
    audio_cross_attn_mod=True,
    num_layers=2,
    activation_fn="gelu-approximate",
    qk_norm="rms_norm_across_heads",
    norm_elementwise_affine=False,
    norm_eps=1e-6,
    caption_channels=64,
    attention_bias=True,
    attention_out_bias=True,
    rope_theta=10000.0,
    rope_double_precision=True,
    causal_offset=1,
    timestep_scale_multiplier=1000,
    cross_attn_timestep_scale_multiplier=1000,
    rope_type="split",
    use_prompt_embeddings=False,
    perturbed_attn=True,
    ff_bias=False,
    audio_ff_bias=True,
    use_prompt_adaln_single=True,
    use_keyframes_abs_pos_embedding=True,
)

F, H, W = 3, 4, 5  # latent frames, height, width
NA = 7  # audio latent frames
LT = 8  # text tokens
FPS = 24.0
T_VIDEO = 730.5
T_AUDIO = 655.25


def main():
    torch.manual_seed(0)
    model = LTX2VideoTransformer3DModel(**TINY).float().eval()
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        for name, p in model.named_parameters():
            if name == "keyframes_abs_pos_embedding":
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
            elif name.endswith(".bias"):
                # Default biases are small uniform; widen them so they matter.
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
            elif "norm_q" in name or "norm_k" in name:
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif "to_gate_logits.weight" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)

    nv = F * H * W
    gi = torch.Generator().manual_seed(2)
    video = torch.randn(1, nv, TINY["in_channels"], generator=gi)
    audio = torch.randn(1, NA, TINY["audio_in_channels"], generator=gi)
    ctx_v = torch.randn(1, LT, TINY["cross_attention_dim"], generator=gi)
    ctx_a = torch.randn(1, LT, TINY["audio_cross_attention_dim"], generator=gi)
    # Conditioning rows (the first latent frame) carry timestep 0.
    cond = torch.zeros(1, nv)
    cond[:, : H * W] = 1.0
    t_video = torch.tensor([T_VIDEO]).unsqueeze(-1) * (1 - cond)
    t_audio = torch.tensor([T_AUDIO])
    sigma = torch.tensor([T_VIDEO])
    keyframes = torch.zeros(1, nv, 1)
    keyframes[:, : H * W] = 1.0

    def run(**kw):
        with torch.no_grad():
            return model(
                hidden_states=video,
                audio_hidden_states=audio,
                encoder_hidden_states=ctx_v,
                audio_encoder_hidden_states=ctx_a,
                timestep=t_video,
                audio_timestep=t_audio,
                sigma=sigma,
                audio_sigma=t_audio,
                encoder_attention_mask=torch.ones(1, LT),
                audio_encoder_attention_mask=torch.ones(1, LT),
                num_frames=F,
                height=H,
                width=W,
                fps=FPS,
                audio_num_frames=NA,
                video_keyframes_mask=keyframes,
                return_dict=False,
                **kw,
            )

    block0 = {}

    def hook(_m, _inp, out):
        block0["video"], block0["audio"] = out

    h = model.transformer_blocks[0].register_forward_hook(hook)
    v, a = run(use_cross_timestep=True)
    h.remove()
    v_nc, a_nc = run(use_cross_timestep=False)
    v_iso, a_iso = run(use_cross_timestep=True, isolate_modalities=True)
    v_stg1, a_stg1 = run(use_cross_timestep=True, spatio_temporal_guidance_blocks=[1])
    v_stg01, a_stg01 = run(use_cross_timestep=True, spatio_temporal_guidance_blocks=[0, 1])
    assert not torch.equal(v_stg1, v) and not torch.equal(a_stg1, a)

    vc = model.rope.prepare_video_coords(1, F, H, W, "cpu", fps=FPS)
    ac = model.audio_rope.prepare_audio_coords(1, NA, "cpu")
    rope_v = model.rope(vc)
    rope_a = model.audio_rope(ac)
    rope_cv = model.cross_attn_rope(vc[:, 0:1, :])
    rope_ca = model.cross_attn_audio_rope(ac[:, 0:1, :])

    tensors = {k: p.detach().contiguous() for k, p in model.state_dict().items()}
    tensors.update(
        {
            "in.video": video[0],
            "in.audio": audio[0],
            "in.ctx_video": ctx_v[0],
            "in.ctx_audio": ctx_a[0],
            "in.t_video": t_video[0],
            "in.t_audio": t_audio,
            "in.sigma": sigma,
            "in.keyframes": keyframes[0, :, 0],
            "out.video": v[0],
            "out.audio": a[0],
            "out.video_nocross": v_nc[0],
            "out.audio_nocross": a_nc[0],
            "out.video_iso": v_iso[0],
            "out.audio_iso": a_iso[0],
            "out.video_stg1": v_stg1[0],
            "out.audio_stg1": a_stg1[0],
            "out.video_stg01": v_stg01[0],
            "out.audio_stg01": a_stg01[0],
            "out.block0_video": block0["video"][0],
            "out.block0_audio": block0["audio"][0],
            "out.rope_video_cos": rope_v[0][0],
            "out.rope_video_sin": rope_v[1][0],
            "out.rope_audio_cos": rope_a[0][0],
            "out.rope_audio_sin": rope_a[1][0],
            "out.rope_cross_video_cos": rope_cv[0][0],
            "out.rope_cross_video_sin": rope_cv[1][0],
            "out.rope_cross_audio_cos": rope_ca[0][0],
            "out.rope_cross_audio_sin": rope_ca[1][0],
        }
    )
    tensors = {k: t.float().contiguous() for k, t in tensors.items()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    save_file(
        tensors,
        OUT,
        metadata={
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "python": sys.version.split()[0],
        },
    )
    print(f"wrote {OUT}: {len(tensors)} tensors, torch {torch.__version__}, diffusers {diffusers.__version__}")
    print("video out absmax", v.abs().max().item(), "audio", a.abs().max().item())


if __name__ == "__main__":
    main()
