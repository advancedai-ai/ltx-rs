"""Parity fixtures for LTX-2.5's diffusion video decoder (diffusers 0.43.0
`models/autoencoders/ltx2_diffusion_decoder.py`,
`LTX2VideoDiffusionDecoderModel`) and its pipeline
(`pipelines/ltx2/pipeline_ltx2_diffusion_decode.py`,
`LTX2VideoDiffusionDecodePipeline`).

A tiny random-weight decoder (16 latent channels, head_dim 16, stages
64/32/32/32/16 with the real strides, patch 2) decodes a 2×3×3 latent:
stage grids 4×3×3 (two trailing ghost frames) → 4×6×6 → 7×6×6 → 13×12×12 →
25×24×24, cropped to the 9×24×24 stage-5 grid, 9×48×48 pixels. The kernels
are non-cubic and the stage-5 window (5, 7, 7) is smaller than its grid, so
the inward border shift is exercised.

Attention: diffusers' default processor is FlexAttention with a BlockMask,
which needs a compiled kernel; the fixture swaps in a dense SDPA processor
whose boolean mask is the same `mask_mod` (window centred, shifted inward:
`start = clamp(i − k//2, 0, n − k)`), i.e. NATTEN's `na3d`.

Noise: `randn_tensor` in the decoder module is wrapped so the draws made
with the generator are recorded and replayed by the Rust test.

`diffusion_decoder_tiny.safetensors`: the weights (checkpoint names,
`decoder.` prefix + `latents_mean` / `latents_std`), `input.latent`
(denormalised, `[16, F, H, W]`), `input.noise` (`[3, F, H, W]`),
`expected.context` (the stage-4 context, `[rows, 16]`), `expected.x0` (the
default one-step x0 decode) and `expected.steps2` (two Euler steps on the
same noise, `num_inference_steps=2`).

`diffusion_decode_pipeline_tiny.safetensors`: the pipeline end to end with
`denormalize=True` (the decoder's own latent statistics, no VAE),
`output_type="pt"`: `input.latent` (normalised), `input.noise`,
`expected.video` (`[3, F, H, W]` in [0, 1]).

Versions behind the committed files (2026-12-04): torch 2.15.0+cpu,
diffusers 0.43.0 (also in the file metadata).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_diffusion_decoder.py
"""
import json
import pathlib
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import diffusers
import diffusers.models.autoencoders.ltx2_diffusion_decoder as dd
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.models.autoencoders.ltx2_diffusion_decoder import (
    LTX2VideoDiffusionDecoderModel,
    LTX2VideoVaeNeighborhoodAttention,
)
from diffusers.pipelines.ltx2.pipeline_ltx2_diffusion_decode import LTX2VideoDiffusionDecodePipeline

root = pathlib.Path(__file__).resolve().parents[2]
fixtures = root / "crates/ltx-model/tests/fixtures"

CONFIG = dict(
    out_channels=3,
    latent_channels=16,
    patch_size=2,
    scaling_factor=1.0,
    decoder_head_dim=16,
    decoder_stage_channels=(64, 32, 32, 32, 16),
    decoder_stage_depths=(1, 2, 1, 1, 2),
    decoder_stage_kernels=((3, 3, 3), (3, 5, 5), (3, 5, 5), (3, 5, 5)),
    decoder_upsample_strides=((1, 2, 2), (2, 1, 1), (2, 2, 2), (2, 2, 2)),
    decoder_upsample_channel_reductions=(2, 1, 1, 2),
    decoder_stage5_kernel=(5, 7, 7),
    decoder_t_emb_dim=32,
    decoder_timestep_scale_multiplier=1000.0,
    decoder_model_output_type="x0",
    decoder_num_inference_steps=1,
    spatial_compression_ratio=16,
    temporal_compression_ratio=8,
)


class DenseNeighborhood:
    """`LTX2VideoVaeNeighborhoodAttnProcessor` with the flex BlockMask replaced by
    the same window as a dense boolean SDPA mask."""

    def __call__(self, attn, hidden_states, block_mask=None):
        b, t, h, w, _ = hidden_states.shape
        q, k, v = attn.project_qkv(hidden_states)
        n = t * h * w
        q, k, v = (x.reshape(b, n, attn.heads, attn.head_dim).transpose(1, 2) for x in (q, k, v))
        kt, kh, kw = (min(a, s) for a, s in zip(attn.kernel_size, (t, h, w)))
        idx = torch.arange(n)
        it, ih, iw = idx // (h * w), (idx % (h * w)) // w, idx % w

        def win(i, size, ker):
            s = torch.clamp(i - ker // 2, 0, size - ker)
            return (i[None, :] >= s[:, None]) & (i[None, :] < s[:, None] + ker)

        mask = win(it, t, kt) & win(ih, h, kh) & win(iw, w, kw)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
        o = o.transpose(1, 2).reshape(b, t, h, w, attn.heads * attn.head_dim)
        return attn.to_out[0](o)


def build():
    torch.manual_seed(0)
    m = LTX2VideoDiffusionDecoderModel(**CONFIG).float().eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
            elif name.endswith("scale_shift_table"):
                p.copy_(0.2 * torch.randn(p.shape, generator=g))
        m.latents_mean.copy_(0.3 * torch.randn(16, generator=g))
        m.latents_std.copy_(0.5 + torch.rand(16, generator=g))
    for mod in m.modules():
        if isinstance(mod, LTX2VideoVaeNeighborhoodAttention):
            mod.processor = DenseNeighborhood()
    return m


draws = []
_randn = dd.randn_tensor


def recording_randn(*a, **kw):
    x = _randn(*a, **kw)
    draws.append(x.clone())
    return x


def main():
    dd.randn_tensor = recording_randn
    m = build()
    meta = {"torch": torch.__version__, "diffusers": diffusers.__version__,
            "python": sys.version.split()[0], "config": json.dumps(CONFIG)}
    weights = {k: v.contiguous() for k, v in m.state_dict().items()}

    g = torch.Generator().manual_seed(2)
    z = torch.randn(1, 16, 2, 3, 3, generator=g)
    dec = m.decoder
    with torch.no_grad():
        ctx = dec.forward_stage_4(dec.forward_stages_1_to_3(z))
        draws.clear()
        x0 = m.decode(z, generator=torch.Generator().manual_seed(3), return_dict=False)[0]
        (noise,) = draws
        draws.clear()
        s2 = m.decode(z, generator=torch.Generator().manual_seed(3), num_inference_steps=2,
                      return_dict=False)[0]
        assert torch.equal(draws[0], noise)
    sd = dict(weights)
    sd["input.latent"] = z[0].contiguous()
    sd["input.noise"] = noise[0].contiguous()
    sd["expected.context"] = ctx[0].reshape(-1, ctx.shape[-1]).contiguous()
    sd["expected.x0"] = x0[0].contiguous()
    sd["expected.steps2"] = s2[0].contiguous()
    out = fixtures / "diffusion_decoder_tiny.safetensors"
    save_file(sd, out, metadata=meta)
    print(out, out.stat().st_size, "bytes", "x0", tuple(x0.shape), "ctx", tuple(ctx.shape))

    pipe = LTX2VideoDiffusionDecodePipeline(diffusion_decoder=m, scheduler=FlowMatchEulerDiscreteScheduler())
    zn = torch.randn(1, 16, 2, 3, 3, generator=g)
    with torch.no_grad():
        draws.clear()
        video = pipe(zn, generator=torch.Generator().manual_seed(4), output_type="pt", return_dict=False)[0]
        (pnoise,) = draws
    # `postprocess_video(..., "pt")`: `(B, F, C, H, W)` in [0, 1].
    sd = {
        "input.latent": zn[0].contiguous(),
        "input.noise": pnoise[0].contiguous(),
        "expected.video": video[0].permute(1, 0, 2, 3).contiguous(),
    }
    out = fixtures / "diffusion_decode_pipeline_tiny.safetensors"
    save_file(sd, out, metadata=meta)
    print(out, out.stat().st_size, "bytes", "video", tuple(video.shape))


if __name__ == "__main__":
    main()
