"""Parity fixtures for the other modes of LTX-2.5's latent upsampler
(`LTX2LatentUpsamplerModel`, diffusers 0.43.0
`models/latent_upscaler/latent_upscaler_ltx2.py`): the temporal ×2 one
(`temporal_latent_upsampler/`), spatio-temporal ×2, the rational resampler
(scale 1.5: ×3 shuffle + stride-2 blur; scale 2: the shuffle alone, the
`upsampler.conv` key) and `dims = 2` (every conv and GroupNorm per frame;
plain ×2 and the scale-0.75 resampler).

Each mode is built at `LatentUpsamplerConfig::tiny_with(mode, dims)` (16
latent channels, 32 mid, one block per stage) with seeded random weights
(GroupNorm affines perturbed away from 1 / 0), run in f32 on CPU on a seeded
latent, and written with `input.x`, `expected.up` (after the upsampler
block) and `expected.out` to
`crates/ltx-model/tests/fixtures/latent_upsampler_<mode>_tiny.safetensors`,
which `cargo test -p ltx-model --test parity_upsampler_modes` matches on the
CPU backend.

Versions behind the committed files (2026-12-04): torch 2.15.0+cpu,
diffusers 0.43.0 (also in the file metadata).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_upsampler_modes.py
"""
import pathlib
import sys

import torch
from safetensors.torch import save_file

import diffusers
from diffusers.models.latent_upscaler.latent_upscaler_ltx2 import LTX2LatentUpsamplerModel

BASE = dict(in_channels=16, mid_channels=32, num_blocks_per_stage=1)

# name: (config overrides, input [c, f, h, w])
MODES = {
    "temporal": (dict(dims=3, spatial_upsample=False, temporal_upsample=True, use_rational_resampler=True),
                 (16, 3, 4, 5)),
    "spatiotemporal": (dict(dims=3, spatial_upsample=True, temporal_upsample=True), (16, 3, 3, 4)),
    "rational15": (dict(dims=3, spatial_upsample=True, temporal_upsample=False, use_rational_resampler=True,
                        rational_spatial_scale=1.5), (16, 2, 4, 5)),
    "rational2": (dict(dims=3, spatial_upsample=True, temporal_upsample=False, use_rational_resampler=True,
                       rational_spatial_scale=2.0), (16, 2, 3, 4)),
    "dims2": (dict(dims=2, spatial_upsample=True, temporal_upsample=False, use_rational_resampler=False),
              (16, 3, 4, 5)),
    "dims2_rational075": (dict(dims=2, spatial_upsample=True, temporal_upsample=False, use_rational_resampler=True,
                               rational_spatial_scale=0.75), (16, 2, 5, 6)),
}

root = pathlib.Path(__file__).resolve().parents[2]


def build(over, seed=0):
    torch.manual_seed(seed)
    m = LTX2LatentUpsamplerModel(**BASE, **over).float().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                if name.endswith("weight"):
                    p.copy_(1.0 + 0.3 * torch.randn_like(p))
                else:
                    p.copy_(0.2 * torch.randn_like(p))
    return m


def upsample_block(m, h):
    """The model's own upsampler step, as `forward` runs it."""
    b = h.shape[0]
    if m.dims == 2:
        # h is [B*F, C, H, W] here.
        return m.upsampler(h)
    if m.temporal_upsample:
        return m.upsampler(h)[:, :, 1:]
    h = h.permute(0, 2, 1, 3, 4).flatten(0, 1)
    h = m.upsampler(h)
    return h.unflatten(0, (b, -1)).permute(0, 2, 1, 3, 4)


def main():
    for i, (name, (over, shape)) in enumerate(MODES.items()):
        m = build(over, seed=i)
        g = torch.Generator().manual_seed(100 + i)
        x = torch.randn(1, *shape, generator=g) * 1.5 + 0.3
        with torch.no_grad():
            h = x
            if m.dims == 2:
                h = h.permute(0, 2, 1, 3, 4).flatten(0, 1)
            h = m.initial_activation(m.initial_norm(m.initial_conv(h)))
            for blk in m.res_blocks:
                h = blk(h)
            u = upsample_block(m, h)
            if m.dims == 2:
                u = u.unflatten(0, (1, -1)).permute(0, 2, 1, 3, 4)
            y = m(x)
        sd = {k: v.contiguous() for k, v in m.state_dict().items()}
        sd["input.x"] = x[0].contiguous()
        sd["expected.up"] = u[0].contiguous()
        sd["expected.out"] = y[0].contiguous()
        out = root / f"crates/ltx-model/tests/fixtures/latent_upsampler_{name}_tiny.safetensors"
        save_file(sd, out, metadata={"torch": torch.__version__, "diffusers": diffusers.__version__,
                                     "python": sys.version.split()[0]})
        print(out.name, tuple(x.shape[1:]), "->", tuple(y.shape[1:]), out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
