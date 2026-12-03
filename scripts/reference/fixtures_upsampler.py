"""Parity fixture for LTX-2.5's latent upsampler (`LTX2LatentUpsamplerModel`,
diffusers 0.43.0 `models/latent_upscaler/latent_upscaler_ltx2.py`).

Builds the module at a tiny config with the released structure (dims 3,
spatial ×2, no temporal upsample, `use_rational_resampler=False`) and seeded
random weights (GroupNorm affines perturbed away from 1 / 0), runs it in f32
on CPU on a seeded [1, 16, 3, 4, 5] latent (16 channels: the tiny pipeline
contract) and writes the weights plus `input.x`, `expected.pre` (after the
first-stage res blocks) and `expected.out` [16, 3, 8, 10] to
`crates/ltx-model/tests/fixtures/latent_upsampler_tiny.safetensors`, which
`cargo test -p ltx-model --test parity_upsampler` matches on the CPU backend.
The tiny config is `LatentUpsamplerConfig::tiny()`; keep both in step.

Versions behind the committed file (2026-12-03): torch 2.15.0+cpu,
diffusers 0.43.0 (also in the file metadata).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_upsampler.py
"""
import pathlib
import sys

import torch
from safetensors.torch import save_file

import diffusers
from diffusers.models.latent_upscaler.latent_upscaler_ltx2 import LTX2LatentUpsamplerModel

TINY = dict(
    in_channels=16,
    mid_channels=64,
    num_blocks_per_stage=1,
    dims=3,
    spatial_upsample=True,
    temporal_upsample=False,
    rational_spatial_scale=2.0,
    use_rational_resampler=False,
)

root = pathlib.Path(__file__).resolve().parents[2]
out = root / "crates/ltx-model/tests/fixtures/latent_upsampler_tiny.safetensors"


def build(seed=0):
    torch.manual_seed(seed)
    m = LTX2LatentUpsamplerModel(**TINY).float().eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                if name.endswith("weight"):
                    p.copy_(1.0 + 0.3 * torch.randn_like(p))
                else:
                    p.copy_(0.2 * torch.randn_like(p))
    return m


def main():
    m = build()
    g = torch.Generator().manual_seed(1)
    # Denormalised-latent-like values: not centred, not unit scale.
    x = torch.randn(1, 16, 3, 4, 5, generator=g) * 1.5 + 0.3
    with torch.no_grad():
        h = m.initial_activation(m.initial_norm(m.initial_conv(x)))
        for b in m.res_blocks:
            h = b(h)
        y = m(x)
    sd = {k: v.contiguous() for k, v in m.state_dict().items()}
    sd["input.x"] = x[0].contiguous()
    sd["expected.pre"] = h[0].contiguous()
    sd["expected.out"] = y[0].contiguous()
    save_file(sd, out, metadata={"torch": torch.__version__, "diffusers": diffusers.__version__,
                                 "python": sys.version.split()[0]})
    print(out, tuple(y.shape), out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
