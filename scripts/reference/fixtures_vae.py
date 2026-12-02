"""Parity fixture for the LTX-2.5 video VAE (`AutoencoderKLLTX2Video`).

Builds diffusers' module at a tiny config with seeded random weights, runs it
in f32 on CPU and writes weights + inputs + outputs to
`crates/ltx-model/tests/fixtures/vae_tiny.safetensors`, which
`cargo test -p ltx-model --test parity_vae` matches on the CPU backend.

Versions behind the committed file (2026-12-02): torch 2.15.0+cpu,
diffusers 0.43.0, transformers 5.25.0 (unused here).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_vae.py

The tiny config (`VaeConfig::tiny()` in crates/ltx-model/src/vae.rs; keep
both in step) keeps the real config's structure — causal encoder with the
spatial / temporal / spatiotemporal / spatiotemporal downsamplers, a
non-causal decoder with spatiotemporal / spatiotemporal / temporal / spatial
upsamplers at factors 2 / 1 / 2 / 2 (reversed order), zero spatial padding,
patch 4, no timestep conditioning, no noise — at 16 latent channels (the tiny
pipeline contract). It deliberately covers two paths the released config
never takes: the encoder's temporal block has group size 1, and two decoder
up blocks run `upsample_residual` while one has a `conv_in` resnet whose
channel count changes (LayerNorm + 1×1 shortcut).
"""
import pathlib
import torch
from safetensors.torch import save_file
from diffusers import AutoencoderKLLTX2Video

root = pathlib.Path(__file__).resolve().parents[2]
out_dir = root / "crates/ltx-model/tests/fixtures"
out_dir.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)

vae = AutoencoderKLLTX2Video(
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
).eval()

with torch.no_grad():
    for name, p in vae.named_parameters():
        if "norm" in name and name.endswith("weight"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif name.endswith("bias"):
            p.copy_(0.1 * torch.randn_like(p))
        else:
            fan_in = p.shape[1:].numel() if p.ndim > 1 else 1
            p.copy_(torch.randn_like(p) / fan_in**0.5)
    vae.latents_mean.copy_(0.3 * torch.randn(16))
    vae.latents_std.copy_(0.5 + torch.rand(16))

pixels = torch.rand(1, 3, 9, 64, 64) * 2 - 1
latent = torch.randn(1, 16, 2, 2, 2)

stages = {}


def hook(name):
    def f(_m, _i, o):
        stages[name] = o[0].detach().clone()
    return f


dec = vae.decoder
dec.conv_in.register_forward_hook(hook("dec.conv_in"))
dec.mid_block.register_forward_hook(hook("dec.mid"))
for i, b in enumerate(dec.up_blocks):
    b.register_forward_hook(hook(f"dec.up{i}"))
enc = vae.encoder
enc.conv_in.register_forward_hook(hook("enc.conv_in"))
for i, b in enumerate(enc.down_blocks):
    b.register_forward_hook(hook(f"enc.down{i}"))
enc.mid_block.register_forward_hook(hook("enc.mid"))

with torch.no_grad():
    post = vae.encode(pixels).latent_dist
    mean = post.mode()
    # the conditioning pipeline's `_normalize_latents` (scaling factor 1)
    norm = (mean - vae.latents_mean.view(1, -1, 1, 1, 1)) / vae.latents_std.view(1, -1, 1, 1, 1)
    frames = vae.decode(latent).sample
    # the pipelines' `_denormalize_latents` then decode
    denorm = latent * vae.latents_std.view(1, -1, 1, 1, 1) + vae.latents_mean.view(1, -1, 1, 1, 1)

sd = {k: v.detach().float().contiguous().clone() for k, v in vae.state_dict().items()}
sd.update({
    "input.pixels": pixels[0].contiguous(),
    "expected.mean": mean[0].contiguous(),
    "expected.mean_normalized": norm[0].contiguous(),
    "input.latent": latent[0].contiguous(),
    "expected.frames": frames[0].contiguous(),
    "expected.latent_denormalized": denorm[0].contiguous(),
})
for k, v in stages.items():
    sd[f"expected.{k}"] = v.contiguous()
save_file(sd, out_dir / "vae_tiny.safetensors")
n = sum(v.numel() for v in sd.values())
print("vae", tuple(mean.shape), tuple(frames.shape), f"{n} floats")
for k, v in sorted(stages.items()):
    print(" ", k, tuple(v.shape))
