"""Parity fixture for LTX-2.5's audio VAE encoder and its mel front end.

diffusers 0.43.0's LTX-2 pipelines never call `AutoencoderKLLTX2Audio.encode`;
the library's one waveform → audio-latent path is the Echo modular
pipeline's `_encode_audio` (`modular_pipelines/echo/encoders.py`, the LTX-2
audio VAE behind it): stereo, torchaudio resample to the VAE's rate,
MelSpectrogram (n_fft 1024, hop 160, Slaney mel scale and norm, power 1),
`log(clamp(·, 1e-5))`, `encode(mel).latent_dist.mode()`, then the per-feature
normalisation. This script calls that function itself.

The tiny audio VAE is the one of `fixtures_audio.py` (its decoder and
`latents_mean` / `latents_std` are read from `audio_vae_tiny.safetensors`,
which holds no encoder); the encoder gets seeded random weights here.

Writes `crates/ltx-model/tests/fixtures/audio_encoder_tiny.safetensors`:
the encoder weights + mean / std under their Diffusers keys, `input.wave`
[2, 8820] (0.4 s at 22.05 kHz, so the resampler runs), `output.resampled`
[2, 6400], `output.mel` [2, 41, 16], `output.moments` [8, 11, 4],
`output.latents` [4, 11, 4] (the mode, raw) and `output.packed` [11, 16]
(normalised), plus `input.wave16` / `output.mel16` (a 16 kHz mono clip: no
resampling, the duplicated channel).

Versions: torch 2.15.0+cpu, diffusers 0.43.0, torchaudio 2.11.1+cpu (the
CPU wheel, installed with --no-deps into a side directory on PYTHONPATH;
its MelSpectrogram / resample are pure Python over torch).

    PYTHONPATH=/tmp/claude-0/cond/pylib /tmp/claude-0/venv/bin/python scripts/reference/fixtures_audio_encoder.py
"""

import math
import os
import sys

import torch
import torchaudio
from safetensors.torch import load_file, save_file

import diffusers
from diffusers.models.autoencoders.autoencoder_kl_ltx2_audio import AutoencoderKLLTX2Audio
from diffusers.modular_pipelines.echo import encoders as echo

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "ltx-model", "tests", "fixtures")


def main():
    vae = AutoencoderKLLTX2Audio(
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
    ).eval()
    sd = {k: v for k, v in load_file(os.path.join(FIX, "audio_vae_tiny.safetensors")).items()
          if not k.startswith(("input.", "output."))}
    missing, unexpected = vae.load_state_dict(sd, strict=False)
    assert all(k.startswith("encoder.") for k in missing) and not unexpected, (missing[:4], unexpected[:4])
    gen = torch.Generator().manual_seed(21)
    with torch.no_grad():
        for name, p in vae.encoder.named_parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(p[0].numel()))
            else:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.2)

    rate = 22050
    n = int(0.4 * rate)
    t = torch.arange(n, dtype=torch.float64) / rate
    wave = torch.stack([
        0.4 * torch.sin(2 * math.pi * 440 * t) + 0.2 * torch.sin(2 * math.pi * 3150 * t),
        0.3 * torch.sin(2 * math.pi * 220 * t + 0.5) + 0.1 * torch.sin(2 * math.pi * 7000 * t),
    ]).float()
    wave = wave + 0.05 * torch.randn(wave.shape, generator=gen)

    out = {}
    real_mel = torchaudio.transforms.MelSpectrogram.forward

    def tap_mel(self, x):
        y = real_mel(self, x)
        out.setdefault("resampled", x.detach().clone())
        return y

    torchaudio.transforms.MelSpectrogram.forward = tap_mel
    real_encode = vae.encode

    def tap_encode(x, *a, **k):
        out.setdefault("mel", x.detach().clone())
        r = real_encode(x, *a, **k)
        out.setdefault("moments", r.latent_dist.parameters.detach().clone())
        return r

    vae.encode = tap_encode
    with torch.no_grad():
        packed4 = echo._encode_audio(vae, vae.latents_mean, vae.latents_std, wave, rate, torch.device("cpu"))
        first = dict(out)
        out.clear()
        mono = 0.3 * torch.sin(2 * math.pi * 500 * torch.arange(4000) / 16000) + 0.02 * torch.randn(4000, generator=gen)
        echo._encode_audio(vae, vae.latents_mean, vae.latents_std, mono, 16000, torch.device("cpu"))
    # `_encode_audio` returns the normalised [1, C, L, M]; pack to [L, C·M].
    c, l, m = packed4.shape[1:]
    packed = packed4[0].permute(1, 0, 2).reshape(l, c * m)
    moments = first["moments"][0]
    tensors = {k: v.contiguous() for k, v in vae.state_dict().items() if not k.startswith("decoder.")}
    tensors.update({
        "input.wave": wave.contiguous(),
        "output.resampled": first["resampled"].contiguous(),
        "output.mel": first["mel"][0].contiguous(),
        "output.moments": moments.contiguous(),
        "output.latents": moments[: vae.config.latent_channels].clone(),
        "output.packed": packed.contiguous(),
        "input.wave16": mono.float().contiguous(),
        "output.mel16": out["mel"][0].contiguous(),
    })
    for k, v in tensors.items():
        if k.startswith(("input", "output")):
            print(k, tuple(v.shape))
    meta = {"torch": torch.__version__, "diffusers": diffusers.__version__, "torchaudio": torchaudio.__version__}
    path = os.path.join(FIX, "audio_encoder_tiny.safetensors")
    save_file(tensors, path, metadata=meta)
    print(f"wrote {path} ({os.path.getsize(path)} bytes)")


if __name__ == "__main__":
    main()
