"""Parity fixtures for LTX-2.5's audio output path: the audio VAE decoder
(`AutoencoderKLLTX2Audio`) and the vocoder with bandwidth extension
(`LTX2VocoderWithBWE`), at tiny configs with seeded random weights.

Versions used to write the committed fixtures: torch 2.x CPU (printed into the
file metadata), diffusers 0.43.0, f32 on CPU.

Writes `crates/ltx-model/tests/fixtures/audio_vae_tiny.safetensors` and
`vocoder_tiny.safetensors`: the module weights under their Diffusers keys
plus `input.*` / `output.*` tensors.

Tiny pipeline contract: audio VAE latent_channels 4, mel_bins 16 (latent mel
bins 4, so packed audio latents are 16 wide and `base_channels` is 16, the
length of `latents_mean` / `latents_std`).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_audio.py
"""

import math
import os
import sys

import torch

import diffusers  # noqa: E402
from diffusers.models.autoencoders.autoencoder_kl_ltx2_audio import AutoencoderKLLTX2Audio  # noqa: E402
from diffusers.pipelines.ltx2.pipeline_ltx2 import LTX2Pipeline  # noqa: E402
from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "../../crates/ltx-model/tests/fixtures")


def perturb(module, gen, scale=0.2):
    """Random weights everywhere; zero-initialised parameters matter too."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.ndim >= 2:
                fan_in = p[0].numel()
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(fan_in))
            else:
                p.copy_(torch.randn(p.shape, generator=gen) * scale)


def audio_vae(gen):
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
    perturb(vae, gen)
    with torch.no_grad():
        vae.latents_mean.copy_(torch.randn(16, generator=gen) * 0.3)
        vae.latents_std.copy_(torch.rand(16, generator=gen) + 0.5)
    lc, lm, frames = 4, 4, 7
    packed = torch.randn(1, frames, lc * lm, generator=gen)
    with torch.no_grad():
        z = LTX2Pipeline._denormalize_audio_latents(packed, vae.latents_mean, vae.latents_std)
        z = LTX2Pipeline._unpack_audio_latents(z, frames, num_mel_bins=lm)
        mel = vae.decode(z, return_dict=False)[0]
    tensors = {k: v.contiguous() for k, v in vae.state_dict().items() if not k.startswith("encoder.")}
    tensors["input.packed"] = packed[0].contiguous()
    tensors["output.latents"] = z[0].contiguous()
    tensors["output.mel"] = mel[0].contiguous()
    print("audio vae: latents", tuple(z.shape), "mel", tuple(mel.shape))
    return tensors, mel


def stft_basis(n_fft, win):
    """Hann-windowed DFT basis `[2 · (n_fft/2 + 1), 1, n_fft]` (real rows, then imaginary)."""
    n = torch.arange(n_fft, dtype=torch.float64)
    window = torch.hann_window(win, periodic=True, dtype=torch.float64)
    k = torch.arange(n_fft // 2 + 1, dtype=torch.float64)[:, None]
    ang = 2 * math.pi * k * n / n_fft
    basis = torch.cat([torch.cos(ang) * window, -torch.sin(ang) * window], 0)
    return basis[:, None, :].float()


def vocoder(gen, mel):
    voc = LTX2VocoderWithBWE(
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
    ).eval()
    perturb(voc, gen, scale=0.3)
    with torch.no_grad():
        voc.mel_stft.stft_fn.forward_basis.copy_(stft_basis(32, 32))
        voc.mel_stft.stft_fn.inverse_basis.copy_(stft_basis(32, 32))
        voc.mel_stft.mel_basis.copy_(torch.rand(16, 17, generator=gen) * 0.2)
        # Keep the waveforms mostly inside the final clamp to [-1, 1].
        voc.vocoder.conv_out.weight.mul_(0.05)
        voc.bwe_generator.conv_out.weight.mul_(0.05)
    with torch.no_grad():
        wave1 = voc.vocoder(mel)
        n = wave1.shape[-1]
        x = wave1
        rem = n % 12
        if rem:
            x = torch.nn.functional.pad(x, (0, 12 - rem))
        log_mel, _, _, _ = voc.mel_stft(x.flatten(0, 1))
        residual = voc.bwe_generator(log_mel.unflatten(0, (1, 2)).transpose(2, 3))
        out = voc(mel)
    # The filters (`*.filter`) are persistent buffers in the real checkpoint;
    # the resampler's is not (computed from its formula).
    tensors = {k: v.contiguous() for k, v in voc.state_dict().items()}
    tensors["input.mel"] = mel[0].contiguous()
    tensors["output.stage1"] = wave1[0].contiguous()
    tensors["output.log_mel"] = log_mel.contiguous()
    tensors["output.bwe_residual"] = residual[0].contiguous()
    tensors["output.waveform"] = out[0].contiguous()
    print("vocoder: stage1", tuple(wave1.shape), "log_mel", tuple(log_mel.shape), "out", tuple(out.shape))
    return tensors


def main():
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(1234)
    os.makedirs(OUT, exist_ok=True)
    meta = {"torch": torch.__version__, "diffusers": diffusers.__version__}
    vae_t, mel = audio_vae(gen)
    save_file(vae_t, os.path.join(OUT, "audio_vae_tiny.safetensors"), metadata=meta)
    voc_t = vocoder(gen, mel)
    save_file(voc_t, os.path.join(OUT, "vocoder_tiny.safetensors"), metadata=meta)
    print(meta)


if __name__ == "__main__":
    main()
