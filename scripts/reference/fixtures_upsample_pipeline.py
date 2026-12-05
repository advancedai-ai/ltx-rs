"""Parity fixture for `LTX2LatentUpsamplePipeline`'s AdaIN and tone map
(diffusers 0.43.0 `pipelines/ltx2/pipeline_ltx2_latent_upsample.py`:
`adain_factor`, `tone_map_compression_ratio`).

Runs the pipeline itself (`latents=` a denormalised tiny latent,
`output_type="latent"`, no VAE: the latent path never touches it) on the
tiny ×2 upsampler of `fixtures_upsampler.py` (same seed, so the weights are
those of `latent_upsampler_tiny.safetensors`, which the test loads) for
three option sets, and writes `input.x` and `expected.<case>` to
`crates/ltx-model/tests/fixtures/upsample_pipeline_tiny.safetensors`, which
`cargo test -p ltx-model --test parity_upsample_pipeline` matches on the CPU.

Versions behind the committed file (2026-12-04): torch 2.15.0+cpu,
diffusers 0.43.0 (also in the file metadata).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_upsample_pipeline.py
"""
import pathlib
import sys

import torch
from safetensors.torch import save_file

import diffusers
from diffusers.pipelines.ltx2.pipeline_ltx2_latent_upsample import LTX2LatentUpsamplePipeline

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fixtures_upsampler import build  # noqa: E402

root = pathlib.Path(__file__).resolve().parents[2]
out = root / "crates/ltx-model/tests/fixtures/upsample_pipeline_tiny.safetensors"

CASES = {
    "adain": dict(adain_factor=0.7),
    "tone": dict(tone_map_compression_ratio=0.6),
    "both": dict(adain_factor=1.0, tone_map_compression_ratio=1.0),
}


def main():
    m = build()
    from safetensors.torch import load_file
    ref = load_file(root / "crates/ltx-model/tests/fixtures/latent_upsampler_tiny.safetensors")
    for k, v in m.state_dict().items():
        assert torch.equal(v, ref[k]), f"{k} differs from latent_upsampler_tiny.safetensors"
    pipe = LTX2LatentUpsamplePipeline(vae=None, latent_upsampler=m)
    g = torch.Generator().manual_seed(5)
    # Spread wide enough that the tone map's sigmoid matters (|x| around 1).
    x = torch.randn(1, 16, 3, 4, 5, generator=g) * 1.2 + 0.2
    sd = {"input.x": x[0].contiguous()}
    for name, kw in CASES.items():
        with torch.no_grad():
            y = pipe(latents=x.clone(), height=128, width=160, num_frames=17, output_type="latent",
                     return_dict=False, **kw)[0]
        sd[f"expected.{name}"] = y[0].contiguous()
    save_file(sd, out, metadata={"torch": torch.__version__, "diffusers": diffusers.__version__,
                                 "python": sys.version.split()[0]})
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
