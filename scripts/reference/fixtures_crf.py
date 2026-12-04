"""Fixture for the CRF re-compression of single-image conditions
(`apply_image_conditioning_crf`, diffusers 0.43.0 `pipelines/ltx2/utils.py`,
PyAV + libx264), which `crates/ltx-cli/src/cond.rs` reproduces with the
`ffmpeg` binary.

Input: a 131×97 crop (odd sizes, so the even crop runs) at (200, 500) of
`docs/runs/2026-12-03-runpod-pro6000-first-real/06-i2v.jpg`. Writes
`crates/ltx-cli/tests/fixtures/crf_tiny.safetensors`: `input` uint8 [97,
131, 3], `crf18` / `crf33` uint8 [96, 130, 3].

Versions (2026-12-04): diffusers 0.43.0, PyAV 19.0.2 (FFmpeg 8 libraries,
libswscale 10, x264 core 165), numpy, Pillow; a 4-core machine (PyAV's x264
runs slice threads, one slice per core, so the bytes follow the core count).
The Rust side, with Ubuntu's ffmpeg 6.1.1 (x264 core 164 r3108) on the same
machine, is byte-identical.

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_crf.py
"""

import os
import sys

import av
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

import diffusers
from diffusers.pipelines.ltx2.utils import apply_image_conditioning_crf

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
SRC = os.path.join(ROOT, "docs", "runs", "2026-12-03-runpod-pro6000-first-real", "06-i2v.jpg")
OUT = os.path.join(ROOT, "crates", "ltx-cli", "tests", "fixtures", "crf_tiny.safetensors")


def main():
    img = np.ascontiguousarray(np.array(Image.open(SRC).convert("RGB"))[200:297, 500:631])
    tensors = {"input": torch.from_numpy(img.copy())}
    for crf in (18, 33):
        tensors[f"crf{crf}"] = torch.from_numpy(apply_image_conditioning_crf(img, crf).copy())
    save_file(tensors, OUT, metadata={"diffusers": diffusers.__version__, "av": av.__version__,
                                      "cpus": str(os.cpu_count()), "python": sys.version.split()[0]})
    print({k: tuple(v.shape) for k, v in tensors.items()}, f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    main()
