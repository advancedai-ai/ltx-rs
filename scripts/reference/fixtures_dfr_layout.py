"""Reference numbers for `ltx_core::dfr` (diffusers 0.43.0
`pipelines/ltx2/dfr_layout.py` and the DFR temporal pipeline's
`_audio_window_for_tile`), written to
`crates/ltx-core/tests/fixtures/dfr_layout.json` and checked by
`cargo test -p ltx-core --test dfr_layout`.

Every function is run on many inputs (errors are recorded as the string
"error"): `choose_segment_length` / `resolve_canvas` over every valid frame
count up to 1001 (ratios 8 and 4), `split_canvas_at_seams` on random seam
sets, `temporal_tile_plan` on the seam grids of the first three refine
rounds of many canvases, `split_by_count` over a grid of sizes / counts /
overlaps, the two masks, `epilogue_tiles` on shapes that exercise the seam
cut, the blend fallback and the clamps, `video_tile_plan` on real
`prepare_video_coords` + `_prepare_keyframe_coords` positions (base grid,
appended keyframes and slots, and a scaled IC-LoRA reference), and the audio
window on random packed audio.

Versions behind the committed file: torch 2.15.0+cpu, diffusers 0.43.0, Pillow (for
the LANCZOS stretch of `rebuild_epilogue_keyframes`) 13.0.0
(also in the file).

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_dfr_layout.py
"""

import json
import os
import random
import types

import torch

import diffusers
from diffusers.models.transformers.transformer_ltx2 import LTX2AudioVideoRotaryPosEmbed
from diffusers.pipelines.ltx2 import dfr_layout as L
from diffusers.pipelines.ltx2.pipeline_ltx2_dfr import LTX2DFRPipeline
from diffusers.pipelines.ltx2.pipeline_ltx2_dfr_temporal_refine import _audio_window_for_tile

OUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "crates", "ltx-core", "tests", "fixtures", "dfr_layout.json"
)
L.logger.setLevel("ERROR")


def iv(i):
    return [i.start, i.end, i.left_ramp, i.right_ramp]


def attempt(f):
    try:
        return f()
    except ValueError:
        return "error"


def floats(t):
    # 9 significant digits round-trip any f32 exactly.
    return [float(f"{v:.9g}") for v in t.reshape(-1).tolist()]


def main():
    rng = random.Random(0)
    out = {"diffusers": diffusers.__version__, "torch": torch.__version__}

    out["canvas"] = []
    for tcr in (8, 4):
        for n in range(1, 1002):
            r = attempt(lambda: L.resolve_canvas(n, tcr))
            seg = L.choose_segment_length(n - 1, tcr) if n > 1 else None
            out["canvas"].append(
                {"num_frames": n, "tcr": tcr, "segment_choice": seg, "result": r if r == "error" else [r[0], r[1], r[2]]}
            )

    out["seams"] = []
    for _ in range(300):
        k = rng.randint(1, 9)
        cells = sorted(rng.sample(range(1, 60), k))
        seams = [0, *cells]
        dim = seams[-1] + 1
        if rng.random() < 0.1:
            dim += 1  # invalid: the last seam is not the last cell
        nt = rng.randint(0, 10)
        ov = rng.randint(0, 8)
        r = attempt(lambda: [iv(i) for i in L.split_canvas_at_seams(seams, nt, ov, dim)])
        out["seams"].append({"seams": seams, "num_tiles": nt, "overlap": ov, "dim": dim, "result": r})

    out["temporal"] = []
    for n in range(9, 400, 8):
        canvas, _, positions = L.resolve_canvas(n)
        for rnd in (1, 2, 3):
            seams = [2 * p for p in positions]
            frames = 2 * (canvas - 1) + 1
            for nt in (1, 2, 4, 8):
                tiles = attempt(lambda: L.temporal_tile_plan(seams, frames, nt, 8))
                res = tiles if tiles == "error" else [
                    {
                        "interval": iv(t.interval),
                        "pixel_start": t.pixel_start,
                        "pixel_end": t.pixel_end,
                        "anchors": list(t.anchors),
                        "slots": list(t.slots),
                    }
                    for t in tiles
                ]
                out["temporal"].append({"seams": seams, "num_frames": frames, "num_tiles": nt, "result": res})
            # Next round: the seams plus the invented mid-segment slots.
            if tiles != "error":
                positions = sorted({*seams, *(s for t in tiles for s in t.slots)})
            canvas = frames

    out["count"] = []
    for dim in range(1, 41):
        for nt in (1, 2, 3, 4):
            for ov in range(0, 14, 3):
                r = attempt(lambda: [iv(i) for i in L.split_by_count(dim, nt, ov)])
                out["count"].append({"dim": dim, "num_tiles": nt, "overlap": ov, "result": r})

    out["trapezoid"] = []
    for length in range(1, 30):
        for left in range(0, min(length, 13) + 1, 2):
            for right in range(0, min(length, 13) + 1, 3):
                m = L.trapezoidal_mask_1d(length, left, right)
                out["trapezoid"].append({"length": length, "left": left, "right": right, "mask": floats(m)})
    out["rectangle"] = [
        {"length": n, "left": l, "mask": floats(L.rectangular_mask_1d(n, l))} for n in range(1, 20) for l in range(0, n + 1)
    ]

    out["epilogue"] = []
    shapes = [
        ((31, 14, 15), 2, [3, 6, 9, 12, 15, 18, 21, 24, 27, 30]),
        ((31, 14, 15), 2, [6, 12, 18, 24, 30]),
        ((31, 14, 15), 4, [6, 12, 18, 24, 30]),
        ((16, 14, 14), 2, [4, 8, 12, 15]),
        ((16, 14, 14), 1, [4, 8, 12, 15]),
        ((16, 14, 14), 2, []),
        ((7, 3, 30), 2, [0, 6]),
        ((7, 1, 30), 3, [2, 4]),
        ((9, 13, 2), 2, [3, 6, 8]),
        ((5, 25, 26), 2, [2, 4]),
        ((3, 4, 5), 2, [1, 2]),
    ]
    for shape, ft, seams in shapes:
        tiles = attempt(lambda: L.epilogue_tiles(shape, ft, seams))
        res = tiles if tiles == "error" else [
            {
                "frames": [t.frames.start, t.frames.stop],
                "heights": [t.heights.start, t.heights.stop],
                "widths": [t.widths.start, t.widths.stop],
                "blend_weight": floats(t.blend_weight),
            }
            for t in tiles
        ]
        out["epilogue"].append({"shape": list(shape), "frame_tiles": ft, "seams": seams, "result": res})

    # Token plans on real positions: a tiny rope (patch 1, LTX-2.5 scale
    # factors) and the DFR pipeline's keyframe coords.
    rope = LTX2AudioVideoRotaryPosEmbed(
        dim=64, patch_size=1, patch_size_t=1, base_num_frames=20, base_height=2048, base_width=2048,
        scale_factors=(8, 32, 32), theta=10000.0, causal_offset=1, modality="video", rope_type="split",
        num_attention_heads=2,
    )
    stub = types.SimpleNamespace(
        transformer_spatial_patch_size=1, transformer_temporal_patch_size=1,
        vae_temporal_compression_ratio=8, vae_spatial_compression_ratio=32,
    )
    kf = lambda *a: LTX2DFRPipeline._prepare_keyframe_coords(stub, *a, device="cpu")  # noqa: E731
    out["token_plan"] = []
    plans = [
        # (lf, lh, lw, fps, appended [(lf, lh, lw, pixel, npix)], reference (f, h, w, factor), tiling)
        (13, 14, 5, 60.0, [(1, 14, 5, p, 1) for p in (24, 48, 72, 96)], None, ((13, 14, 5), 2, [3, 6, 9])),
        (13, 4, 14, 60.0, [(1, 4, 14, p, 1) for p in (12, 24, 36, 48, 60, 72, 84, 96)], (7, 2, 7, 2),
         ((13, 4, 14), 2, [6, 12])),
        (7, 14, 4, 24.0, [(2, 14, 4, 9, 9), (1, 14, 4, 48, 1)], None, ((7, 14, 4), 1, [])),
        (9, 4, 6, 30.0, [(1, 4, 6, p, 1) for p in (32, 64)], (5, 2, 3, 2), ((9, 4, 6), 2, [4, 8])),
    ]
    for lf, lh, lw, fps, appended, ref, (shape, ft, seams) in plans:
        coords = rope.prepare_video_coords(1, lf, lh, lw, "cpu", fps=fps)
        extra = [kf(f, h, w, p, n, fps) for f, h, w, p, n in appended]
        if ref is not None:
            rf, rh, rw, factor = ref
            rc = rope.prepare_video_coords(1, rf, rh, rw, "cpu", fps=fps)
            rc[:, 1:] = rc[:, 1:] * factor
            extra.append(rc)
        if extra:
            coords = torch.cat([coords, torch.cat(extra, dim=2)], dim=2)
        tiles = L.epilogue_tiles(shape, ft, seams)
        plan = attempt(lambda: L.video_tile_plan(tiles, coords, lf, lh, lw))
        res = plan if plan == "error" else [
            {"keep": p.keep.tolist(), "weights": floats(p.weights), "coords": floats(p.coords[0])} for p in plan
        ]
        out["token_plan"].append(
            {"latent": [lf, lh, lw], "coords": floats(coords[0]), "tiles": [shape, ft, seams], "result": res}
        )

    out["audio_window"] = []
    g = torch.Generator().manual_seed(3)
    for src, d, pstart, tframes, pfps, secs, cfps in [
        (126, 8, 0, 97, 48.0, 5.0416667, 60.0),
        (126, 8, 192, 105, 48.0, 5.0416667, 60.0),
        (126, 8, 0, 49, 48.0, 5.0, 60.0),
        (31, 4, 64, 33, 48.0, 1.2, 60.0),
        (63, 16, 40, 81, 96.0, 2.5, 60.0),
        (18, 16, 8, 17, 24.0, 17 / 24.0, 24.0),
    ]:
        audio = torch.randn(1, src, d, generator=g)
        w = _audio_window_for_tile(audio, pstart, tframes, pfps, secs, cfps, 25.0)
        out["audio_window"].append(
            {
                "audio": floats(audio[0]), "d": d, "pixel_start": pstart, "tile_frames": tframes,
                "playback_fps": pfps, "source_seconds": secs, "conditioning_fps": cfps,
                "window": floats(w[0]), "frames": w.shape[1],
            }
        )

    # Pillow's LANCZOS ×2 (and a few other sizes) of random 8-bit RGB images.
    import numpy as np
    import PIL
    from PIL import Image

    out["pillow"] = PIL.__version__
    out["lanczos"] = []
    nrng = np.random.default_rng(5)
    for w, h, ow, oh in [(13, 9, 26, 18), (4, 4, 8, 8), (1, 3, 2, 6), (17, 11, 34, 22), (16, 10, 9, 20), (7, 7, 7, 14)]:
        img = nrng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        img[0, :, 0] = 255  # saturated rows exercise the clip
        img[-1, :, 1] = 0
        r = np.asarray(Image.fromarray(img, mode="RGB").resize((ow, oh), resample=Image.Resampling.LANCZOS))
        out["lanczos"].append({"w": w, "h": h, "ow": ow, "oh": oh, "src": img.reshape(-1).tolist(), "out": r.reshape(-1).tolist()})

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes)")


if __name__ == "__main__":
    main()
