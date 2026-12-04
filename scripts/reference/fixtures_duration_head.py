"""Parity fixture for LTX-2.5's duration head (`LTX2DurationHead`, diffusers
0.43.0 `pipelines/ltx2/duration_head.py`) and its `predict_num_frames`.

Builds the head at a tiny config (video 64 / audio 32 wide: the tiny
connectors' outputs; pooler 32 wide with 4 heads and 2 queries, MLP 16) with
seeded random weights, scaled so the predicted log-duration lands in a useful
range, and runs it in f32 on CPU on the tiny connectors fixture's outputs
(`crates/ltx-model/tests/fixtures/text_connectors_tiny.safetensors`
`expected.video` / `expected.audio`, both prompts). Writes the weights plus

  input.video [2, 16, 64], input.audio [2, 16, 32]
  expected.seconds [2]          forward(video, audio) (both streams)
  expected.seconds_video [2]    forward(video only)
  expected.seconds_audio [2]    forward(audio only)
  expected.pooled [2, 64]       the attention pooler's flattened output
  expected.frames [2]           predict_num_frames(prompt i, fps 24, ratio 8,
                                min 1 s, max 20 s)
  rounding.{seconds, fps, min, max, frames} [K]
                                predict_num_frames' clamp / snap / bounds
                                arithmetic on given raw seconds (forward
                                replaced), incl. round-half-to-even ties and
                                windows without a grid point

to `crates/ltx-model/tests/fixtures/duration_head_tiny.safetensors`, which
`cargo test -p ltx-model --test parity_duration_head` matches on the CPU
backend. The tiny config is `DurationHeadConfig::tiny()`; keep both in step.

Versions behind the committed file (2026-12-04): torch 2.15.0+cpu,
diffusers 0.43.0.

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_duration_head.py
"""
import pathlib

import torch
from safetensors.torch import load_file, save_file

import diffusers
from diffusers.pipelines.ltx2.duration_head import LTX2DurationHead

TINY = dict(
    video_cross_attention_dim=64,
    audio_cross_attention_dim=32,
    pooler_hidden_dim=32,
    num_queries=2,
    num_pooler_heads=4,
    mlp_hidden_dim=16,
)

root = pathlib.Path(__file__).resolve().parents[2]
fx = root / "crates/ltx-model/tests/fixtures"
out = fx / "duration_head_tiny.safetensors"


def main():
    torch.manual_seed(0)
    m = LTX2DurationHead(**TINY).float().eval()
    with torch.no_grad():
        # The default 0.02 embeddings / queries barely matter: make them.
        m.video_modality_emb.copy_(0.5 * torch.randn_like(m.video_modality_emb))
        m.audio_modality_emb.copy_(0.5 * torch.randn_like(m.audio_modality_emb))
        m.attention_pooler.query_tokens.copy_(torch.randn_like(m.attention_pooler.query_tokens))
        # A log-duration around log(4 s) with a spread across prompts.
        m.mlp_out.bias.fill_(1.4)
    conn = load_file(str(fx / "text_connectors_tiny.safetensors"))
    video, audio = conn["expected.video"].float(), conn["expected.audio"].float()

    pooled = {}

    def hook(mod, inp, o):
        pooled["x"] = o.flatten(1)

    h = m.attention_pooler.register_forward_hook(hook)
    with torch.no_grad():
        seconds = m(video, audio)
        p = pooled["x"].clone()
        seconds_v = m(video, None)
        seconds_a = m(None, audio)
        frames = [
            m.predict_num_frames(
                video[i : i + 1], audio[i : i + 1], frame_rate=24.0, temporal_compression_ratio=8,
                min_seconds=1.0, max_seconds=20.0,
            )
            for i in range(2)
        ]
    h.remove()
    print("seconds", seconds.tolist(), "video", seconds_v.tolist(), "audio", seconds_a.tolist(), "frames", frames)

    # predict_num_frames' arithmetic on given raw predictions.
    cases = [
        # (seconds, fps, min, max)
        (4.0, 24.0, 1.0, 20.0),
        (5.04, 24.0, 1.0, 20.0),
        (0.2, 24.0, 1.0, 20.0),  # clamped up
        (33.0, 24.0, 1.0, 20.0),  # clamped down
        (18.25, 2.0, 1.0, 40.0),  # 36.5 frames: a tie, rounds to even (36)
        (18.75, 2.0, 1.0, 40.0),  # 37.5 -> 38
        (20.25, 2.0, 1.0, 40.0),  # 40.5 -> 40 (even) -> 33; half-up would give 41
        (20.75, 2.0, 1.0, 40.0),  # 41.5 -> 42 -> 41
        (1.0, 24.0, 1.0, 1.02),  # [24, 24]: no grid point, nearest (25)
        (1.0, 24.0, 1.0, 1.5),  # floor 17 < 24 -> 25
        (2.0, 25.0, 1.9, 2.1),  # [48 (47.5 ties even), 52]: 49
        (3.3, 30.0, 0.01, 3.0),  # min frames floored at 1
        (0.01, 24.0, 0.01, 0.5),  # [1 (0.24 -> 0 -> 1), 12]: 1
        (7.77, 24.0, 7.5, 7.6),  # [180, 182]: none; 177 vs 185 from 182
        (10.0, 60.0, 1.0, 20.0),
        (2.5, 24.0, 2.6, 20.0),
    ]
    frames_r = []
    for s, fps, lo, hi in cases:
        mm = LTX2DurationHead(**TINY)
        mm.forward = lambda v=None, a=None, s=s: torch.tensor([s], dtype=torch.float32)
        frames_r.append(
            mm.predict_num_frames(
                video[:1], None, frame_rate=fps, temporal_compression_ratio=8, min_seconds=lo, max_seconds=hi
            )
        )
    print("rounding", frames_r)

    tensors = {k: v.detach().contiguous() for k, v in m.state_dict().items()}
    tensors.update(
        {
            "input.video": video.contiguous(),
            "input.audio": audio.contiguous(),
            "expected.seconds": seconds.contiguous(),
            "expected.seconds_video": seconds_v.contiguous(),
            "expected.seconds_audio": seconds_a.contiguous(),
            "expected.pooled": p.contiguous(),
            "expected.frames": torch.tensor(frames, dtype=torch.float32),
            "rounding.seconds": torch.tensor([c[0] for c in cases], dtype=torch.float64),
            "rounding.fps": torch.tensor([c[1] for c in cases], dtype=torch.float64),
            "rounding.min": torch.tensor([c[2] for c in cases], dtype=torch.float64),
            "rounding.max": torch.tensor([c[3] for c in cases], dtype=torch.float64),
            "rounding.frames": torch.tensor(frames_r, dtype=torch.float64),
        }
    )
    save_file(
        tensors,
        str(out),
        metadata={"torch": torch.__version__, "diffusers": diffusers.__version__},
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
