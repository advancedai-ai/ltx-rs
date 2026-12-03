"""Reference sigma ladders of the full (SFT / dev) LTX-2.5 transformer,
`transformer_full/`, from diffusers' own FlowMatchEulerDiscreteScheduler.

The model card's recipe for the full DiT re-enables the shifting that the
released (distilled) `scheduler/` config turns off:

    FlowMatchEulerDiscreteScheduler.from_config(
        pipe.scheduler.config, use_dynamic_shifting=True, shift_terminal=0.1)

and `LTX2ConditionPipeline.__call__` then passes `sigmas = np.linspace(1.0,
1 / n, n)` with `mu = calculate_shift(latents.shape[1], 1024, 4096, 0.95,
2.05)` (the packed video tokens, appended keyframe tokens included). This
prints `scheduler.sigmas` (terminal 0 included) as f32 bit patterns for a
few (steps, tokens) pairs; `crates/ltx-core/src/schedule.rs`'s test
`full_schedule_matches_diffusers` holds `Schedule::full` to them bit for
bit. Paste the output there when a reference library changes.

Versions (2026-12-03): torch 2.15.0+cpu, numpy 2.5.5, diffusers 0.43.0.

    /tmp/claude-0/venv/bin/python scripts/reference/fixtures_schedule.py
"""

import json
import struct

import numpy as np

from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.ltx2.pipeline_ltx2_condition import calculate_shift

CFG = "/tmp/claude-0/ref/cfg/scheduler_scheduler_config.json"

# (steps, video tokens): the tiny pipeline fixture (3 steps, 12 tokens), the
# shift's two ends, the recipe's 832×480×121 (16·15·26) and the model card's
# 960×544×121 (16·17·30), beyond max_image_seq_len, and short ladders.
CASES = [(3, 12), (30, 1024), (30, 4096), (30, 6240), (30, 8160), (40, 20000), (8, 6240), (2, 500)]


def main():
    base = FlowMatchEulerDiscreteScheduler.from_config(FlowMatchEulerDiscreteScheduler.load_config(CFG))
    sched = FlowMatchEulerDiscreteScheduler.from_config(base.config, use_dynamic_shifting=True, shift_terminal=0.1)
    c = sched.config
    out = []
    for n, tokens in CASES:
        sigmas = np.linspace(1.0, 1 / n, n)
        mu = calculate_shift(tokens, c.base_image_seq_len, c.max_image_seq_len, c.base_shift, c.max_shift)
        sched.set_timesteps(n, sigmas=sigmas, mu=mu)
        bits = [struct.unpack("<I", struct.pack("<f", float(s)))[0] for s in sched.sigmas.tolist()]
        ts = [struct.unpack("<I", struct.pack("<f", float(t)))[0] for t in sched.timesteps.tolist()]
        out.append((n, tokens, bits, ts))
        print(f"// n={n} tokens={tokens} mu={mu}: {[round(s, 6) for s in sched.sigmas.tolist()]}")
    print("const REF: &[(usize, usize, &[u32], &[u32])] = &[")
    for n, tokens, bits, ts in out:
        print(f"    ({n}, {tokens}, &{json.dumps(['0x%08x' % b for b in bits]).replace(chr(34), '')}, "
              f"&{json.dumps(['0x%08x' % b for b in ts]).replace(chr(34), '')}),")
    print("];")


if __name__ == "__main__":
    main()
