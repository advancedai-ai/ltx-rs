// fw_head_gate: in place on x [rows, heads·hd]: x[r, h·hd + c] *=
// 2·sigmoid(logits[r·heads + h]) (LTX's per-head attention gate). One thread
// per element over a (x, y) grid of 256-thread workgroups; `x` and `lg` may be
// bound as row sub-ranges starting `xo` / `lo` elements into the binding.
struct P { n: u32, hd: u32, xo: u32, lo: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> lg: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    let gate = 2.0 / (1.0 + exp(-lg[p.lo + i / p.hd]));
    x[p.xo + i] = x[p.xo + i] * gate;
}
