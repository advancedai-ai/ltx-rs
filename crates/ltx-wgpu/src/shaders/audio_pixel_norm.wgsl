// fw_pixel_norm (ltx audio): RMS norm across the channels of [c, inner], one
// thread per position i: out[ci, i] = act(x[ci, i] / sqrt(mean_c x² + eps)).
struct P { c: u32, inner: u32, act: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.inner) { return; }
    var sq = 0.0;
    for (var ci = 0u; ci < p.c; ci = ci + 1u) {
        let v = x[ci * p.inner + i];
        sq = fma(v, v, sq);
    }
    let rms = sqrt(sq / f32(p.c) + p.eps);
    for (var ci = 0u; ci < p.c; ci = ci + 1u) {
        out[ci * p.inner + i] = act(x[ci * p.inner + i] / rms, p.act);
    }
}
