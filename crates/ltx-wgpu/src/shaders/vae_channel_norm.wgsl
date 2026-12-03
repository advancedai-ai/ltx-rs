// fw_channel_norm (ltx vae): per location of [c, t, hw], RMS (center 0) or
// LayerNorm (center 1) over the c channels, then · w[c] + b[c] (has_w / has_b),
// then act; written to [c, front + t + back, hw] with the edge frames
// replicated. One thread per input location.
struct P { c: u32, t: u32, hw: u32, center: u32, has_w: u32, has_b: u32, act: u32, front: u32,
           back: u32, eps: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let l = wg_index(wid, nwg) * 256u + lid.x;
    let n = p.t * p.hw;
    if (l >= n) { return; }
    var s = 0.0;
    var q = 0.0;
    for (var ci = 0u; ci < p.c; ci = ci + 1u) {
        let v = x[ci * n + l];
        s = s + v;
        q = q + v * v;
    }
    let fc = f32(p.c);
    var mean = 0.0;
    var inv = 0.0;
    if (p.center != 0u) {
        mean = s / fc;
        inv = inverseSqrt(max(q / fc - mean * mean, 0.0) + p.eps);
    } else {
        inv = inverseSqrt(q / fc + p.eps);
    }
    let ti = l / p.hw;
    let j = l % p.hw;
    let tp = p.front + p.t + p.back;
    // Output frames that read input frame ti.
    var o0 = ti + p.front;
    var o1 = ti + p.front;
    if (ti == 0u) { o0 = 0u; }
    if (ti == p.t - 1u) { o1 = tp - 1u; }
    for (var ci = 0u; ci < p.c; ci = ci + 1u) {
        var wc = 1.0;
        var bc = 0.0;
        if (p.has_w != 0u) { wc = w[ci]; }
        if (p.has_b != 0u) { bc = b[ci]; }
        let y = act((x[ci * n + l] - mean) * inv * wc + bc, p.act);
        for (var o = o0; o <= o1; o = o + 1u) {
            out[(ci * tp + o) * p.hw + j] = y;
        }
    }
}
