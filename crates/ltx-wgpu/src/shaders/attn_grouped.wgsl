// fw_attn_grouped: self-attention under the IC-LoRA reference mask
// (ltx_core::ic): attn_wide.wgsl's structure (one 128-thread workgroup per
// (query row, head), one key per thread per 128-key chunk, shared-memory
// max / sum, thread t owning output channels 4t..4t+3) with the bias
// (1 − m)·−10000 of each pair's (group, weight) added to the scaled score.
// d a multiple of 4, at most 512; sq = sk = n; output `[n, heads·d]`.
struct P { heads: u32, group: u32, n: u32, d: u32, scale: f32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> grp: array<u32>;
@group(0) @binding(5) var<storage, read> wt: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

var<workgroup> qs: array<vec4<f32>, 128>;
var<workgroup> ps: array<f32, 128>;
var<workgroup> red: array<f32, 128>;

fn mask_value(gi: u32, wi: f32, gj: u32, wj: f32) -> f32 {
    if (gi == gj || (gi < 2u && gj < 2u)) { return 1.0; }
    if (gi == 0u && gj >= 2u) { return wj; }
    if (gi >= 2u && gj == 0u) { return wi; }
    return 0.0;
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let i = wid.x;
    let h = wid.y;
    let kh = h / p.group;
    let t = lid.x;
    let d4 = p.d / 4u;
    let qb = (h * p.n + i) * p.d;
    if (t < d4) {
        qs[t] = vec4<f32>(q[qb + 4u * t], q[qb + 4u * t + 1u], q[qb + 4u * t + 2u], q[qb + 4u * t + 3u]) * p.scale;
    } else {
        qs[t] = vec4<f32>(0.0);
    }
    let gi = grp[i];
    let wi = wt[i];
    var m = -3.0e38;
    var l = 0.0;
    var acc = vec4<f32>(0.0);
    workgroupBarrier();
    for (var j0 = 0u; j0 < p.n; j0 = j0 + 128u) {
        let j = j0 + t;
        var s = -3.0e38;
        if (j < p.n) {
            let kb = (kh * p.n + j) * p.d;
            var sc = 0.0;
            for (var c = 0u; c < d4; c = c + 1u) {
                let kv = vec4<f32>(k[kb + 4u * c], k[kb + 4u * c + 1u], k[kb + 4u * c + 2u], k[kb + 4u * c + 3u]);
                sc = sc + dot(qs[c], kv);
            }
            s = sc + (1.0 - mask_value(gi, wi, grp[j], wt[j])) * -10000.0;
        }
        red[t] = s;
        workgroupBarrier();
        for (var w = 64u; w > 0u; w = w / 2u) {
            if (t < w) { red[t] = max(red[t], red[t + w]); }
            workgroupBarrier();
        }
        let mt = max(m, red[0]);
        workgroupBarrier();
        var pj = 0.0;
        if (j < p.n) { pj = exp(s - mt); }
        ps[t] = pj;
        red[t] = pj;
        workgroupBarrier();
        for (var w = 64u; w > 0u; w = w / 2u) {
            if (t < w) { red[t] = red[t] + red[t + w]; }
            workgroupBarrier();
        }
        let corr = exp(m - mt);
        l = l * corr + red[0];
        m = mt;
        acc = acc * corr;
        let nk = min(128u, p.n - j0);
        if (t < d4) {
            for (var jj = 0u; jj < nk; jj = jj + 1u) {
                let vb = (kh * p.n + j0 + jj) * p.d + 4u * t;
                acc = acc + ps[jj] * vec4<f32>(v[vb], v[vb + 1u], v[vb + 2u], v[vb + 3u]);
            }
        }
        workgroupBarrier();
    }
    if (t < d4) {
        var inv = 0.0;
        if (l > 0.0) { inv = 1.0 / l; }
        let ob = (i * p.heads + h) * p.d + 4u * t;
        out[ob] = acc.x * inv;
        out[ob + 1u] = acc.y * inv;
        out[ob + 2u] = acc.z * inv;
        out[ob + 3u] = acc.w * inv;
    }
}
