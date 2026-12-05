// fw_neighborhood_attention: 3-D neighborhood attention (NATTEN na3d, the
// LTX-2.5 diffusion decoder). q / k / v are [heads, rows, d] over a
// (gt, gh, gw) grid of rows; out is [rows, heads·d]. One 64-thread workgroup
// per (head, query) (workgroup index h·rows + i over a folded grid): the
// query goes to shared memory, then the window's keys in chunks of 64 (one
// key per thread: its score and its row), a shared max / sum per chunk and an
// online-softmax update of the output channels (thread c owns channels c and
// c + 64 as two named accumulators; d ≤ 128). The window per axis starts at
// clamp(i − k/2, 0, n − k) with k already clamped to n on the host.
struct P {
    rows: u32, heads: u32, d: u32, gt: u32,
    gh: u32, gw: u32, kt: u32, kh: u32,
    kw: u32, scale: u32, _a: u32, _b: u32,
}
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

var<workgroup> qs: array<f32, 128>;
var<workgroup> pr: array<f32, 64>;
var<workgroup> red: array<f32, 64>;
var<workgroup> krow: array<u32, 64>;

fn na_start(i: u32, n: u32, kk: u32) -> u32 {
    let s = i32(i) - i32(kk / 2u);
    return u32(clamp(s, 0, i32(n - kk)));
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let wg = wg_index(wid, nwg);
    if (wg >= p.rows * p.heads) { return; }
    let tid = lid.x;
    let i = wg % p.rows;
    let h = wg / p.rows;
    let hw = p.gh * p.gw;
    let t0 = na_start(i / hw, p.gt, p.kt);
    let y0 = na_start((i / p.gw) % p.gh, p.gh, p.kh);
    let x0 = na_start(i % p.gw, p.gw, p.kw);
    let nk = p.kt * p.kh * p.kw;
    let hb = h * p.rows;
    let qb = (hb + i) * p.d;
    for (var c = tid; c < p.d; c = c + 64u) {
        qs[c] = q[qb + c];
    }
    workgroupBarrier();
    let scale = bitcast<f32>(p.scale);
    var m = -3.0e38;
    var l = 0.0;
    var acc0 = 0.0;
    var acc1 = 0.0;
    for (var base = 0u; base < nk; base = base + 64u) {
        let j = base + tid;
        var s = -3.0e38;
        if (j < nk) {
            let jx = j % p.kw;
            let jy = (j / p.kw) % p.kh;
            let jt = j / (p.kw * p.kh);
            let row = ((t0 + jt) * p.gh + y0 + jy) * p.gw + x0 + jx;
            krow[tid] = row;
            let kb = (hb + row) * p.d;
            var dot = 0.0;
            for (var c = 0u; c < p.d; c = c + 1u) {
                dot = dot + qs[c] * k[kb + c];
            }
            s = dot * scale;
        }
        red[tid] = s;
        workgroupBarrier();
        for (var off = 32u; off > 0u; off = off >> 1u) {
            if (tid < off) {
                red[tid] = max(red[tid], red[tid + off]);
            }
            workgroupBarrier();
        }
        let mn = max(m, red[0]);
        workgroupBarrier();
        var e = 0.0;
        if (j < nk) {
            e = exp(s - mn);
        }
        pr[tid] = e;
        red[tid] = e;
        workgroupBarrier();
        for (var off = 32u; off > 0u; off = off >> 1u) {
            if (tid < off) {
                red[tid] = red[tid] + red[tid + off];
            }
            workgroupBarrier();
        }
        let corr = exp(m - mn);
        l = l * corr + red[0];
        var a0 = acc0 * corr;
        var a1 = acc1 * corr;
        let cnt = min(64u, nk - base);
        for (var jj = 0u; jj < cnt; jj = jj + 1u) {
            let vb = (hb + krow[jj]) * p.d;
            let pj = pr[jj];
            if (tid < p.d) {
                a0 = a0 + pj * v[vb + tid];
            }
            if (tid + 64u < p.d) {
                a1 = a1 + pj * v[vb + tid + 64u];
            }
        }
        acc0 = a0;
        acc1 = a1;
        m = mn;
        workgroupBarrier();
    }
    let ob = (i * p.heads + h) * p.d;
    if (tid < p.d) {
        out[ob + tid] = acc0 / l;
    }
    if (tid + 64u < p.d) {
        out[ob + tid + 64u] = acc1 / l;
    }
}
