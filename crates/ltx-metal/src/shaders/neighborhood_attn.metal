// mt_neighborhood_attn: 3-D neighborhood attention (NATTEN na3d, the
// LTX-2.5 diffusion decoder). q / k / v are [heads, rows, d] over a
// (gt, gh, gw) grid of rows; out is [rows, heads·d]. One 64-thread workgroup
// per (head, query) (workgroup index h·rows + i over a folded grid): the
// query goes to shared memory, then the window's keys in chunks of 64 (one
// key per thread: its score and its row), a shared max / sum per chunk and an
// online-softmax update of the output channels (thread c owns channels c and
// c + 64 as two named accumulators; d ≤ 128). The window per axis starts at
// clamp(i − k/2, 0, n − k) with k already clamped to n on the host.
struct P { uint rows; uint heads; uint d; uint gt;
           uint gh; uint gw; uint kt; uint kh;
           uint kw; uint scale; uint _a; uint _b; };

inline uint na_start(uint i, uint n, uint kk) {
    int s = int(i) - int(kk / 2u);
    return uint(clamp(s, 0, int(n - kk)));
}

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* q [[buffer(1)]],
                  device const float* k [[buffer(2)]],
                  device const float* v [[buffer(3)]],
                  device float* out [[buffer(4)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    threadgroup float qs[128];
    threadgroup float pr[64];
    threadgroup float red[64];
    threadgroup uint krow[64];
    uint wg = wg_index(wid, nwg);
    if (wg >= p.rows * p.heads) { return; }
    uint tid = lid.x;
    uint i = wg % p.rows;
    uint h = wg / p.rows;
    uint hw = p.gh * p.gw;
    uint t0 = na_start(i / hw, p.gt, p.kt);
    uint y0 = na_start((i / p.gw) % p.gh, p.gh, p.kh);
    uint x0 = na_start(i % p.gw, p.gw, p.kw);
    uint nk = p.kt * p.kh * p.kw;
    uint hb = h * p.rows;
    uint qb = (hb + i) * p.d;
    for (uint c = tid; c < p.d; c += 64u) {
        qs[c] = q[qb + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = as_type<float>(p.scale);
    float m = -3.0e38f;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint base = 0u; base < nk; base += 64u) {
        uint j = base + tid;
        float s = -3.0e38f;
        if (j < nk) {
            uint jx = j % p.kw;
            uint jy = (j / p.kw) % p.kh;
            uint jt = j / (p.kw * p.kh);
            uint row = ((t0 + jt) * p.gh + y0 + jy) * p.gw + x0 + jx;
            krow[tid] = row;
            uint kb = (hb + row) * p.d;
            float dot = 0.0f;
            for (uint c = 0u; c < p.d; c++) {
                dot = dot + qs[c] * k[kb + c];
            }
            s = dot * scale;
        }
        red[tid] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 32u; off > 0u; off >>= 1u) {
            if (tid < off) { red[tid] = max(red[tid], red[tid + off]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mn = max(m, red[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float e = 0.0f;
        if (j < nk) { e = exp(s - mn); }
        pr[tid] = e;
        red[tid] = e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 32u; off > 0u; off >>= 1u) {
            if (tid < off) { red[tid] = red[tid] + red[tid + off]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float corr = exp(m - mn);
        l = l * corr + red[0];
        float a0 = acc0 * corr;
        float a1 = acc1 * corr;
        uint cnt = min(64u, nk - base);
        for (uint jj = 0u; jj < cnt; jj++) {
            uint vb = (hb + krow[jj]) * p.d;
            float pj = pr[jj];
            if (tid < p.d) { a0 = a0 + pj * v[vb + tid]; }
            if (tid + 64u < p.d) { a1 = a1 + pj * v[vb + tid + 64u]; }
        }
        acc0 = a0;
        acc1 = a1;
        m = mn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint ob = (i * p.heads + h) * p.d;
    if (tid < p.d) { out[ob + tid] = acc0 / l; }
    if (tid + 64u < p.d) { out[ob + tid + 64u] = acc1 / l; }
}
