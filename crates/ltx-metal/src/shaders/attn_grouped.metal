// mt_attn_grouped: self-attention under the IC-LoRA reference mask
// (ltx_core::ic): attn_wide.metal's structure (one 128-thread workgroup per
// (query row, head), one key per thread per 128-key chunk, shared-memory
// max / sum, thread t owning output channels 4t..4t+3) with the bias
// (1 − m)·−10000 of each pair's (group, weight) added to the scaled score.
// d a multiple of 4, at most 512; sq = sk = n; output `[n, heads·d]`.
struct P { uint heads; uint group; uint n; uint d; float scale; uint _a; uint _b; uint _c; };

inline float mask_value(uint gi, float wi, uint gj, float wj) {
    if (gi == gj || (gi < 2u && gj < 2u)) { return 1.0f; }
    if (gi == 0u && gj >= 2u) { return wj; }
    if (gi >= 2u && gj == 0u) { return wi; }
    return 0.0f;
}

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* q [[buffer(1)]],
                  device const float* k [[buffer(2)]],
                  device const float* v [[buffer(3)]],
                  device const uint* grp [[buffer(4)]],
                  device const float* wt [[buffer(5)]],
                  device float* out [[buffer(6)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]]) {
    threadgroup float4 qs[128];
    threadgroup float ps[128];
    threadgroup float red[128];
    uint i = wid.x;
    uint h = wid.y;
    uint kh = h / p.group;
    uint t = lid.x;
    uint d4 = p.d / 4u;
    uint qb = (h * p.n + i) * p.d;
    if (t < d4) {
        qs[t] = float4(q[qb + 4u * t], q[qb + 4u * t + 1u], q[qb + 4u * t + 2u], q[qb + 4u * t + 3u]) * p.scale;
    } else {
        qs[t] = float4(0.0f);
    }
    uint gi = grp[i];
    float wi = wt[i];
    float m = -3.0e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j0 = 0u; j0 < p.n; j0 += 128u) {
        uint j = j0 + t;
        float s = -3.0e38f;
        if (j < p.n) {
            uint kb = (kh * p.n + j) * p.d;
            float sc = 0.0f;
            for (uint c = 0u; c < d4; c++) {
                float4 kv = float4(k[kb + 4u * c], k[kb + 4u * c + 1u], k[kb + 4u * c + 2u], k[kb + 4u * c + 3u]);
                sc = sc + dot(qs[c], kv);
            }
            s = sc + (1.0f - mask_value(gi, wi, grp[j], wt[j])) * -10000.0f;
        }
        red[t] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint w = 64u; w > 0u; w /= 2u) {
            if (t < w) { red[t] = max(red[t], red[t + w]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mt = max(m, red[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float pj = 0.0f;
        if (j < p.n) { pj = exp(s - mt); }
        ps[t] = pj;
        red[t] = pj;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint w = 64u; w > 0u; w /= 2u) {
            if (t < w) { red[t] = red[t] + red[t + w]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float corr = exp(m - mt);
        l = l * corr + red[0];
        m = mt;
        acc = acc * corr;
        uint nk = min(128u, p.n - j0);
        if (t < d4) {
            for (uint jj = 0u; jj < nk; jj++) {
                uint vb = (kh * p.n + j0 + jj) * p.d + 4u * t;
                acc = acc + ps[jj] * float4(v[vb], v[vb + 1u], v[vb + 2u], v[vb + 3u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t < d4) {
        float inv = 0.0f;
        if (l > 0.0f) { inv = 1.0f / l; }
        uint ob = (i * p.heads + h) * p.d + 4u * t;
        out[ob] = acc.x * inv;
        out[ob + 1u] = acc.y * inv;
        out[ob + 2u] = acc.z * inv;
        out[ob + 3u] = acc.w * inv;
    }
}
