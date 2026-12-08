// mt_attn_wide: attention for head dims 128 < d ≤ 512 (Gemma 4's 256 / 512),
// d a multiple of 4. One 128-thread workgroup per (query row, head): the
// query row sits in shared memory, each thread scores one key of a 128-key
// chunk, the chunk's max and sum are reduced in shared memory (so m and l are
// uniform), and thread t accumulates output channels 4t..4t+3 as a named
// float4. Online softmax across chunks. GQA and the causal mask
// (j > i + sk − sq) as `attention`; output `[sq, heads·d]`.
struct P { uint heads; uint group; uint sq; uint sk; uint d; float scale; uint causal; uint _c; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* q [[buffer(1)]],
                  device const float* k [[buffer(2)]],
                  device const float* v [[buffer(3)]],
                  device float* out [[buffer(4)]],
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
    uint qb = (h * p.sq + i) * p.d;
    if (t < d4) {
        qs[t] = float4(q[qb + 4u * t], q[qb + 4u * t + 1u], q[qb + 4u * t + 2u], q[qb + 4u * t + 3u]) * p.scale;
    } else {
        qs[t] = float4(0.0f);
    }
    uint limit = p.sk;
    if (p.causal != 0u) { limit = min(p.sk, i + 1u + p.sk - p.sq); }
    float m = -3.0e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j0 = 0u; j0 < limit; j0 += 128u) {
        uint j = j0 + t;
        float s = -3.0e38f;
        if (j < limit) {
            uint kb = (kh * p.sk + j) * p.d;
            float sc = 0.0f;
            for (uint c = 0u; c < d4; c++) {
                float4 kv = float4(k[kb + 4u * c], k[kb + 4u * c + 1u], k[kb + 4u * c + 2u], k[kb + 4u * c + 3u]);
                sc = sc + dot(qs[c], kv);
            }
            s = sc;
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
        if (j < limit) { pj = exp(s - mt); }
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
        uint nk = min(128u, limit - j0);
        if (t < d4) {
            for (uint jj = 0u; jj < nk; jj++) {
                uint vb = (kh * p.sk + j0 + jj) * p.d + 4u * t;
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
