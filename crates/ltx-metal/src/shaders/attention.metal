// mt_attention (fallback for head dims that are not multiples of 16): one
// workgroup = 64 query rows of one head, one thread per row; K/V stream
// through shared memory BK keys at a time with an online softmax. GQA
// (query head h reads KV head h / group) and the causal mask
// (j > i + sk − sq). Output has heads merged ([sq, heads·d]).
// Metal uses BK = 16 (ks + vs = 16 KiB of the 32 KiB threadgroup budget).
struct P { uint heads; uint group; uint sq; uint sk; uint d; float scale; uint causal; uint _c; };

constant uint BK = 16u;

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* q [[buffer(1)]],
                  device const float* k [[buffer(2)]],
                  device const float* v [[buffer(3)]],
                  device float* out [[buffer(4)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]]) {
    threadgroup float ks[2048];
    threadgroup float vs[2048];
    uint h = wid.y;
    uint kh = h / p.group;
    uint i = wid.x * 64u + lid.x;
    bool live = i < p.sq;
    uint d = p.d;
    float qr[128];
    float acc[128];
    for (uint c = 0u; c < 128u; c++) { qr[c] = 0.0f; acc[c] = 0.0f; }
    if (live) {
        for (uint c = 0u; c < d; c++) { qr[c] = q[(h * p.sq + i) * d + c] * p.scale; }
    }
    uint limit = p.sk;
    if (p.causal != 0u && live) { limit = min(p.sk, i + 1u + p.sk - p.sq); }
    float m = -3.0e38f;
    float l = 0.0f;
    float s[16];
    for (uint j0 = 0u; j0 < p.sk; j0 += BK) {
        uint nk = min(BK, p.sk - j0);
        for (uint e = lid.x; e < BK * d; e += 64u) {
            uint jj = e / d;
            float kv = 0.0f;
            float vv = 0.0f;
            if (jj < nk) {
                uint g = (kh * p.sk + j0 + jj) * d + (e % d);
                kv = k[g];
                vv = v[g];
            }
            ks[e] = kv;
            vs[e] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live && j0 < limit) {
            uint nkk = min(nk, limit - j0);
            float mt = m;
            for (uint jj = 0u; jj < nkk; jj++) {
                float dot = 0.0f;
                for (uint c = 0u; c < d; c++) { dot = fma(qr[c], ks[jj * d + c], dot); }
                s[jj] = dot;
                mt = max(mt, dot);
            }
            float corr = exp(m - mt);
            l = l * corr;
            for (uint c = 0u; c < d; c++) { acc[c] = acc[c] * corr; }
            for (uint jj = 0u; jj < nkk; jj++) {
                float pj = exp(s[jj] - mt);
                l = l + pj;
                for (uint c = 0u; c < d; c++) { acc[c] = fma(pj, vs[jj * d + c], acc[c]); }
            }
            m = mt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (live) {
        float inv = 1.0f / l;
        for (uint c = 0u; c < d; c++) { out[(i * p.heads + h) * d + c] = acc[c] * inv; }
    }
}
