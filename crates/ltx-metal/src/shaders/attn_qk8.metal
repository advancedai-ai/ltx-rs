// mt_attn_qk8: the INT8 Q·Kᵀ rounding of dense attention, emulated in f32
// (ltx_core::vsa::attn_qk8_round). mode 0: one workgroup per KV head,
// kmean[h][c] = mean of K over the keys. mode 1: one workgroup per (64-row
// tile, head) of Q: qs = max|q| / 127 over the tile, q8 = round(q · (1/qs))·qs (the CUDA kernels' form; `/` is not).
// mode 2: the same for K per (tile, KV head) on k − kmean (the mean is not
// added back: softmax ignores a per-query constant). Rounding ties to even,
// clamped to ±127, as the int8 tensor cores see it.
// mode 3 / 4 (FP8 P·V, ltx_core::vsa::attn_v8_round): with k = V, kmean its
// per-channel mean (mode 0 on V) and q8 unused: mode 3, one workgroup per KV
// head, writes vscale[h] = max|v − mean| / 448 into k8[h]; mode 4, one
// workgroup per (64-row tile, KV head), writes the unitless E4M3 codes of
// (v − mean) / vscale into q8 (reads the scale from k8[h]).
struct P { uint heads; uint kvh; uint sq; uint sk; uint d; uint mode; uint _a; uint _b; };

inline float clamp_code(float v) { return clamp(rint(v), -127.0f, 127.0f); }

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* q [[buffer(1)]],
                  device const float* k [[buffer(2)]],
                  device float* kmean [[buffer(3)]],
                  device float* q8 [[buffer(4)]],
                  device float* k8 [[buffer(5)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]]) {
    threadgroup float red[256];
    uint tid = lid.x;
    if (p.mode == 0u) {
        uint h = wid.x;
        if (tid >= p.d) { return; }
        float acc = 0.0f;
        for (uint tok = 0u; tok < p.sk; tok++) {
            acc = acc + k[(h * p.sk + tok) * p.d + tid];
        }
        kmean[h * p.d + tid] = acc / float(max(p.sk, 1u));
        return;
    }
    if (p.mode == 3u) {
        uint h = wid.x;
        float mx = 0.0f;
        for (uint i = tid; i < p.sk * p.d; i += 256u) {
            mx = max(mx, fabs(k[h * p.sk * p.d + i] - kmean[h * p.d + i % p.d]));
        }
        red[tid] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) { red[tid] = max(red[tid], red[tid + s]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) { k8[h] = red[0] / 448.0f; }
        return;
    }
    if (p.mode == 4u) {
        uint t = wid.x;
        uint h = wid.y;
        uint row0 = t * 64u;
        uint rows = min(64u, p.sk - row0);
        uint base = (h * p.sk + row0) * p.d;
        float sc = k8[h];
        float inv = 0.0f;
        if (sc > 0.0f) { inv = 1.0f / sc; }
        for (uint i = tid; i < rows * p.d; i += 256u) {
            uint c = i % p.d;
            q8[base + i] = e4m3_decode(e4m3_sat((k[base + i] - kmean[h * p.d + c]) * inv));
        }
        return;
    }
    uint t = wid.x;
    uint h = wid.y;
    uint rows_total = (p.mode == 1u) ? p.sq : p.sk;
    uint row0 = t * 64u;
    uint rows = min(64u, rows_total - row0);
    uint base = (h * rows_total + row0) * p.d;
    uint total = rows * p.d;
    float mx = 0.0f;
    for (uint i = tid; i < total; i += 256u) {
        uint c = i % p.d;
        float v = 0.0f;
        if (p.mode == 1u) { v = q[base + i]; } else { v = k[base + i] - kmean[h * p.d + c]; }
        mx = max(mx, fabs(v));
    }
    red[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) { red[tid] = max(red[tid], red[tid + s]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sc = red[0] / 127.0f;
    for (uint i = tid; i < total; i += 256u) {
        uint c = i % p.d;
        float v = 0.0f;
        if (p.mode == 1u) { v = q[base + i]; } else { v = k[base + i] - kmean[h * p.d + c]; }
        float r = 0.0f;
        if (sc > 0.0f) { r = clamp_code(v * (1.0f / sc)) * sc; }
        if (p.mode == 1u) { q8[base + i] = r; } else { k8[base + i] = r; }
    }
}
