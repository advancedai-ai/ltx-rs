// mt_vsa_qk8: the INT8 Q·Kᵀ rounding of the VSA fine stage, emulated in f32
// (ltx_core::vsa::qk8_round). mode 0: one workgroup per head, kmean[h][c] =
// mean of K over the sequence. mode 1: one workgroup per (tile, head): the
// scales max|q| / 127 and max|k − kmean| / 127 over the tile's real tokens,
// then q8 = round(q · (1/qs))·qs and k8 = round((k − kmean) · (1/ks))·ks (ties to
// even, clamped to ±127) for those tokens. CUDA runs int8 tensor cores on
// the same codes.
struct P { uint heads; uint seq; uint d; uint nb; uint te; uint mode; uint _a; uint _b; };

inline float clamp_code(float v) { return clamp(rint(v), -127.0f, 127.0f); }

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* q [[buffer(1)]],
                  device const float* k [[buffer(2)]],
                  device const uint* slot [[buffer(3)]],
                  device const uint* bsz [[buffer(4)]],
                  device float* kmean [[buffer(5)]],
                  device float* q8 [[buffer(6)]],
                  device float* k8 [[buffer(7)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]]) {
    threadgroup float redq[256];
    threadgroup float redk[256];
    uint tid = lid.x;
    if (p.mode == 0u) {
        uint h = wid.x;
        if (tid >= p.d) { return; }
        float acc = 0.0f;
        for (uint tok = 0u; tok < p.seq; tok++) {
            acc = acc + k[(h * p.seq + tok) * p.d + tid];
        }
        kmean[h * p.d + tid] = acc / float(p.seq);
        return;
    }
    uint t = wid.x;
    uint h = wid.y;
    uint n = bsz[t];
    uint total = n * p.d;
    float qm = 0.0f;
    float km = 0.0f;
    for (uint i = tid; i < total; i += 256u) {
        uint tok = slot[t * p.te + i / p.d];
        uint c = i % p.d;
        uint idx = (h * p.seq + tok) * p.d + c;
        qm = max(qm, fabs(q[idx]));
        km = max(km, fabs(k[idx] - kmean[h * p.d + c]));
    }
    redq[tid] = qm;
    redk[tid] = km;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            redq[tid] = max(redq[tid], redq[tid + s]);
            redk[tid] = max(redk[tid], redk[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float qs = redq[0] / 127.0f;
    float ks = redk[0] / 127.0f;
    for (uint i = tid; i < total; i += 256u) {
        uint tok = slot[t * p.te + i / p.d];
        uint c = i % p.d;
        uint idx = (h * p.seq + tok) * p.d + c;
        float qv = 0.0f;
        float kv = 0.0f;
        if (qs > 0.0f) { qv = clamp_code(q[idx] * (1.0f / qs)) * qs; }
        if (ks > 0.0f) { kv = clamp_code((k[idx] - kmean[h * p.d + c]) * (1.0f / ks)) * ks; }
        q8[idx] = qv;
        k8[idx] = kv;
    }
}
