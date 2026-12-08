// mt_group_norm: GroupNorm over [c, t, hw]: one workgroup per (frame, group) when
// per_frame, else per group over the whole volume. Two-pass statistics, then
// y = (x − mean)·inv·w[c] + b[c], then act.
struct P { uint c; uint t; uint hw; uint groups; uint per_frame; uint act; float eps; uint cg; };

inline float block_sum(threadgroup float* red, float v, uint t) {
    red[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (t < s) { red[t] = red[t] + red[t + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device const float* w [[buffer(2)]],
                  device const float* b [[buffer(3)]],
                  device float* out [[buffer(4)]],
                  uint tid [[thread_index_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]]) {
    threadgroup float red[256];
    uint g = wid.x % p.groups;
    uint f = wid.x / p.groups;
    uint tl = p.t;
    uint t0 = 0u;
    if (p.per_frame != 0u) { tl = 1u; t0 = f; }
    uint n = p.cg * tl * p.hw;
    float s = 0.0f;
    for (uint e = tid; e < n; e += 256u) {
        uint cl = e / (tl * p.hw);
        uint rem = e % (tl * p.hw);
        uint ti = t0 + rem / p.hw;
        uint i = rem % p.hw;
        s = s + x[((g * p.cg + cl) * p.t + ti) * p.hw + i];
    }
    float mean = block_sum(red, s, tid) / float(n);
    float q = 0.0f;
    for (uint e = tid; e < n; e += 256u) {
        uint cl = e / (tl * p.hw);
        uint rem = e % (tl * p.hw);
        uint ti = t0 + rem / p.hw;
        uint i = rem % p.hw;
        float d = x[((g * p.cg + cl) * p.t + ti) * p.hw + i] - mean;
        q = q + d * d;
    }
    float inv = rsqrt(block_sum(red, q, tid) / float(n) + p.eps);
    for (uint e = tid; e < n; e += 256u) {
        uint cl = e / (tl * p.hw);
        uint rem = e % (tl * p.hw);
        uint ti = t0 + rem / p.hw;
        uint i = rem % p.hw;
        uint ci = g * p.cg + cl;
        uint idx = (ci * p.t + ti) * p.hw + i;
        out[idx] = act((x[idx] - mean) * inv * w[ci] + b[ci], p.act);
    }
}
