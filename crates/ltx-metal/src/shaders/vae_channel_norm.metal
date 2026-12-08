// mt_vae_channel_norm: per location of [c, t, hw], RMS (center 0) or
// LayerNorm (center 1) over the c channels, then · w[c] + b[c] (has_w / has_b),
// then act; written to [c, front + t + back, hw] with the edge frames
// replicated. One thread per input location.
struct P { uint c; uint t; uint hw; uint center; uint has_w; uint has_b; uint act; uint front;
           uint back; float eps; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device const float* w [[buffer(2)]],
                  device const float* b [[buffer(3)]],
                  device float* out [[buffer(4)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint l = wg_index(wid, nwg) * 256u + lid.x;
    uint n = p.t * p.hw;
    if (l >= n) { return; }
    float s = 0.0f;
    float q = 0.0f;
    for (uint ci = 0u; ci < p.c; ci++) {
        float v = x[ci * n + l];
        s = s + v;
        q = q + v * v;
    }
    float fc = float(p.c);
    float mean = 0.0f;
    float inv = 0.0f;
    if (p.center != 0u) {
        mean = s / fc;
        inv = rsqrt(max(q / fc - mean * mean, 0.0f) + p.eps);
    } else {
        inv = rsqrt(q / fc + p.eps);
    }
    uint ti = l / p.hw;
    uint j = l % p.hw;
    uint tp = p.front + p.t + p.back;
    uint o0 = ti + p.front;
    uint o1 = ti + p.front;
    if (ti == 0u) { o0 = 0u; }
    if (ti == p.t - 1u) { o1 = tp - 1u; }
    for (uint ci = 0u; ci < p.c; ci++) {
        float wc = 1.0f;
        float bc = 0.0f;
        if (p.has_w != 0u) { wc = w[ci]; }
        if (p.has_b != 0u) { bc = b[ci]; }
        float y = act((x[ci * n + l] - mean) * inv * wc + bc, p.act);
        for (uint o = o0; o <= o1; o++) {
            out[(ci * tp + o) * p.hw + j] = y;
        }
    }
}
