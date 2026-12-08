// mt_audio_pixel_norm: RMS norm across the channels of [c, inner], one
// thread per position i: out[ci, i] = act(x[ci, i] / sqrt(mean_c x² + eps)).
struct P { uint c; uint inner; uint act; float eps; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.inner) { return; }
    float sq = 0.0f;
    for (uint ci = 0u; ci < p.c; ci++) {
        float v = x[ci * p.inner + i];
        sq = fma(v, v, sq);
    }
    float rms = sqrt(sq / float(p.c) + p.eps);
    for (uint ci = 0u; ci < p.c; ci++) {
        out[ci * p.inner + i] = act(x[ci * p.inner + i] / rms, p.act);
    }
}
