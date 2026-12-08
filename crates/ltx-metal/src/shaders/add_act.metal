// mt_add_act: in place, x[i] = act(x[i] + r[i]) for i < n (the latent
// upsampler's ResBlock tail). One thread per element over a (x, y) grid of
// 256-thread workgroups.
struct P { uint n; uint act; uint _a; uint _b; };

kernel void main_(constant P& p [[buffer(0)]],
                  device float* x [[buffer(1)]],
                  device const float* r [[buffer(2)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    x[i] = act(x[i] + r[i], p.act);
}
