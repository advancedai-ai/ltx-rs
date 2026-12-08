// mt_tone_map: in place, x[i] ← x[i] · (1 − 0.8·s·σ(4·s·(|x[i]| − 1))) for
// i < n, s = 0.75 · compression (the latent-upsample pipeline's
// `tone_map_latents`). One thread per element over a (x, y) grid of
// 256-thread workgroups.
struct P { uint n; uint s; uint _a; uint _b; };

kernel void main_(constant P& p [[buffer(0)]],
                  device float* x [[buffer(1)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    float s = as_type<float>(p.s);
    float v = x[i];
    float sig = 1.0f / (1.0f + exp(-(4.0f * s * (fabs(v) - 1.0f))));
    x[i] = v * (1.0f - 0.8f * s * sig);
}
