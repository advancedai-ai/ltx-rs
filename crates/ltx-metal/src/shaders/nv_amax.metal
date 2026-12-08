// mt_nv_amax: one pass of max |bf16(x)| (the NVFP4 activation recipe's tensor
// maximum, ltx_core::quant::Nvfp4::round_rows). Workgroup g reduces elements
// [g·chunk, (g+1)·chunk) of x[x_off..x_off + n] into part[g]; run it again on
// the partials (`round` = 0 there: they are already bf16) until one is left.
// A tree in workgroup memory, no atomics.
struct P { uint n; uint x_off; uint chunk; uint round; uint out_off; uint _a; uint _b; uint _c; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device float* part [[buffer(2)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    threadgroup float red[256];
    uint g = wg_index(wid, nwg);
    uint start = g * p.chunk;
    uint end = min(start + p.chunk, p.n);
    float m = 0.0f;
    for (uint i = start + lid.x; i < end; i += 256u) {
        float v = x[p.x_off + i];
        if (p.round != 0u) { v = bf16_round(v); }
        v = fabs(v);
        if (v > m || v != v) { m = v; }
    }
    red[lid.x] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid.x < s) {
            float o = red[lid.x + s];
            if (o > red[lid.x] || o != o) { red[lid.x] = o; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid.x == 0u) { part[p.out_off + g] = red[0]; }
}
