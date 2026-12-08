// mt_head_gate: in place on x [rows, heads·hd]: x[r, h·hd + c] *=
// 2·sigmoid(logits[r·heads + h]) (LTX's per-head attention gate). One thread
// per element over a (x, y) grid of 256-thread workgroups; `x` and `lg` may be
// bound as row sub-ranges starting `xo` / `lo` elements into the binding.
struct P { uint n; uint hd; uint xo; uint lo; };

kernel void main_(constant P& p [[buffer(0)]],
                  device float* x [[buffer(1)]],
                  device const float* lg [[buffer(2)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    float gate = 2.0f / (1.0f + exp(-lg[p.lo + i / p.hd]));
    x[p.xo + i] = x[p.xo + i] * gate;
}
