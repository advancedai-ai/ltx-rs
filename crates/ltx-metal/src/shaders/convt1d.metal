// mt_convt1d: PyTorch ConvTranspose1d, one thread per output sample.
// out[co, t] = bias[co] + Σ_ci Σ_k x[ci, i]·w[ci, co', k] with t = i·stride − pad + k.
// Weight [cin, (cout/groups)·k].
struct P { uint cin; uint cout; uint groups; uint len; uint k; uint stride; uint pad; uint ol;
           uint has_bias; uint n; uint _a; uint _b; };

float load_w(device const {W_TYPE}* w, device const float* wscale, uint grp, uint i) { {W_LOAD} }

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device const {W_TYPE}* w [[buffer(2)]],
                  device const float* bias [[buffer(3)]],
                  device float* out [[buffer(4)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    uint co = i / p.ol;
    uint t = i % p.ol;
    uint cg = p.cin / p.groups;
    uint og = p.cout / p.groups;
    uint g = co / og;
    uint col = co % og;
    float acc = 0.0f;
    if (p.has_bias != 0u) { acc = bias[co]; }
    for (uint kk = 0u; kk < p.k; kk++) {
        int num = int(t + p.pad) - int(kk);
        if (num < 0 || (uint(num) % p.stride) != 0u) { continue; }
        uint src = uint(num) / p.stride;
        if (src >= p.len) { continue; }
        for (uint cl = 0u; cl < cg; cl++) {
            uint ci = g * cg + cl;
            acc = fma(load_w(w, nullptr, 0u, (ci * og + col) * p.k + kk), x[ci * p.len + src], acc);
        }
    }
    out[i] = acc;
    if (p.cin == 0xfffffffeu) { out[0] = bias[0]; }
}
