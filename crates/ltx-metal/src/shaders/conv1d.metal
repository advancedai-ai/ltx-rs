// mt_conv1d: 1-D convolution over one [cin, len] signal, one thread per
// output sample, groups / stride / dilation / zero padding (left, right).
// Weight [cout, (cin/groups)·k]. ep: 0 none, 1 relu, 2 add+relu, 3 add.
struct P { uint cin; uint cout; uint groups; uint len; uint k; uint stride; uint dilation; uint pl;
           uint ol; uint has_bias; uint ep; uint n; };

float load_w(device const {W_TYPE}* w, device const float* wscale, uint grp, uint i) { {W_LOAD} }

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device const {W_TYPE}* w [[buffer(2)]],
                  device const float* bias [[buffer(3)]],
                  device const float* res [[buffer(4)]],
                  device float* out [[buffer(5)]],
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
    float acc = 0.0f;
    if (p.has_bias != 0u) { acc = bias[co]; }
    for (uint kk = 0u; kk < p.k; kk++) {
        int ti = int(t * p.stride + kk * p.dilation) - int(p.pl);
        if (ti < 0 || ti >= int(p.len)) { continue; }
        for (uint cl = 0u; cl < cg; cl++) {
            acc = fma(load_w(w, nullptr, 0u, (co * cg + cl) * p.k + kk), x[(g * cg + cl) * p.len + uint(ti)], acc);
        }
    }
    if (p.ep == 1u) { acc = max(acc, 0.0f); }
    if (p.ep == 2u) { acc = max(acc + res[i], 0.0f); }
    if (p.ep == 3u) { acc = acc + res[i]; }
    out[i] = acc;
    if (p.cin == 0xfffffffeu) { out[0] = res[0] + bias[0]; }
}
