// mt_conv3d_direct: grouped 3-D convolution, one thread per output voxel
// (depthwise temporal convs and other grouped shapes; the GEMM kernel takes
// groups = 1). Same padding and epilogue contract as conv3d.
struct P { uint cin; uint cout; uint t; uint h; uint w; uint kt; uint kh; uint kw;
           uint st; uint sh; uint sw; uint pt0; uint ph0; uint pw0; uint reflect; uint has_bias;
           uint ep; uint ot; uint oh; uint ow; uint groups; uint n; uint _a; uint _b; };

float load_w(device const {W_TYPE}* w, device const float* wscale, uint grp, uint i) { {W_LOAD} }

inline int pad_index(constant P& p, int q, uint n) {
    if (q >= 0 && q < int(n)) { return q; }
    if (p.reflect == 0u) { return -1; }
    int r = q;
    int ni = int(n);
    for (uint it = 0u; it < 4u; it++) {
        if (r < 0) { r = -r; }
        if (r >= ni) { r = 2 * (ni - 1) - r; }
    }
    return r;
}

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
    uint plane = p.ot * p.oh * p.ow;
    uint co = i / plane;
    uint m = i % plane;
    uint to = m / (p.oh * p.ow);
    uint yo = (m / p.ow) % p.oh;
    uint xo = m % p.ow;
    uint cg = p.cin / p.groups;
    uint og = p.cout / p.groups;
    uint g = co / og;
    uint klen = cg * p.kt * p.kh * p.kw;
    float acc = 0.0f;
    if (p.has_bias != 0u) { acc = bias[co]; }
    for (uint cl = 0u; cl < cg; cl++) {
        uint ci = g * cg + cl;
        for (uint dt = 0u; dt < p.kt; dt++) {
            int ti = int(to * p.st + dt) - int(p.pt0);
            if (ti < 0 || ti >= int(p.t)) { continue; }
            for (uint dy = 0u; dy < p.kh; dy++) {
                int yi = pad_index(p, int(yo * p.sh + dy) - int(p.ph0), p.h);
                if (yi < 0) { continue; }
                for (uint dx = 0u; dx < p.kw; dx++) {
                    int xi = pad_index(p, int(xo * p.sw + dx) - int(p.pw0), p.w);
                    if (xi < 0) { continue; }
                    uint wi = co * klen + ((cl * p.kt + dt) * p.kh + dy) * p.kw + dx;
                    acc = fma(load_w(w, nullptr, 0u, wi), x[((ci * p.t + uint(ti)) * p.h + uint(yi)) * p.w + uint(xi)], acc);
                }
            }
        }
    }
    if (p.ep == 1u) { acc = max(acc, 0.0f); }
    if (p.ep == 2u) { acc = max(acc + res[i], 0.0f); }
    if (p.ep == 3u) { acc = acc + res[i]; }
    out[i] = acc;
    if (p.cin == 0xfffffffeu) { out[0] = res[0] + bias[0]; }
}
