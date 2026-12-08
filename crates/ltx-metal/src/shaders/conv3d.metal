// mt_conv3d: implicit-GEMM 3-D convolution over one [cin, t, h, w] volume
// (groups = 1): M = ot·oh·ow output voxels, N = cout, K = cin·kt·kh·kw.
// Padding by address: temporal zero (front/back), spatial zero or reflect.
// ep: 0 none, 1 relu, 2 add+relu, 3 add.
struct P { uint cin; uint cout; uint t; uint h; uint w; uint kt; uint kh; uint kw;
           uint st; uint sh; uint sw; uint pt0; uint ph0; uint pw0; uint reflect; uint has_bias;
           uint ep; uint ot; uint oh; uint ow; };

float load_w(device const {W_TYPE}* w, device const float* wscale, uint grp, uint i) { {W_LOAD} }

// Reflect / zero padding index, −1 for a zero.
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

inline float load_x(constant P& p, device const float* x, uint m, uint kidx) {
    uint plane = p.oh * p.ow;
    uint to = m / plane;
    uint r = m % plane;
    uint yo = r / p.ow;
    uint xo = r % p.ow;
    uint kvol = p.kt * p.kh * p.kw;
    uint ci = kidx / kvol;
    uint rr = kidx % kvol;
    uint dt = rr / (p.kh * p.kw);
    uint dy = (rr / p.kw) % p.kh;
    uint dx = rr % p.kw;
    int ti = int(to * p.st + dt) - int(p.pt0);
    if (ti < 0 || ti >= int(p.t)) { return 0.0f; }
    int yi = pad_index(p, int(yo * p.sh + dy) - int(p.ph0), p.h);
    if (yi < 0) { return 0.0f; }
    int xi = pad_index(p, int(xo * p.sw + dx) - int(p.pw0), p.w);
    if (xi < 0) { return 0.0f; }
    return x[((ci * p.t + uint(ti)) * p.h + uint(yi)) * p.w + uint(xi)];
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
    threadgroup float xs[1024];
    threadgroup float ws[1024];
    uint mt = p.ot * p.oh * p.ow;
    uint kt = p.cin * p.kt * p.kh * p.kw;
    uint m0 = (wid.y + wid.z * nwg.y) * 64u;
    uint n0 = wid.x * 64u;
    uint tx = lid.x;
    uint ty = lid.y;
    uint tid = ty * 16u + tx;
    float4 c0 = float4(0.0f);
    float4 c1 = float4(0.0f);
    float4 c2 = float4(0.0f);
    float4 c3 = float4(0.0f);
    for (uint k0 = 0u; k0 < kt; k0 += 16u) {
        for (uint i = 0u; i < 4u; i++) {
            uint e = tid + i * 256u;
            uint r = e / 16u;
            uint kk = e % 16u;
            uint gk = k0 + kk;
            float xv = 0.0f;
            if (m0 + r < mt && gk < kt) { xv = load_x(p, x, m0 + r, gk); }
            xs[kk * 64u + r] = xv;
            float wv = 0.0f;
            if (n0 + r < p.cout && gk < kt) { wv = load_w(w, nullptr, 0u, (n0 + r) * kt + gk); }
            ws[kk * 64u + r] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; kk++) {
            uint o = kk * 64u;
            float4 bb = float4(ws[o + tx], ws[o + tx + 16u], ws[o + tx + 32u], ws[o + tx + 48u]);
            c0 = fma(float4(xs[o + ty]), bb, c0);
            c1 = fma(float4(xs[o + ty + 16u]), bb, c1);
            c2 = fma(float4(xs[o + ty + 32u]), bb, c2);
            c3 = fma(float4(xs[o + ty + 48u]), bb, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float4 accs[4] = {c0, c1, c2, c3};
    for (uint i = 0u; i < 4u; i++) {
        uint m = m0 + ty + 16u * i;
        if (m >= mt) { continue; }
        for (uint j = 0u; j < 4u; j++) {
            uint n = n0 + tx + 16u * j;
            if (n >= p.cout) { continue; }
            float v = accs[i][j];
            if (p.has_bias != 0u) { v = v + bias[n]; }
            uint o = n * mt + m;
            if (p.ep == 1u) { v = max(v, 0.0f); }
            if (p.ep == 2u) { v = max(v + res[o], 0.0f); }
            if (p.ep == 3u) { v = v + res[o]; }
            out[o] = v;
        }
    }
    if (p.cin == 0xfffffffeu) { out[0] = res[0] + bias[0]; }
}
