// mt_conv2d: implicit-GEMM conv2d, NCHW, stride 1, pad k/2: M = frames·OH·OW
// output pixels, N = cout, K = cin·k². The im2col happens in the tile loader,
// which also reads the concat (`cin_a` channels from `a`, then `cin_b` from
// `b`) and the nearest ×2 upsample (`up = 2`) by address.
// ep: 0 none, 1 relu, 2 add+relu, 3 add.
struct P { uint frames; uint cin_a; uint cin_b; uint cout; uint h; uint w; uint up; uint k;
           uint has_b; uint has_bias; uint ep; uint _p; };

float load_w(device const {W_TYPE}* w, device const float* wscale, uint grp, uint i) { {W_LOAD} }

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* a [[buffer(1)]],
                  device const float* b [[buffer(2)]],
                  device const {W_TYPE}* w [[buffer(3)]],
                  device const float* bias [[buffer(4)]],
                  device const float* res [[buffer(5)]],
                  device float* out [[buffer(6)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    threadgroup float xs[1024];
    threadgroup float ws[1024];
    uint oh = p.h * p.up;
    uint ow = p.w * p.up;
    uint mt = p.frames * oh * ow;
    uint kk2 = p.k * p.k;
    uint kt = (p.cin_a + p.cin_b) * kk2;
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
            if (m0 + r < mt && gk < kt) {
                uint plane = oh * ow;
                uint f = (m0 + r) / plane;
                uint rr = (m0 + r) % plane;
                uint oy = rr / ow;
                uint ox = rr % ow;
                uint ci = gk / kk2;
                uint rrr = gk % kk2;
                uint ky = rrr / p.k;
                uint kx = rrr % p.k;
                int pad = int(p.k / 2u);
                int yy = int(oy) + int(ky) - pad;
                int xx = int(ox) + int(kx) - pad;
                if (yy >= 0 && xx >= 0 && yy < int(oh) && xx < int(ow)) {
                    uint sy = uint(yy) / p.up;
                    uint sx = uint(xx) / p.up;
                    if (ci < p.cin_a) {
                        xv = a[((f * p.cin_a + ci) * p.h + sy) * p.w + sx];
                    } else {
                        xv = b[((f * p.cin_b + (ci - p.cin_a)) * p.h + sy) * p.w + sx];
                    }
                }
            }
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
    uint plane = oh * ow;
    float4 accs[4] = {c0, c1, c2, c3};
    for (uint i = 0u; i < 4u; i++) {
        uint m = m0 + ty + 16u * i;
        if (m >= mt) { continue; }
        uint f = m / plane;
        uint px = m % plane;
        for (uint j = 0u; j < 4u; j++) {
            uint n = n0 + tx + 16u * j;
            if (n >= p.cout) { continue; }
            float v = accs[i][j];
            if (p.has_bias != 0u) { v = v + bias[n]; }
            uint o = (f * p.cout + n) * plane + px;
            if (p.ep == 1u) { v = max(v, 0.0f); }
            if (p.ep == 2u) { v = max(v + res[o], 0.0f); }
            if (p.ep == 3u) { v = v + res[o]; }
            if (p.ep == 4u && v < 0.0f) { v = res[n] * v; }
            out[o] = v;
        }
    }
    if (p.has_b == 7777u) { out[0] = b[0] + res[0] + bias[0]; }
}
