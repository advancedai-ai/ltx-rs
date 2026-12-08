// mt_linear: y[y_off + m·n + n'] = act(Σ_k x[x_off + m·k + k'] · W[n', k'] + b[n']) (element offsets).
// 64×64 output tile per workgroup, 16×16 threads, the 4×4 register block as
// four named float4 (some compilers spill array accumulators). W is read
// through `load_w`: f16 pairs, f32, or int8 / 4-bit codes with per-group
// scales (`p._p` columns per group, binding 5).
struct P { uint m; uint n; uint k; uint x_off; uint y_off; uint has_bias; uint act; uint _p; };

float load_w(device const {W_TYPE}* w, device const float* wscale, uint grp, uint i) { {W_LOAD} }

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device const {W_TYPE}* w [[buffer(2)]],
                  device const float* bias [[buffer(3)]],
                  device float* y [[buffer(4)]],
                  device const float* wscale [[buffer(5)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]]) {
    threadgroup float xs[1024];   // [16 k][64 rows]
    threadgroup float ws[1024];   // [16 k][64 cols]
    uint m0 = wid.y * 64u;
    uint n0 = wid.x * 64u;
    uint tx = lid.x;
    uint ty = lid.y;
    uint tid = ty * 16u + tx;
    float4 c0 = float4(0.0f);   // row ty,      cols tx + 16j
    float4 c1 = float4(0.0f);   // row ty + 16
    float4 c2 = float4(0.0f);   // row ty + 32
    float4 c3 = float4(0.0f);   // row ty + 48
    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        for (uint t = 0u; t < 4u; t++) {
            uint e = tid + t * 256u;
            uint r = e / 16u;
            uint kk = e % 16u;
            uint gk = k0 + kk;
            float xv = 0.0f;
            if (m0 + r < p.m && gk < p.k) { xv = x[p.x_off + (m0 + r) * p.k + gk]; }
            xs[kk * 64u + r] = xv;
            float wv = 0.0f;
            if (n0 + r < p.n && gk < p.k) { wv = load_w(w, wscale, p._p, (n0 + r) * p.k + gk); }
            ws[kk * 64u + r] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; kk++) {
            uint o = kk * 64u;
            float4 b = float4(ws[o + tx], ws[o + tx + 16u], ws[o + tx + 32u], ws[o + tx + 48u]);
            c0 = fma(float4(xs[o + ty]), b, c0);
            c1 = fma(float4(xs[o + ty + 16u]), b, c1);
            c2 = fma(float4(xs[o + ty + 32u]), b, c2);
            c3 = fma(float4(xs[o + ty + 48u]), b, c3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float4 rows[4] = {c0, c1, c2, c3};
    for (uint i = 0u; i < 4u; i++) {
        uint m = m0 + ty + 16u * i;
        float4 v = rows[i];
        float vs[4] = {v.x, v.y, v.z, v.w};
        for (uint j = 0u; j < 4u; j++) {
            uint n = n0 + tx + 16u * j;
            if (m >= p.m || n >= p.n) { continue; }
            float o = vs[j];
            if (p.has_bias != 0u) { o = o + bias[n]; }
            y[p.y_off + m * p.n + n] = act(o, p.act);
        }
    }
}
