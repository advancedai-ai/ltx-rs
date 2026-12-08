// mt_linear4: y[y_off + m·n + n'] = act(Σ_k x[x_off + m·k + k'] · W[n', k'] + b[n'])
// (element offsets), ported from linear4.wgsl: 128×128 output tiles, 256
// threads, 8×8 outputs per thread in sixteen named float4 accumulators (no
// arrays: some compilers spill them), BK = 16. Shared memory holds both
// operands transposed as float4 ([k][row / 4]), so each k step is four float4
// loads for 64 FMAs. Each output sums over k in the same order with the same
// fma as linear3, so the two agree bit for bit. Same uniform block and
// bindings as linear3, so the f16 / int8 / int4 weight loaders (`load_w`,
// binding 5) apply unchanged.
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
    threadgroup float4 xs[512];   // [16 k][128 rows / 4]
    threadgroup float4 ws[512];   // [16 k][128 cols / 4]
    uint m0 = wid.y * 128u;
    uint n0 = wid.x * 128u;
    uint tx = lid.x;
    uint ty = lid.y;
    uint tid = ty * 16u + tx;
    float4 c00 = float4(0.0f);
    float4 c01 = float4(0.0f);
    float4 c10 = float4(0.0f);
    float4 c11 = float4(0.0f);
    float4 c20 = float4(0.0f);
    float4 c21 = float4(0.0f);
    float4 c30 = float4(0.0f);
    float4 c31 = float4(0.0f);
    float4 c40 = float4(0.0f);
    float4 c41 = float4(0.0f);
    float4 c50 = float4(0.0f);
    float4 c51 = float4(0.0f);
    float4 c60 = float4(0.0f);
    float4 c61 = float4(0.0f);
    float4 c70 = float4(0.0f);
    float4 c71 = float4(0.0f);
    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        // Loads: each thread writes whole float4s (a component store into a
        // shared float4 may compile to read-modify-write and race): rows
        // 4q .. 4q+3 at k0 + kk, kk fastest across lanes for coalescing.
        for (uint t = 0u; t < 2u; t++) {
            uint e = tid + t * 256u;
            uint kk = e % 16u;
            uint q4 = e / 16u;            // 0 .. 31: rows 4·q4 .. 4·q4 + 3
            uint gk = k0 + kk;
            float4 xv = float4(0.0f);
            float4 wv = float4(0.0f);
            if (gk < p.k) {
                uint mr = m0 + 4u * q4;
                uint nr = n0 + 4u * q4;
                float xl0 = (mr < p.m) ? x[p.x_off + mr * p.k + gk] : 0.0f;
                float xl1 = (mr + 1u < p.m) ? x[p.x_off + (mr + 1u) * p.k + gk] : 0.0f;
                float xl2 = (mr + 2u < p.m) ? x[p.x_off + (mr + 2u) * p.k + gk] : 0.0f;
                float xl3 = (mr + 3u < p.m) ? x[p.x_off + (mr + 3u) * p.k + gk] : 0.0f;
                xv = float4(xl0, xl1, xl2, xl3);
                float wl0 = (nr < p.n) ? load_w(w, wscale, p._p, nr * p.k + gk) : 0.0f;
                float wl1 = (nr + 1u < p.n) ? load_w(w, wscale, p._p, (nr + 1u) * p.k + gk) : 0.0f;
                float wl2 = (nr + 2u < p.n) ? load_w(w, wscale, p._p, (nr + 2u) * p.k + gk) : 0.0f;
                float wl3 = (nr + 3u < p.n) ? load_w(w, wscale, p._p, (nr + 3u) * p.k + gk) : 0.0f;
                wv = float4(wl0, wl1, wl2, wl3);
            }
            xs[kk * 32u + q4] = xv;
            ws[kk * 32u + q4] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; kk++) {
            uint o = kk * 32u;
            float4 a0 = xs[o + ty];
            float4 a1 = xs[o + 16u + ty];
            float4 b0 = ws[o + tx];
            float4 b1 = ws[o + 16u + tx];
            c00 = fma(float4(a0.x), b0, c00);
            c01 = fma(float4(a0.x), b1, c01);
            c10 = fma(float4(a0.y), b0, c10);
            c11 = fma(float4(a0.y), b1, c11);
            c20 = fma(float4(a0.z), b0, c20);
            c21 = fma(float4(a0.z), b1, c21);
            c30 = fma(float4(a0.w), b0, c30);
            c31 = fma(float4(a0.w), b1, c31);
            c40 = fma(float4(a1.x), b0, c40);
            c41 = fma(float4(a1.x), b1, c41);
            c50 = fma(float4(a1.y), b0, c50);
            c51 = fma(float4(a1.y), b1, c51);
            c60 = fma(float4(a1.z), b0, c60);
            c61 = fma(float4(a1.z), b1, c61);
            c70 = fma(float4(a1.w), b0, c70);
            c71 = fma(float4(a1.w), b1, c71);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Store one float4 per (row, col-block) pair; bounds-checked per element.
    {
        uint rows_m[8] = {m0 + 4u * ty, m0 + 4u * ty + 1u, m0 + 4u * ty + 2u, m0 + 4u * ty + 3u,
                          m0 + 64u + 4u * ty, m0 + 64u + 4u * ty + 1u, m0 + 64u + 4u * ty + 2u, m0 + 64u + 4u * ty + 3u};
        float4 cols[8][2] = {{c00, c01}, {c10, c11}, {c20, c21}, {c30, c31},
                             {c40, c41}, {c50, c51}, {c60, c61}, {c70, c71}};
        for (uint i = 0u; i < 8u; i++) {
            uint m = rows_m[i];
            if (m >= p.m) { continue; }
            for (uint j = 0u; j < 2u; j++) {
                uint nc = n0 + j * 64u + 4u * tx;
                float4 v = cols[i][j];
                float vs[4] = {v.x, v.y, v.z, v.w};
                for (uint e = 0u; e < 4u; e++) {
                    uint n = nc + e;
                    if (n >= p.n) { continue; }
                    float o = vs[e];
                    if (p.has_bias != 0u) { o = o + bias[n]; }
                    y[p.y_off + m * p.n + n] = act(o, p.act);
                }
            }
        }
    }
}
