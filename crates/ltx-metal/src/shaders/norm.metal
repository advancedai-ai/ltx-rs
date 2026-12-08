// mt_norm: row kernels, one 256-thread workgroup per row.
//   mode 0 rms_norm:          out = rms(x)·w ⊙ mod
//   mode 1 residual_rms_norm: h += gate(a); out = rms(h)·w ⊙ mod   (in place on h)
//   mode 2 layer_norm:        out = LN(x)·w + b                     (b read from `a`)
// gate_kind: 0 none, 1 vector gbuf[c], 2 table gbuf[(gidx[row]·gslots + gslot)·dim + c].
// mod: has_mod → y·(1 + mt[(midx[row]·mslots + mscale)·dim + c]) + mt[(…+ mshift)·dim + c].
struct P { uint rows; uint dim; uint mode; uint gate_kind; uint gslots; uint gslot; uint has_w; uint has_mod;
           uint mslots; uint mscale; uint mshift; uint has_b; float eps; uint _a; uint _b; uint _c; };

inline float block_sum(threadgroup float* red, float v, uint t) {
    red[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (t < s) { red[t] = red[t] + red[t + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

kernel void main_(constant P& p [[buffer(0)]],
                  device float* h [[buffer(1)]],
                  device const float* a [[buffer(2)]],
                  device const float* gbuf [[buffer(3)]],
                  device const uint* gidx [[buffer(4)]],
                  device const float* nw [[buffer(5)]],
                  device const float* mt [[buffer(6)]],
                  device const uint* midx [[buffer(7)]],
                  device float* out [[buffer(8)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    threadgroup float red[256];
    uint row = wg_index(wid, nwg);
    if (row >= p.rows) { return; }
    uint t = lid.x;
    uint base = row * p.dim;
    uint gbase = 0u;
    if (p.gate_kind == 2u) { gbase = (gidx[row] * p.gslots + p.gslot) * p.dim; }
    float s = 0.0f;
    float q = 0.0f;
    for (uint j = t; j < p.dim; j += 256u) {
        float v = h[base + j];
        if (p.mode == 1u) {
            float g = 1.0f;
            if (p.gate_kind == 1u) { g = gbuf[j]; }
            if (p.gate_kind == 2u) { g = gbuf[gbase + j]; }
            v = v + a[base + j] * g;
            h[base + j] = v;
        }
        s = s + v;
        q = q + v * v;
    }
    float mean = block_sum(red, s, t) / float(p.dim);
    float inv;
    float sub = 0.0f;
    if (p.mode == 2u) {
        float vv = 0.0f;
        for (uint j = t; j < p.dim; j += 256u) {
            float dv = h[base + j] - mean;
            vv = vv + dv * dv;
        }
        inv = rsqrt(block_sum(red, vv, t) / float(p.dim) + p.eps);
        sub = mean;
    } else {
        inv = rsqrt(block_sum(red, q, t) / float(p.dim) + p.eps);
    }
    uint sbase = 0u;
    uint hbase = 0u;
    if (p.has_mod != 0u) {
        uint e = midx[row] * p.mslots;
        sbase = (e + p.mscale) * p.dim;
        hbase = (e + p.mshift) * p.dim;
    }
    for (uint j = t; j < p.dim; j += 256u) {
        float o = (h[base + j] - sub) * inv;
        if (p.has_w != 0u) { o = o * nw[j]; }
        if (p.mode == 2u && p.has_b != 0u) { o = o + a[j]; }
        if (p.has_mod != 0u) { o = o * (1.0f + mt[sbase + j]) + mt[hbase + j]; }
        out[base + j] = o;
    }
    if (p.rows == 0xfffffffeu) { out[0] = gbuf[0] + float(gidx[0]) + mt[0] + float(midx[0]) + a[0] + nw[0]; }
}
