// mt_flash3: flash attention with the contract of flash.wgsl (same uniform
// block, bindings and modes). One workgroup = 64 query rows of one head, 256
// threads; per key chunk of 64:
//   S = Q·Kᵀ   each thread owns rows 4·ty .. 4·ty+3, cols 4·tx .. 4·tx+3, and
//              reads Q and K out of shared memory as float4 (two loads per 16
//              FMAs);
//   softmax    online, base 2, four threads per row (16 scores each), maxima
//              and sums combined through shared memory: all 256 threads work;
//   O += P·V   rows 4·ty .. 4·ty+3, cols 4·tx .. and 64 + 4·tx .. as float4.
// No dynamically indexed vectors (loads, S stores and outputs are unrolled).
// d ≤ 128, d % 16 == 0.
//
// mode 0 dense: query rows wid.x·64 + r, key chunks of consecutive rows,
//               GQA (KV head h / group), optional causal mask j > i + sk − sq.
// mode 1 VSA:   query tile wid.x / sub, sub-chunk wid.x % sub of a tile of
//               `tile` slots (via `slot`); key chunks walk the tile's selected
//               list sel[(h·nb + qt)·(nb + 1)] = count, then tile ids, each
//               tile as `sub` chunks of 64 slots. With has_gate:
//               out += coarse[h][qt] · gate[h][token].
// pv8 (ltx_core::vsa::attention_pv8_reference's P·V half): v holds the
// unitless E4M3 codes of V − vmean, the running row maximum is rounded up
// to an integer, P = exp2(s − ⌈m⌉ + 6) is rounded to E4M3 for the product
// and summed exactly, and the epilogue applies vscale[kv head] / l and adds
// vmean back before the gate term.
struct P { uint heads; uint group; uint sq; uint sk; uint d; float scale_log2; uint mode; uint causal;
           uint nb; uint tile; uint sub; uint has_gate; uint pv8; uint _p1; uint _p2; uint _p3; };

constant uint PAD = 0xffffffffu;
constant uint SS = 65u;   // padded row stride of the S/P tile

inline void put_out(constant P& p, device float* out,
                    device const float* vscale, device const float* vmean,
                    device const float* coarse, device const float* gate,
                    threadgroup uint* qrows, threadgroup float* rowl,
                    uint r, uint col, float val, uint h, uint kh, uint qt) {
    uint tok = qrows[r];
    if (tok == PAD || col >= p.d) { return; }
    float inv = 0.0f;
    if (rowl[r] > 0.0f) { inv = 1.0f / rowl[r]; }
    if (p.pv8 != 0u) { inv = inv * vscale[kh]; }
    float o = val * inv;
    if (p.pv8 != 0u) { o = o + vmean[kh * p.d + col]; }
    if (p.mode == 1u && p.has_gate != 0u) {
        o = o + coarse[(h * p.nb + qt) * p.d + col] * gate[(h * p.sq + tok) * p.d + col];
    }
    out[(tok * p.heads + h) * p.d + col] = o;
}

inline void put4(constant P& p, device float* out,
                 device const float* vscale, device const float* vmean,
                 device const float* coarse, device const float* gate,
                 threadgroup uint* qrows, threadgroup float* rowl,
                 uint r, uint c0, float4 o, uint h, uint kh, uint qt) {
    put_out(p, out, vscale, vmean, coarse, gate, qrows, rowl, r, c0, o.x, h, kh, qt);
    put_out(p, out, vscale, vmean, coarse, gate, qrows, rowl, r, c0 + 1u, o.y, h, kh, qt);
    put_out(p, out, vscale, vmean, coarse, gate, qrows, rowl, r, c0 + 2u, o.z, h, kh, qt);
    put_out(p, out, vscale, vmean, coarse, gate, qrows, rowl, r, c0 + 3u, o.w, h, kh, qt);
}

inline float sval(constant P& p, threadgroup uint* qrows, threadgroup uint* krows, uint r, uint c, float x) {
    uint ktok = krows[c];
    if (ktok == PAD) { return -1e30f; }
    uint qtok = qrows[r];
    if (p.causal != 0u && qtok != PAD && ktok > qtok + (p.sk - p.sq)) { return -1e30f; }
    return x * p.scale_log2;
}

inline void put_s(constant P& p, threadgroup float* ss, threadgroup uint* qrows, threadgroup uint* krows, uint r, uint c0, float4 s) {
    uint o = r * SS + c0;
    ss[o] = sval(p, qrows, krows, r, c0, s.x);
    ss[o + 1u] = sval(p, qrows, krows, r, c0 + 1u, s.y);
    ss[o + 2u] = sval(p, qrows, krows, r, c0 + 2u, s.z);
    ss[o + 3u] = sval(p, qrows, krows, r, c0 + 3u, s.w);
}

inline float qload(constant P& p, device const float* q, threadgroup uint* qrows, uint r, uint col, uint h) {
    uint tok = qrows[r];
    if (tok == PAD) { return 0.0f; }
    return q[(h * p.sq + tok) * p.d + col];
}

inline float kload(constant P& p, device const float* k, threadgroup uint* krows, uint r, uint col, uint kh) {
    uint tok = krows[r];
    if (tok == PAD) { return 0.0f; }
    return k[(kh * p.sk + tok) * p.d + col];
}

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* q [[buffer(1)]],
                  device const float* k [[buffer(2)]],
                  device const float* v [[buffer(3)]],
                  device float* out [[buffer(4)]],
                  device const uint* slot [[buffer(5)]],
                  device const uint* sel [[buffer(6)]],
                  device const float* coarse [[buffer(7)]],
                  device const float* gate [[buffer(8)]],
                  device const float* vmean [[buffer(9)]],
                  device const float* vscale [[buffer(10)]],
                  uint tid [[thread_index_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]]) {
    // Q|K panels: [16 d][64 rows / 4] each (256 + 256 float4), or a V panel
    // [16 keys][128 cols / 4] (512 float4).
    threadgroup float4 pan[512];
    threadgroup float ss[4160];      // 64 × 65
    threadgroup float redm[256];     // per-thread partial row max
    threadgroup float reds[256];     // per-thread partial row sum
    threadgroup float rowm[64];
    threadgroup float rowl[64];
    threadgroup float rowc[64];
    threadgroup uint qrows[64];     // token of each query row (PAD if none)
    threadgroup uint krows[64];     // token of each key row in this chunk
    threadgroup uint kany;
    uint tx = tid % 16u;
    uint ty = tid / 16u;
    uint h = wid.y;
    uint kh = h / p.group;
    uint d = p.d;
    uint r0 = 4u * ty;
    uint qt = wid.x;
    uint qsub = 0u;
    if (p.mode == 1u) { qt = wid.x / p.sub; qsub = wid.x % p.sub; }
    if (tid < 64u) {
        uint tok = PAD;
        if (p.mode == 0u) {
            uint r = qt * 64u + tid;
            if (r < p.sq) { tok = r; }
        } else {
            tok = slot[qt * p.tile + qsub * 64u + tid];
        }
        qrows[tid] = tok;
        rowm[tid] = -1e30f;
        rowl[tid] = 0.0f;
    }
    // O: rows r0 + i, cols 4·tx .. (a) and 64 + 4·tx .. (b).
    float4 o0a = float4(0.0f); float4 o0b = float4(0.0f);
    float4 o1a = float4(0.0f); float4 o1b = float4(0.0f);
    float4 o2a = float4(0.0f); float4 o2b = float4(0.0f);
    float4 o3a = float4(0.0f); float4 o3b = float4(0.0f);
    uint nchunks = (p.sk + 63u) / 64u;
    uint selbase = 0u;
    if (p.mode == 1u) {
        selbase = (h * p.nb + qt) * (p.nb + 1u);
        nchunks = sel[selbase] * p.sub;
    }
    // Softmax roles: row sr, columns 16·sp .. 16·sp + 15.
    uint sr = tid / 4u;
    uint sp = tid % 4u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < nchunks; c++) {
        if (tid < 64u) {
            uint tok = PAD;
            if (p.mode == 0u) {
                uint r = c * 64u + tid;
                if (r < p.sk) { tok = r; }
            } else {
                uint tile = sel[selbase + 1u + c / p.sub];
                tok = slot[tile * p.tile + (c % p.sub) * 64u + tid];
            }
            krows[tid] = tok;
        }
        if (tid == 0u) { kany = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u && krows[tid] != PAD) { kany = 1u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kany == 0u) { continue; }
        // S = Q·Kᵀ, d in panels of 16.
        float4 s0 = float4(0.0f);
        float4 s1 = float4(0.0f);
        float4 s2 = float4(0.0f);
        float4 s3 = float4(0.0f);
        for (uint d0 = 0u; d0 < d; d0 += 16u) {
            // Whole-float4 stores: thread = (rows 4·q4 .. 4·q4 + 3, d0 + kk),
            // kk fastest across lanes.
            {
                uint kk = tid % 16u;
                uint q4 = tid / 16u;
                uint r = 4u * q4;
                uint col = d0 + kk;
                pan[kk * 16u + q4] = float4(qload(p, q, qrows, r, col, h), qload(p, q, qrows, r + 1u, col, h), qload(p, q, qrows, r + 2u, col, h), qload(p, q, qrows, r + 3u, col, h));
                pan[256u + kk * 16u + q4] = float4(kload(p, k, krows, r, col, kh), kload(p, k, krows, r + 1u, col, kh), kload(p, k, krows, r + 2u, col, kh), kload(p, k, krows, r + 3u, col, kh));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 16u; kk++) {
                float4 a = pan[kk * 16u + ty];
                float4 b = pan[256u + kk * 16u + tx];
                s0 = fma(float4(a.x), b, s0);
                s1 = fma(float4(a.y), b, s1);
                s2 = fma(float4(a.z), b, s2);
                s3 = fma(float4(a.w), b, s3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        put_s(p, ss, qrows, krows, r0, 4u * tx, s0);
        put_s(p, ss, qrows, krows, r0 + 1u, 4u * tx, s1);
        put_s(p, ss, qrows, krows, r0 + 2u, 4u * tx, s2);
        put_s(p, ss, qrows, krows, r0 + 3u, 4u * tx, s3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Online softmax, four threads per row.
        uint base = sr * SS + 16u * sp;
        float pm = -1e30f;
        for (uint j = 0u; j < 16u; j++) { pm = max(pm, ss[base + j]); }
        redm[tid] = pm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float old = rowm[sr];
        uint g = sr * 4u;
        float mx = max(max(max(old, redm[g]), max(redm[g + 1u], redm[g + 2u])), redm[g + 3u]);
        if (p.pv8 != 0u && mx > -1e29f) { mx = ceil(mx); }
        float ps = 0.0f;
        for (uint j = 0u; j < 16u; j++) {
            float s = ss[base + j];
            float e = 0.0f;
            if (s > -1e29f) {
                if (p.pv8 != 0u) {
                    float pr = exp2(s - mx + 6.0f);
                    ps = ps + pr;
                    e = e4m3_decode(e4m3_sat(pr));
                } else {
                    e = exp2(s - mx);
                    ps = ps + e;
                }
            }
            ss[base + j] = e;
        }
        reds[tid] = ps;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sp == 0u) {
            float corr = exp2(old - mx);
            rowl[sr] = rowl[sr] * corr + reds[g] + reds[g + 1u] + reds[g + 2u] + reds[g + 3u];
            rowm[sr] = mx;
            rowc[sr] = corr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float c0 = rowc[r0]; float c1 = rowc[r0 + 1u]; float c2 = rowc[r0 + 2u]; float c3 = rowc[r0 + 3u];
        o0a = o0a * c0; o0b = o0b * c0;
        o1a = o1a * c1; o1b = o1b * c1;
        o2a = o2a * c2; o2b = o2b * c2;
        o3a = o3a * c3; o3b = o3b * c3;
        // O += P·V, keys in panels of 16.
        for (uint k0 = 0u; k0 < 64u; k0 += 16u) {
            for (uint t = 0u; t < 2u; t++) {
                uint e = tid + t * 256u;
                uint kk = e / 32u;
                uint cq = e % 32u;            // columns 4·cq .. 4·cq + 3
                uint ktok = krows[k0 + kk];
                float4 vv = float4(0.0f);
                if (ktok != PAD && 4u * cq < d) {
                    uint b = (kh * p.sk + ktok) * d + 4u * cq;
                    vv = float4(v[b], v[b + 1u], v[b + 2u], v[b + 3u]);
                }
                pan[kk * 32u + cq] = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 16u; kk++) {
                // Columns ≥ d hold zeros; they only feed O columns that are
                // never stored.
                float4 va = pan[kk * 32u + tx];
                float4 vb = pan[kk * 32u + 16u + tx];
                uint pc = k0 + kk;
                float4 p0 = float4(ss[r0 * SS + pc]);
                float4 p1 = float4(ss[(r0 + 1u) * SS + pc]);
                float4 p2 = float4(ss[(r0 + 2u) * SS + pc]);
                float4 p3 = float4(ss[(r0 + 3u) * SS + pc]);
                o0a = fma(p0, va, o0a); o0b = fma(p0, vb, o0b);
                o1a = fma(p1, va, o1a); o1b = fma(p1, vb, o1b);
                o2a = fma(p2, va, o2a); o2b = fma(p2, vb, o2b);
                o3a = fma(p3, va, o3a); o3b = fma(p3, vb, o3b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    uint ca = 4u * tx;
    uint cb = 64u + 4u * tx;
    put4(p, out, vscale, vmean, coarse, gate, qrows, rowl, r0, ca, o0a, h, kh, qt);      put4(p, out, vscale, vmean, coarse, gate, qrows, rowl, r0, cb, o0b, h, kh, qt);
    put4(p, out, vscale, vmean, coarse, gate, qrows, rowl, r0 + 1u, ca, o1a, h, kh, qt); put4(p, out, vscale, vmean, coarse, gate, qrows, rowl, r0 + 1u, cb, o1b, h, kh, qt);
    put4(p, out, vscale, vmean, coarse, gate, qrows, rowl, r0 + 2u, ca, o2a, h, kh, qt); put4(p, out, vscale, vmean, coarse, gate, qrows, rowl, r0 + 2u, cb, o2b, h, kh, qt);
    put4(p, out, vscale, vmean, coarse, gate, qrows, rowl, r0 + 3u, ca, o3a, h, kh, qt); put4(p, out, vscale, vmean, coarse, gate, qrows, rowl, r0 + 3u, cb, o3b, h, kh, qt);
    if (p.heads == 0xfffffffeu) { out[0] = coarse[0] + gate[0] + float(sel[0]) + float(slot[0]) + vmean[0] + vscale[0]; }
}
