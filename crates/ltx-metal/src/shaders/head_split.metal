// mt_head_split: one 256-thread workgroup per token. Optional per-head RMS
// (over `hd` channels, optional weight[hd]), optional rotate-half RoPE over the
// first `rot` channels of every head (cos/sin [rows, rot/2]), scatter to
// [heads, rows_total, hd]. `rows` tokens of this dispatch start at global
// row `row0` (the source may be bound as a row sub-range: see
// Metal::head_split); cos/sin and the output are indexed by the global row.
struct P { uint rows; uint stride; uint col_off; uint heads; uint hd; uint has_norm; uint has_w; uint has_rope; uint rot; float eps; uint row0; uint rows_total; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* src [[buffer(1)]],
                  device const float* nw [[buffer(2)]],
                  device const float* cs [[buffer(3)]],
                  device const float* sn [[buffer(4)]],
                  device float* out [[buffer(5)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    threadgroup float inv[256];
    uint r = wg_index(wid, nwg);
    if (r >= p.rows) { return; }
    uint t = lid.x;
    uint width = p.heads * p.hd;
    uint base = r * p.stride + p.col_off;
    uint g = r + p.row0;
    if (p.has_norm != 0u) {
        // One thread per head sums its channels (heads ≤ 256).
        for (uint hh = t; hh < p.heads; hh += 256u) {
            float s = 0.0f;
            for (uint c = 0u; c < p.hd; c++) { float v = src[base + hh * p.hd + c]; s = s + v * v; }
            inv[hh] = rsqrt(s / float(p.hd) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rot_half = p.rot / 2u;
    for (uint j = t; j < width; j += 256u) {
        uint hh = j / p.hd;
        uint c = j % p.hd;
        float x = src[base + j];
        if (p.has_norm != 0u) {
            x = x * inv[hh];
            if (p.has_w != 0u) { x = x * nw[c]; }
        }
        if (p.has_rope != 0u && c < p.rot) {
            // rotate-half: channel c pairs with c + half (or c − half).
            uint partner_c;
            uint ang;
            if (c < rot_half) { partner_c = c + rot_half; ang = c; } else { partner_c = c - rot_half; ang = c - rot_half; }
            float y = src[base + hh * p.hd + partner_c];
            if (p.has_norm != 0u) {
                y = y * inv[hh];
                if (p.has_w != 0u) { y = y * nw[partner_c]; }
            }
            float co = cs[g * rot_half + ang];
            float si = sn[g * rot_half + ang];
            if (c < rot_half) { x = x * co - y * si; } else { x = x * co + y * si; }
        }
        out[(hh * p.rows_total + g) * p.hd + c] = x;
    }
    if (p.rows == 0xfffffffeu) { out[0] = nw[0] + cs[0] + sn[0]; }
}
