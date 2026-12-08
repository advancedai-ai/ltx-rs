// mt_head_split_rope_heads: head_split without a norm and with a RoPE table
// per head (LTX's split RoPE): one 256-thread workgroup per token; columns
// [col_off, col_off + heads·hd) of row r → out [heads, rows_total, hd];
// rotate-half over the first `rot` channels of head h with cos/sin
// [rows_total, heads, rot/2]. Rows of this dispatch start at global row
// `row0` (the source may be bound as a row sub-range).
struct P { uint rows; uint stride; uint col_off; uint heads; uint hd; uint rot; uint row0; uint rows_total; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* src [[buffer(1)]],
                  device const float* cs [[buffer(2)]],
                  device const float* sn [[buffer(3)]],
                  device float* out [[buffer(4)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint r = wg_index(wid, nwg);
    if (r >= p.rows) { return; }
    uint width = p.heads * p.hd;
    uint base = r * p.stride + p.col_off;
    uint g = r + p.row0;
    uint rot_half = p.rot / 2u;
    for (uint j = lid.x; j < width; j += 256u) {
        uint hh = j / p.hd;
        uint c = j % p.hd;
        float x = src[base + j];
        if (c < p.rot) {
            uint partner_c;
            uint ang;
            if (c < rot_half) { partner_c = c + rot_half; ang = c; } else { partner_c = c - rot_half; ang = c - rot_half; }
            float y = src[base + hh * p.hd + partner_c];
            uint t = (g * p.heads + hh) * rot_half + ang;
            float co = cs[t];
            float si = sn[t];
            if (c < rot_half) { x = x * co - y * si; } else { x = x * co + y * si; }
        }
        out[(hh * p.rows_total + g) * p.hd + c] = x;
    }
}
