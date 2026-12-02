// fw_head_split_rope_heads: head_split without a norm and with a RoPE table
// per head (LTX's split RoPE): one 256-thread workgroup per token; columns
// [col_off, col_off + heads·hd) of row r → out [heads, rows_total, hd];
// rotate-half over the first `rot` channels of head h with cos/sin
// [rows_total, heads, rot/2]. Rows of this dispatch start at global row
// `row0` (the source may be bound as a row sub-range).
struct P { rows: u32, stride: u32, col_off: u32, heads: u32, hd: u32, rot: u32, row0: u32, rows_total: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> cs: array<f32>;
@group(0) @binding(3) var<storage, read> sn: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let r = wg_index(wid, nwg);
    if (r >= p.rows) { return; }
    let width = p.heads * p.hd;
    let base = r * p.stride + p.col_off;
    let g = r + p.row0;
    let half = p.rot / 2u;
    for (var j = lid.x; j < width; j = j + 256u) {
        let hh = j / p.hd;
        let c = j % p.hd;
        var x = src[base + j];
        if (c < p.rot) {
            var partner_c: u32;
            var ang: u32;
            if (c < half) { partner_c = c + half; ang = c; } else { partner_c = c - half; ang = c - half; }
            let y = src[base + hh * p.hd + partner_c];
            let t = (g * p.heads + hh) * half + ang;
            let co = cs[t];
            let si = sn[t];
            if (c < half) { x = x * co - y * si; } else { x = x * co + y * si; }
        }
        out[(hh * p.rows_total + g) * p.hd + c] = x;
    }
}
