// fw_space_to_depth3d (ltx vae): out[co, T', y', x'] = mean over j < group of
// s2d(x)[co·group + j] (+ add[...] when has_add); s2d channel ((ci·st + kt)·sh +
// kh)·sw + kw reads padded frame T'·st + kt (input frame clamp(· − front, 0,
// t − 1)), row y'·sh + kh, column x'·sw + kw. One thread per output element.
struct P { n: u32, t: u32, h: u32, w: u32, st: u32, sh: u32, sw: u32, front: u32,
           group: u32, has_add: u32, ot: u32, oh: u32, ow: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> add: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    let xo = i % p.ow;
    let yo = (i / p.ow) % p.oh;
    let to = (i / (p.ow * p.oh)) % p.ot;
    let cc = i / (p.ow * p.oh * p.ot);
    var acc = 0.0;
    for (var j = 0u; j < p.group; j = j + 1u) {
        let ch = cc * p.group + j;
        let kw = ch % p.sw;
        let kh = (ch / p.sw) % p.sh;
        let kt = (ch / (p.sw * p.sh)) % p.st;
        let ci = ch / (p.sw * p.sh * p.st);
        let tpi = i32(to * p.st + kt) - i32(p.front);
        let ti = u32(clamp(tpi, 0, i32(p.t) - 1));
        acc = acc + x[((ci * p.t + ti) * p.h + yo * p.sh + kh) * p.w + xo * p.sw + kw];
    }
    var v = acc / f32(p.group);
    if (p.has_add != 0u) { v = v + add[i]; }
    out[i] = v;
}
