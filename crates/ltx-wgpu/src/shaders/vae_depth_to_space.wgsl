// fw_depth_to_space3d (ltx vae): [c·st·sh·sw, t, h, w] → [c, t·st − drop, h·sh,
// w·sw]; output frame i is frame i + drop of the full t·st. One thread per
// output element.
struct P { n: u32, t: u32, h: u32, w: u32, st: u32, sh: u32, sw: u32, drop: u32,
           ot: u32, oh: u32, ow: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    let xo = i % p.ow;
    let yo = (i / p.ow) % p.oh;
    let tf = (i / (p.ow * p.oh)) % p.ot + p.drop;
    let co = i / (p.ow * p.oh * p.ot);
    let ci = ((co * p.st + tf % p.st) * p.sh + yo % p.sh) * p.sw + xo % p.sw;
    out[i] = x[((ci * p.t + tf / p.st) * p.h + yo / p.sh) * p.w + xo / p.sw];
}
