// fw_add_act: in place, x[i] = act(x[i] + r[i]) for i < n (the latent
// upsampler's ResBlock tail). One thread per element over a (x, y) grid of
// 256-thread workgroups.
struct P { n: u32, act: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> r: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    x[i] = act(x[i] + r[i], p.act);
}
