// fw_tone_map: in place, x[i] ← x[i] · (1 − 0.8·s·σ(4·s·(|x[i]| − 1))) for
// i < n, s = 0.75 · compression (the latent-upsample pipeline's
// `tone_map_latents`). One thread per element over a (x, y) grid of
// 256-thread workgroups.
struct P { n: u32, s: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    let s = bitcast<f32>(p.s);
    let v = x[i];
    let sig = 1.0 / (1.0 + exp(-(4.0 * s * (abs(v) - 1.0))));
    x[i] = v * (1.0 - 0.8 * s * sig);
}
