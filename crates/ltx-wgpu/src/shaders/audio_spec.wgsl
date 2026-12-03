// ltx audio spectral helpers, one thread per output element.
// mode 0 fw_stft_magnitude: x is [groups, 2·nf, len] (real rows, then
//   imaginary), out[g, f, i] = sqrt(re² + im²) over n = groups·nf·len.
// mode 1 fw_log_clamp: in place on out, out[i] = log(max(out[i], lo)).
struct P { mode: u32, nf: u32, len: u32, n: u32, lo: f32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    if (p.mode == 0u) {
        let row = i / p.len;
        let t = i % p.len;
        let g = row / p.nf;
        let f = row % p.nf;
        let re = x[(g * 2u * p.nf + f) * p.len + t];
        let im = x[(g * 2u * p.nf + p.nf + f) * p.len + t];
        out[i] = sqrt(fma(re, re, im * im));
    } else {
        out[i] = log(max(out[i], p.lo)) + 0.0 * x[0];
    }
}
