// mt_audio_spec: ltx audio spectral helpers, one thread per output element.
// mode 0 stft_magnitude: x is [groups, 2·nf, len] (real rows, then
//   imaginary), out[g, f, i] = sqrt(re² + im²) over n = groups·nf·len.
// mode 1 log_clamp: in place on out, out[i] = log(max(out[i], lo)).
struct P { uint mode; uint nf; uint len; uint n; float lo; uint _a; uint _b; uint _c; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    if (p.mode == 0u) {
        uint row = i / p.len;
        uint t = i % p.len;
        uint g = row / p.nf;
        uint f = row % p.nf;
        float re = x[(g * 2u * p.nf + f) * p.len + t];
        float im = x[(g * 2u * p.nf + p.nf + f) * p.len + t];
        out[i] = sqrt(fma(re, re, im * im));
    } else {
        out[i] = log(max(out[i], p.lo)) + 0.0f * x[0];
    }
}
