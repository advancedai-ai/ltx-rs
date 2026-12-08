// mt_nv_act: the activation side of NVFP4 W4A4 (ltx_core::quant::Nvfp4::
// round_rows). One thread per 16-column block: round to bf16, take the block
// maximum, its E4M3 scale `e4m3(amax_b / 6 · encode)` with encode = 2688 /
// amax (the tensor maximum in amax[0], from nv_amax.metal), each value's E2M1
// code `e2m1(v · (encode / scale))`, and write the decoded value
// `e2m1 · scale · decode`. Twin of the CPU reference and the CUDA fw_nv_act.
struct P { uint blocks; uint x_off; uint _a; uint _b; };

// a / b correctly rounded (round to nearest even), like Rust's `/` and CUDA's
// __fdiv_rn. MSL's `/` on Apple Silicon is correctly rounded, but the long
// division below is the exact twin of the WGSL kernel (one ulp flips an
// E2M1 code at a rounding boundary). Long division of the 24-bit
// significands for positive normal operands with a normal quotient; anything
// else (zero, subnormal, inf, NaN) falls back to `/`.
inline float div_rn(float a, float b) {
    uint ua = as_type<uint>(a);
    uint ub = as_type<uint>(b);
    int ea = int(ua >> 23u);
    int eb = int(ub >> 23u);
    if (ea == 0 || eb == 0 || ea >= 255 || eb >= 255) { return a / b; }
    uint mb = (ub & 0x7FFFFFu) | 0x800000u;
    uint r = (ua & 0x7FFFFFu) | 0x800000u;
    int e = ea - eb + 127;
    if (r < mb) { r = r << 1u; e = e - 1; }
    // 25 quotient bits (24 + a guard bit), the remainder as the sticky bit.
    uint q = 0u;
    for (uint i = 0u; i < 25u; i++) {
        q = q << 1u;
        if (r >= mb) { r = r - mb; q = q | 1u; }
        r = r << 1u;
    }
    uint guard = q & 1u;
    q = q >> 1u;
    if (guard == 1u && (r != 0u || (q & 1u) == 1u)) { q = q + 1u; }
    if (q == 0x1000000u) { q = 0x800000u; e = e + 1; }
    if (e <= 0 || e >= 255) { return a / b; }
    return as_type<float>((uint(e) << 23u) | (q & 0x7FFFFFu));
}

// E2M1 value of v: round to nearest even, saturate at ±6 (cvt.rn.satfinite.e2m1x2).
inline float e2m1_value(float v) {
    float a = fabs(v);
    float q = 6.0f;
    if (a != a || a <= 0.25f) { q = 0.0f; }
    else if (a < 0.75f) { q = 0.5f; }
    else if (a <= 1.25f) { q = 1.0f; }
    else if (a < 1.75f) { q = 1.5f; }
    else if (a <= 2.5f) { q = 2.0f; }
    else if (a < 3.5f) { q = 3.0f; }
    else if (a <= 5.0f) { q = 4.0f; }
    if (v < 0.0f) { q = -q; }
    return q;
}

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device const float* amax [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint blk = wg_index(wid, nwg) * 256u + lid.x;
    if (blk >= p.blocks) { return; }
    uint base = blk * 16u;
    float t_max = amax[0];
    float enc = 0.0f;
    float dec = 0.0f;
    if (t_max > 0.0f && t_max < 3.4e38f) { enc = div_rn(2688.0f, t_max); dec = div_rn(t_max, 2688.0f); }
    float bmax = 0.0f;
    for (uint j = 0u; j < 16u; j++) {
        float v = fabs(bf16_round(x[p.x_off + base + j]));
        if (v > bmax || v != v) { bmax = v; }
    }
    float sf = e4m3_decode(e4m3_sat(div_rn(bmax, 6.0f) * enc));
    float t = 0.0f;
    if (sf > 0.0f) { t = div_rn(enc, sf); }
    for (uint j = 0u; j < 16u; j++) {
        float v = bf16_round(x[p.x_off + base + j]);
        float q = 0.0f;
        if (sf > 0.0f) { q = e2m1_value(v * t); }
        out[base + j] = q * sf * dec;
    }
}
