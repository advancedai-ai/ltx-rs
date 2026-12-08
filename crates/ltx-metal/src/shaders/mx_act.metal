// mt_mx_act: the activation side of MXFP8 W8A8 (ltx_core::quant::Mxfp8::round_rows).
// One thread per 32-column block: round the block to bf16 (what the device
// stores), take the block maximum, pick the E8M0 scale that keeps it within
// 448, quantize each value to E4M3 (round to nearest even, saturate) and
// write the decoded value. Bit-exact twin of the CPU reference and the CUDA
// `fw_mx_act_round` / `fw_mx_quant`.
struct P { uint blocks; uint x_off; uint _a; uint _b; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint blk = wg_index(wid, nwg) * 256u + lid.x;
    if (blk >= p.blocks) { return; }
    uint base = blk * 32u;
    float amax = 0.0f;
    for (uint j = 0u; j < 32u; j++) {
        float v = fabs(bf16_round(x[p.x_off + base + j]));
        if (v > amax || v != v) { amax = v; }
    }
    // E8M0 from the block max: the smallest power of two with amax · 2^-e ≤ 448.
    int bits = as_type<int>(amax);
    int e0 = ((bits >> 23) & 0xFF) - 135;
    float threshold = as_type<float>(uint((e0 + 135) << 23) | 0x600000u);
    int e = e0;
    if (amax > threshold) { e = e + 1; }
    e = max(e, -127);
    float inv = as_type<float>(uint((127 - e) << 23));
    float scale = as_type<float>(uint((e + 127) << 23));
    for (uint j = 0u; j < 32u; j++) {
        float v = bf16_round(x[p.x_off + base + j]);
        out[base + j] = e4m3_decode(e4m3_sat(v * inv)) * scale;
    }
}
