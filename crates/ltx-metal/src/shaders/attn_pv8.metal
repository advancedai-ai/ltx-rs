// The 8-bit attention oracle (ltx_core::vsa::attention_pv8_reference) as a
// plain two-pass kernel: one invocation per (query row, head). q8 / k8 are
// the INT8-rounded copies (attn_qk8.metal modes 1 / 2), v8 the unitless E4M3
// codes of V − mean (modes 3 / 4) with mean [kvh][d] and vscale [kvh]. Scores
// in log2 units, the row maximum rounded up to an integer, p = exp2(s − ⌈m⌉
// + 6) rounded to E4M3 for the product and exact for the denominator,
// o = Σ p₈ v₈ · vscale / Σ p + mean. An emulation path: the CUDA kernel
// runs int8 / fp8 tensor cores on the same codes.
struct P { uint heads; uint kvh; uint sq; uint sk; uint d; uint causal; float scale; uint _b; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* q8 [[buffer(1)]],
                  device const float* k8 [[buffer(2)]],
                  device const float* v8 [[buffer(3)]],
                  device const float* vmean [[buffer(4)]],
                  device const float* vscale [[buffer(5)]],
                  device float* out [[buffer(6)]],
                  uint3 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    uint h = gid.y;
    if (i >= p.sq) { return; }
    uint kh = h / (p.heads / p.kvh);
    uint limit = p.sk;
    if (p.causal != 0u) { limit = min(p.sk, i + 1u + p.sk - p.sq); }
    float sl2 = p.scale * 1.4426950408889634f;
    uint qb = (h * p.sq + i) * p.d;
    float m = -1e30f;
    for (uint j = 0u; j < limit; j++) {
        float s = 0.0f;
        uint kb = (kh * p.sk + j) * p.d;
        for (uint c = 0u; c < p.d; c++) { s = s + q8[qb + c] * k8[kb + c]; }
        m = max(m, s * sl2);
    }
    float mi = ceil(m);
    float acc[128];
    for (uint c = 0u; c < p.d; c++) { acc[c] = 0.0f; }
    float l = 0.0f;
    for (uint j = 0u; j < limit; j++) {
        float s = 0.0f;
        uint kb = (kh * p.sk + j) * p.d;
        for (uint c = 0u; c < p.d; c++) { s = s + q8[qb + c] * k8[kb + c]; }
        float pr = exp2(s * sl2 - mi + 6.0f);
        l = l + pr;
        float p8 = e4m3_decode(e4m3_sat(pr));
        for (uint c = 0u; c < p.d; c++) { acc[c] = acc[c] + p8 * v8[kb + c]; }
    }
    float inv = 0.0f;
    if (l > 0.0f) { inv = vscale[kh] / l; }
    uint ob = (i * p.heads + h) * p.d;
    for (uint c = 0u; c < p.d; c++) { out[ob + c] = acc[c] * inv + vmean[kh * p.d + c]; }
}
