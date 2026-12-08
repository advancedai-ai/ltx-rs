// Shared by every Metal kernel. `{W_TYPE}` / `{W_LOAD}` are filled per weight
// storage by `shaders.rs`, exactly as the WGSL `{W_TYPE}` / `{W_LOAD}` are:
// f16 pairs packed in uint (`as_type<half2>`, no half math needed), int8 /
// 4-bit codes with per-group scales, or plain f32. The scales buffer is
// always bound (index 5 in the GEMM / conv weight kernels); the f16 / f32
// loaders ignore it.
#include <metal_stdlib>
using namespace metal;

inline float tanh_safe(float u) {
    // tanh via exp, clamped: WGSL tanh overflows to NaN on some drivers.
    float e = exp(-2.0f * fabs(u));
    return sign(u) * (1.0f - e) / (1.0f + e);
}
inline float gelu_tanh(float x) {
    float c = 0.7978845608f;
    return 0.5f * x * (1.0f + tanh_safe(c * (x + 0.044715f * x * x * x)));
}
// erf, Abramowitz–Stegun 7.1.26 (|error| < 1.5e-7).
inline float erf_approx(float x) {
    float s = sign(x);
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}
inline float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erf_approx(x * 0.70710678118f));
}
inline float silu(float x) {
    return x / (1.0f + exp(-x));
}
// Epilogue activation codes: 0 none, 1 gelu_tanh, 2 gelu_erf, 3 silu.
inline float act(float v, uint a) {
    if (a == 1u) { return gelu_tanh(v); }
    if (a == 2u) { return gelu_erf(v); }
    if (a == 3u) { return silu(v); }
    return v;
}
// Linear workgroup index of a (possibly 2-D folded) dispatch.
inline uint wg_index(uint3 wid, uint3 nwg) {
    return wid.x + wid.y * nwg.x;
}
// bf16 round-to-nearest-even, as the CPU reference and the WGSL kernels.
inline float bf16_round(float v) {
    uint u = as_type<uint>(v);
    uint lsb = (u >> 16u) & 1u;
    u = u + 0x7FFFu + lsb;
    return as_type<float>(u & 0xFFFF0000u);
}
// E4M3 code of v (cvt.rn.satfinite) and back, as mx_act.wgsl.
inline uint e4m3_sat(float x) {
    uint u = as_type<uint>(x);
    uint sign = (u >> 24u) & 0x80u;
    uint a = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u) { return sign | 0x7Fu; }
    if (a >= 0x43E00000u) { return sign | 0x7Eu; }
    if (a < 0x3C800000u) {
        uint m = uint(rint(as_type<float>(a) * 512.0f));
        return sign | m;
    }
    int e = int(a >> 23u) - 127;
    uint m = (a >> 20u) & 7u;
    uint rem = a & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u) == 1u)) {
        m = m + 1u;
        if (m == 8u) { m = 0u; e = e + 1; }
    }
    return sign | (uint(e + 7) << 3u) | m;
}
inline float e4m3_decode(uint b) {
    float sign = 1.0f;
    if ((b & 0x80u) != 0u) { sign = -1.0f; }
    int e = int((b >> 3u) & 0xFu);
    float m = float(b & 7u);
    if (e == 0) { return sign * m * (1.0f / 512.0f); }
    return sign * (1.0f + m / 8.0f) * as_type<float>(uint(e - 7 + 127) << 23u);
}
