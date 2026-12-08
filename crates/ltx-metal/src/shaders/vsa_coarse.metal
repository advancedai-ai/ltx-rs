// mt_vsa_coarse: one workgroup per (query tile, head).
//   scores over all key tiles (mean q · mean k · scale); softmax →
//   coarse[h][qt] = Σ p · mean v (the gated pooled branch); then the key-tile
//   selection written as sel[(h·nb + qt)·(nb + 1)] = count, tile ids after:
//   a prefix query tile keeps every tile; a video query keeps every prefix
//   tile and, per region (start, end, topk), the top-k by score, ties to the
//   lower index — the set of `ltx_core::vsa::select`.
struct P { uint heads; uint d; uint nb; uint nprefix; uint nregions; float scale; uint _b; uint _c; };

constant uint MAXNB = 4096u;

// Float → uint with the same order.
inline uint okey(float x) {
    uint b = as_type<uint>(x);
    return ((b & 0x80000000u) != 0u) ? ~b : (b | 0x80000000u);
}

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* pooled [[buffer(1)]],
                  device float* coarse [[buffer(2)]],
                  device uint* sel [[buffer(3)]],
                  device const uint* regions [[buffer(4)]],   // [nregions][4]: start, end, topk, _
                  uint tid [[thread_index_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]]) {
    threadgroup float sc[4096];
    threadgroup atomic_uint keep[128];   // bitmask over tiles
    threadgroup float red[256];
    threadgroup atomic_uint cnt;
    uint qt = wid.x;
    uint h = wid.y;
    uint plane = p.heads * p.nb * p.d;
    uint qb = (h * p.nb + qt) * p.d;
    if (tid < 128u) { atomic_store_explicit(&keep[tid], 0u, memory_order_relaxed); }
    float mx = -3.0e38f;
    for (uint kt = tid; kt < p.nb; kt += 256u) {
        uint kb = plane + (h * p.nb + kt) * p.d;
        float dot = 0.0f;
        for (uint c = 0u; c < p.d; c++) { dot = fma(pooled[qb + c], pooled[kb + c], dot); }
        float s = dot * p.scale;
        sc[kt] = s;
        mx = max(mx, s);
    }
    red[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
        if (tid < st) { red[tid] = max(red[tid], red[tid + st]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float m = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z = 0.0f;
    for (uint kt = tid; kt < p.nb; kt += 256u) { z = z + exp(sc[kt] - m); }
    red[tid] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
        if (tid < st) { red[tid] = red[tid] + red[tid + st]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float zt = red[0];
    if (tid < p.d) {
        float o = 0.0f;
        for (uint kt = 0u; kt < p.nb; kt++) {
            o = fma(exp(sc[kt] - m), pooled[2u * plane + (h * p.nb + kt) * p.d + tid], o);
        }
        coarse[qb + tid] = o / zt;
    }
    // Selection.
    if (qt < p.nprefix) {
        for (uint kt = tid; kt < p.nb; kt += 256u) { atomic_fetch_or_explicit(&keep[kt >> 5u], 1u << (kt & 31u), memory_order_relaxed); }
    } else {
        for (uint kt = tid; kt < p.nprefix; kt += 256u) { atomic_fetch_or_explicit(&keep[kt >> 5u], 1u << (kt & 31u), memory_order_relaxed); }
        for (uint r = 0u; r < p.nregions; r++) {
            uint start = regions[r * 4u];
            uint end = regions[r * 4u + 1u];
            uint topk = regions[r * 4u + 2u];
            if (topk >= end - start) {
                for (uint kt = start + tid; kt < end; kt += 256u) { atomic_fetch_or_explicit(&keep[kt >> 5u], 1u << (kt & 31u), memory_order_relaxed); }
                continue;
            }
            // Largest key T with count(key >= T) >= topk, bit by bit from the top.
            uint t = 0u;
            for (int bit = 31; bit >= 0; bit--) {
                uint cand = t | (1u << uint(bit));
                if (tid == 0u) { atomic_store_explicit(&cnt, 0u, memory_order_relaxed); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint local = 0u;
                for (uint kt = start + tid; kt < end; kt += 256u) { if (okey(sc[kt]) >= cand) { local = local + 1u; } }
                atomic_fetch_add_explicit(&cnt, local, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (atomic_load_explicit(&cnt, memory_order_relaxed) >= topk) { t = cand; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint kt = start + tid; kt < end; kt += 256u) { if (okey(sc[kt]) > t) { atomic_fetch_or_explicit(&keep[kt >> 5u], 1u << (kt & 31u), memory_order_relaxed); } }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint n = 0u;
                for (uint kt = start; kt < end; kt++) { if (okey(sc[kt]) > t) { n = n + 1u; } }
                for (uint kt = start; kt < end && n < topk; kt++) { if (okey(sc[kt]) == t) { atomic_fetch_or_explicit(&keep[kt >> 5u], 1u << (kt & 31u), memory_order_relaxed); n = n + 1u; } }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint base = (h * p.nb + qt) * (p.nb + 1u);
        uint n = 0u;
        for (uint kt = 0u; kt < p.nb; kt++) { if ((atomic_load_explicit(&keep[kt >> 5u], memory_order_relaxed) & (1u << (kt & 31u))) != 0u) { sel[base + 1u + n] = kt; n = n + 1u; } }
        sel[base] = n;
    }
}
