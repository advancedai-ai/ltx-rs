// mt_vsa_pool: tile means. One workgroup per (tile, head); thread c < d
// averages column c of q, k, v over the tile's real tokens (slot stride
// `tile`, `bsz` real rows).
struct P { uint heads; uint seq; uint d; uint nb; uint tile; uint _a; uint _b; uint _c; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* q [[buffer(1)]],
                  device const float* k [[buffer(2)]],
                  device const float* v [[buffer(3)]],
                  device const uint* slot [[buffer(4)]],
                  device const uint* bsz [[buffer(5)]],
                  device float* pooled [[buffer(6)]],   // [3][heads][nb][d]
                  uint tid [[thread_index_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]]) {
    uint c = tid;
    uint t = wid.x;
    uint h = wid.y;
    if (c >= p.d) { return; }
    uint n = bsz[t];
    float sq = 0.0f;
    float sk = 0.0f;
    float sv = 0.0f;
    for (uint i = 0u; i < n; i++) {
        uint idx = (h * p.seq + slot[t * p.tile + i]) * p.d + c;
        sq = sq + q[idx];
        sk = sk + k[idx];
        sv = sv + v[idx];
    }
    float inv = 1.0f / float(max(n, 1u));
    uint o = (h * p.nb + t) * p.d + c;
    uint plane = p.heads * p.nb * p.d;
    pooled[o] = sq * inv;
    pooled[plane + o] = sk * inv;
    pooled[2u * plane + o] = sv * inv;
}
