// mt_vae_depth_to_space: [c·st·sh·sw, t, h, w] → [c, t·st − drop, h·sh,
// w·sw]; output frame i is frame i + drop of the full t·st. One thread per
// output element.
struct P { uint n; uint t; uint h; uint w; uint st; uint sh; uint sw; uint drop;
           uint ot; uint oh; uint ow; uint _c; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    uint xo = i % p.ow;
    uint yo = (i / p.ow) % p.oh;
    uint tf = (i / (p.ow * p.oh)) % p.ot + p.drop;
    uint co = i / (p.ow * p.oh * p.ot);
    uint ci = ((co * p.st + tf % p.st) * p.sh + yo % p.sh) * p.sw + xo % p.sw;
    out[i] = x[((ci * p.t + tf / p.st) * p.h + yo / p.sh) * p.w + xo / p.sw];
}
