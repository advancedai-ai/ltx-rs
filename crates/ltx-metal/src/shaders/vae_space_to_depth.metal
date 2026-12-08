// mt_vae_space_to_depth: out[co, T', y', x'] = mean over j < group of
// s2d(x)[co·group + j] (+ add[...] when has_add); s2d channel ((ci·st + kt)·sh +
// kh)·sw + kw reads padded frame T'·st + kt (input frame clamp(· − front, 0,
// t − 1)), row y'·sh + kh, column x'·sw + kw. One thread per output element.
struct P { uint n; uint t; uint h; uint w; uint st; uint sh; uint sw; uint front;
           uint group; uint has_add; uint ot; uint oh; uint ow; };

kernel void main_(constant P& p [[buffer(0)]],
                  device const float* x [[buffer(1)]],
                  device const float* add [[buffer(2)]],
                  device float* out [[buffer(3)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    uint xo = i % p.ow;
    uint yo = (i / p.ow) % p.oh;
    uint to = (i / (p.ow * p.oh)) % p.ot;
    uint cc = i / (p.ow * p.oh * p.ot);
    float acc = 0.0f;
    for (uint j = 0u; j < p.group; j++) {
        uint ch = cc * p.group + j;
        uint kw = ch % p.sw;
        uint kh = (ch / p.sw) % p.sh;
        uint kt = (ch / (p.sw * p.sh)) % p.st;
        uint ci = ch / (p.sw * p.sh * p.st);
        int tpi = int(to * p.st + kt) - int(p.front);
        uint ti = uint(clamp(tpi, 0, int(p.t) - 1));
        acc = acc + x[((ci * p.t + ti) * p.h + yo * p.sh + kh) * p.w + xo * p.sw + kw];
    }
    float v = acc / float(p.group);
    if (p.has_add != 0u) { v = v + add[i]; }
    out[i] = v;
}
