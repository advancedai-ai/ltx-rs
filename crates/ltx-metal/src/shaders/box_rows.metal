// mt_box_rows: gather (scatter = 0: grid -> packed) or scatter. One thread
// per element of the packed side, i over [window, head, box row, width];
// index arithmetic as BoxRows::index.
struct P { uint n; uint width; uint rows; uint heads; uint cx; uint gh; uint gw; uint t0;
           uint y0; uint x0; uint ny; uint nx; uint sy; uint sx; uint goff; uint ghead;
           uint grow; uint poff; uint pwin; uint phead; uint prow; uint scatter; uint _a; uint _b; };

kernel void main_(constant P& p [[buffer(0)]],
                  device float* g [[buffer(1)]],
                  device float* pk [[buffer(2)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    uint c = i % p.width;
    uint r = (i / p.width) % p.rows;
    uint h = (i / (p.width * p.rows)) % p.heads;
    uint win = i / (p.width * p.rows * p.heads);
    uint wy = win / p.cx;
    uint wx = win % p.cx;
    uint bx = r % p.nx;
    uint by = (r / p.nx) % p.ny;
    uint bt = r / (p.nx * p.ny);
    uint gr = ((p.t0 + bt) * p.gh + p.y0 + wy * p.sy + by) * p.gw + p.x0 + wx * p.sx + bx;
    uint gi = (p.goff + h * p.ghead + gr * p.grow) * p.width + c;
    uint pi = (p.poff + win * p.pwin + h * p.phead + r * p.prow) * p.width + c;
    if (p.scatter != 0u) { g[gi] = pk[pi]; } else { pk[pi] = g[gi]; }
}
