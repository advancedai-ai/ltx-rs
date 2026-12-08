// mt_elementwise: one thread per output element, 256 per group.
//   op 0  gate_residual none:   x += y
//   op 1  gate_residual vector: x += y · aux[i % dim]
//   op 2  gate_residual table:  x += y · aux[(ui[row]·slots + slot)·dim + c]
//   op 3  flow euler:           x[off+i] += (f0 − f1) · y[xoff+i]
//   op 4  flow renoise:         x0 = x + f0·y; x = (1 − f1)·x0 + f1·aux[off+i]
//   op 5  flow terminal:        x[off+i] += f0 · y[xoff+i]
//   op 6  tanh_clamp:           x = tanh(x / f0) · f0
//   op 7  clamp:                x = clamp(x, f0, f1)
//   op 8  axpby:                x[off+i] = f0·x[off+i] + f1·y[xoff+i]
//   op 9  axpby (self):         x[off+i] = f0·x[off+i] + f1·x[xoff+i]
//   op 10 channel_affine:       x[c, i] = y[c, i]·aux[c] + (has_z ? z[c] : 0)
//   op 11 patchify:             x[row + off, f] = y[latent]
//   op 12 unpatchify:           x[latent] = y[(off + row)·stride + col + f]
//   op 13 swiglu:               x[r, j] = y[r, j] · silu(y[r, dim + j])
//   op 14 fill:                 x[off+i] = f0
//   op 15 replicate_pad1d:      x[c, i] = y[c, clamp(i − left, 0, len − 1)]
//   op 16 pixel_shuffle:        [frames, c·r², h, w] → [frames, c, h·r, w·r]
//   op 17 snake alpha:          x += sin²(α·x) / (α + 1e-9)        (α = aux[c])
//   op 18 snake alpha-beta:     x += sin²(e^α·x) / (e^β + 1e-9)    (α = aux[c], β = z[c])
//   op 19 trilinear resize:     x[c, t2, h2, w2] from y[c, t, h, w], align_corners=false
//   op 20 vsa gate add:         x[tok, h, c] += aux[(h·slot + ui[tok] / off)·dim + c] · y[(h·len + tok)·dim + c]
//                               (dense-plan VSA: dim = d, slots = heads, slot = nb, off = te, len = seq)
//   op 21 box gather:           x[packed] = y[grid]   (Backend::box_rows; i over heads·rows·dim,
//   op 22 box scatter:          x[grid] = y[packed]    grid t·h·w, box start pt,ph,pw, size t2,h2,w2,
//                               rows = slots, grid off / head = off / stride, packed off / head = xoff / len)
struct P { uint n; uint op; uint dim; uint slots; uint slot; uint off; uint xoff; uint c;
           uint t; uint h; uint w; uint pt; uint ph; uint pw; uint t2; uint h2; uint
           w2; uint left; uint len; uint r; uint frames; uint stride; uint col; uint has_z;
           float f0; float f1; float f2; float f3; };

inline float lerp_(float a, float b, float l) { return a + (b - a) * l; }

kernel void main_(constant P& p [[buffer(0)]],
                  device float* x [[buffer(1)]],
                  device const float* y [[buffer(2)]],
                  device const float* aux [[buffer(3)]],
                  device const float* z [[buffer(4)]],
                  device const uint* ui [[buffer(5)]],
                  uint3 lid [[thread_position_in_threadgroup]],
                  uint3 wid [[threadgroup_position_in_grid]],
                  uint3 nwg [[threadgroups_per_grid]]) {
    uint i = wg_index(wid, nwg) * 256u + lid.x;
    if (i >= p.n) { return; }
    switch (p.op) {
        case 0u: { x[i] = x[i] + y[i]; break; }
        case 1u: { x[i] = x[i] + y[i] * aux[i % p.dim]; break; }
        case 2u: {
            uint row = i / p.dim;
            x[i] = x[i] + y[i] * aux[(ui[row] * p.slots + p.slot) * p.dim + i % p.dim];
            break;
        }
        case 3u: { x[p.off + i] = x[p.off + i] + (p.f0 - p.f1) * y[p.xoff + i]; break; }
        case 4u: {
            float x0 = x[p.off + i] + p.f0 * y[p.xoff + i];
            x[p.off + i] = (1.0f - p.f1) * x0 + p.f1 * aux[p.off + i];
            break;
        }
        case 5u: { x[p.off + i] = x[p.off + i] + p.f0 * y[p.xoff + i]; break; }
        case 6u: { x[i] = tanh_safe(x[i] / p.f0) * p.f0; break; }
        case 7u: { x[i] = clamp(x[i], p.f0, p.f1); break; }
        case 8u: { x[p.off + i] = p.f0 * x[p.off + i] + p.f1 * y[p.xoff + i]; break; }
        case 9u: { x[p.off + i] = p.f0 * x[p.off + i] + p.f1 * x[p.xoff + i]; break; }
        case 10u: {
            uint cc = i / p.dim;
            float b = 0.0f;
            if (p.has_z != 0u) { b = z[cc]; }
            x[i] = y[i] * aux[cc] + b;
            break;
        }
        case 11u: {
            // i = row·F + f, f = ((c'·pt + kt)·ph + kh)·pw + kw
            uint f = p.c * p.pt * p.ph * p.pw;
            uint row = i / f;
            uint fi = i % f;
            uint kw = fi % p.pw;
            uint kh = (fi / p.pw) % p.ph;
            uint kt = (fi / (p.pw * p.ph)) % p.pt;
            uint cc = fi / (p.pw * p.ph * p.pt);
            uint gw = p.w / p.pw;
            uint gh = p.h / p.ph;
            uint wi = row % gw;
            uint hi = (row / gw) % gh;
            uint ti = row / (gw * gh);
            x[(p.off + row) * f + fi] = y[((cc * p.t + ti * p.pt + kt) * p.h + hi * p.ph + kh) * p.w + wi * p.pw + kw];
            break;
        }
        case 12u: {
            // i = ((c'·t + tt)·h + yy)·w + xx
            uint xx = i % p.w;
            uint yy = (i / p.w) % p.h;
            uint tt = (i / (p.w * p.h)) % p.t;
            uint cc = i / (p.w * p.h * p.t);
            uint gw = p.w / p.pw;
            uint gh = p.h / p.ph;
            uint row = ((tt / p.pt) * gh + yy / p.ph) * gw + xx / p.pw;
            uint f = ((cc * p.pt + tt % p.pt) * p.ph + yy % p.ph) * p.pw + xx % p.pw;
            x[i] = y[(p.off + row) * p.stride + p.col + f];
            break;
        }
        case 13u: {
            uint r = i / p.dim;
            uint j = i % p.dim;
            x[i] = y[r * 2u * p.dim + j] * silu(y[r * 2u * p.dim + p.dim + j]);
            break;
        }
        case 14u: { x[p.off + i] = p.f0; break; }
        case 15u: {
            uint ol = p.len + p.left + p.r;
            uint cc = i / ol;
            uint j = i % ol;
            int src = clamp(int(j) - int(p.left), 0, int(p.len) - 1);
            x[i] = y[cc * p.len + uint(src)];
            break;
        }
        case 16u: {
            uint oh = p.h * p.r;
            uint ow = p.w * p.r;
            uint xx = i % ow;
            uint yy = (i / ow) % oh;
            uint co = (i / (ow * oh)) % p.c;
            uint f = i / (ow * oh * p.c);
            uint ci = co * p.r * p.r + (yy % p.r) * p.r + (xx % p.r);
            x[i] = y[((f * p.c * p.r * p.r + ci) * p.h + yy / p.r) * p.w + xx / p.r];
            break;
        }
        case 17u: {
            uint cc = i / p.len;
            float al = aux[cc];
            float s = sin(al * x[i]);
            x[i] = x[i] + s * s / (al + 1e-9f);
            break;
        }
        case 18u: {
            uint cc = i / p.len;
            float al = exp(aux[cc]);
            float be = exp(z[cc]);
            float s = sin(al * x[i]);
            x[i] = x[i] + s * s / (be + 1e-9f);
            break;
        }
        case 20u: {
            uint c = i % p.dim;
            uint row = i / p.dim;
            uint h = row % p.slots;
            uint tok = row / p.slots;
            uint sl = ui[tok];
            if (sl != 0xffffffffu) {
                uint tile = sl / p.off;
                x[i] = x[i] + aux[(h * p.slot + tile) * p.dim + c] * y[(h * p.len + tok) * p.dim + c];
            }
            break;
        }
        default: {
            // trilinear: i over [c, t2, h2, w2]
            uint xo = i % p.w2;
            uint yo = (i / p.w2) % p.h2;
            uint to = (i / (p.w2 * p.h2)) % p.t2;
            uint cc = i / (p.w2 * p.h2 * p.t2);
            uint t0 = to; uint t1 = to; float lt = 0.0f;
            if (p.t != p.t2) {
                float src = max(float(p.t) / float(p.t2) * (float(to) + 0.5f) - 0.5f, 0.0f);
                t0 = min(uint(floor(src)), p.t - 1u); t1 = min(t0 + 1u, p.t - 1u); lt = src - float(t0);
            }
            uint y0 = yo; uint y1 = yo; float ly = 0.0f;
            if (p.h != p.h2) {
                float src = max(float(p.h) / float(p.h2) * (float(yo) + 0.5f) - 0.5f, 0.0f);
                y0 = min(uint(floor(src)), p.h - 1u); y1 = min(y0 + 1u, p.h - 1u); ly = src - float(y0);
            }
            uint x0 = xo; uint x1 = xo; float lx = 0.0f;
            if (p.w != p.w2) {
                float src = max(float(p.w) / float(p.w2) * (float(xo) + 0.5f) - 0.5f, 0.0f);
                x0 = min(uint(floor(src)), p.w - 1u); x1 = min(x0 + 1u, p.w - 1u); lx = src - float(x0);
            }
            uint b = cc * p.t;
            float c00 = lerp_(y[((b + t0) * p.h + y0) * p.w + x0], y[((b + t0) * p.h + y0) * p.w + x1], lx);
            float c01 = lerp_(y[((b + t0) * p.h + y1) * p.w + x0], y[((b + t0) * p.h + y1) * p.w + x1], lx);
            float c10 = lerp_(y[((b + t1) * p.h + y0) * p.w + x0], y[((b + t1) * p.h + y0) * p.w + x1], lx);
            float c11 = lerp_(y[((b + t1) * p.h + y1) * p.w + x0], y[((b + t1) * p.h + y1) * p.w + x1], lx);
            x[i] = lerp_(lerp_(c00, c01, ly), lerp_(c10, c11, ly), lt);
            break;
        }
    }
    if (p.op == 9999u) { x[0] = aux[0] + z[0] + float(ui[0]) + y[0]; }
}
