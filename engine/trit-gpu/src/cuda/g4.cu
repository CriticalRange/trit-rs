
// ------------------------------------------------------------------------------------------------------------
// Architecture-independent f32 primitives of a device-resident decoder (used by cuda_g4.rs).

// x (n x c) -> out (n x cp), zero padded. had = 1: online Hadamard x Hn on the way (trit::had::Had): R = 12 (Paley
// 12 x Sylvester m) or 1 (Sylvester m), m = c / R. grid (n, R), 256 threads. had = 0: R = 1, m = c (copy + pad).
extern "C" __global__ void g4_prep(const float* __restrict__ x, int c, int cp, int m, int R, int had,
                                   const float* __restrict__ ss, float* __restrict__ out) {
    __shared__ float s[8192];
    int t = blockIdx.x, ip = blockIdx.y, tid = threadIdx.x;
    const float* xt = x + (size_t)t * c;
    float* ot = out + (size_t)t * cp;
    if (ip == 0)
        for (int j = c + tid; j < cp; j += 256) ot[j] = 0.f;
    if (!had) {
        for (int j = tid; j < c; j += 256) ot[j] = xt[j];
        return;
    }
    for (int j = tid; j < m; j += 256) {
        float v = 0.f;
        if (R == 12) {
            for (int i = 0; i < 12; i++) v = H12[i * 12 + ip] > 0 ? v + xt[i * m + j] : v - xt[i * m + j];
        } else
            v = xt[j];
        s[j] = v;
    }
    __syncthreads();
    for (int h = 1; h < m; h <<= 1) {
        for (int k = tid; k < (m >> 1); k += 256) {
            int i = ((k & ~(h - 1)) << 1) | (k & (h - 1));
            float a = s[i], b = s[i + h];
            s[i] = a + b;
            s[i + h] = a - b;
        }
        __syncthreads();
    }
    for (int j = tid; j < m; j += 256) ot[ip * m + j] = s[j] * ss[ip * m + j];
}

__device__ __forceinline__ float block_rms(const float* x, int d, float eps, float* red) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += 256) ss += x[i] * x[i];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; i++) tot += red[i];
    return 1.f / sqrtf(tot / (float)d + eps);
}
// out = rmsnorm(in) * w per row (in == out allowed). grid rows, 256 threads.
extern "C" __global__ void g4_norm(const float* in, float* out, const float* __restrict__ w, int d, float eps) {
    __shared__ float red[8];
    const float* x = in + (size_t)blockIdx.x * d;
    float r = block_rms(x, d, eps, red);
    for (int i = threadIdx.x; i < d; i += 256) out[(size_t)blockIdx.x * d + i] = x[i] * r * w[i];
}
// x = (x + rmsnorm(o) * w) * scale per row. grid rows, 256 threads.
extern "C" __global__ void g4_norm_add(float* __restrict__ x, const float* __restrict__ o, const float* __restrict__ w,
                                       int d, float eps, float scale) {
    __shared__ float red[8];
    const float* ot = o + (size_t)blockIdx.x * d;
    float* xt = x + (size_t)blockIdx.x * d;
    float r = block_rms(ot, d, eps, red);
    for (int i = threadIdx.x; i < d; i += 256) xt[i] = (xt[i] + ot[i] * r * w[i]) * scale;
}
// per token and head: rmsnorm (w may be null) + optional NEOX rope (cs == null: none) of
// y[t * ystride + yoff + h * hd ..] into dst[t * dstride + h * hd ..] (f32, or fp16 when h16: the KV cache).
// grid (n, nh), hd threads (<= 1024).
__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("{ .reg .f16 t; cvt.rn.f16.f32 t, %1; mov.b16 %0, t; }" : "=h"(h) : "f"(f));
    return h;
}
// prow = first row of dst written (the cache position when the keys / values go straight into the cache)
__device__ __forceinline__ void head_norm_rows(const float* __restrict__ y, int ystride, int yoff, void* __restrict__ dst,
                                               int dstride, int hd, const float* __restrict__ w, float eps,
                                               const float* __restrict__ cs, const float* __restrict__ sn, int h16,
                                               size_t prow) {
    __shared__ float v[1024];
    __shared__ float red[32];
    int t = blockIdx.x, hh = blockIdx.y, i = threadIdx.x;
    float x = y[(size_t)t * ystride + yoff + hh * hd + i];
    float ss = warp_sum(x * x);
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int k = 0; k < (hd >> 5); k++) tot += red[k];
    float r = 1.f / sqrtf(tot / (float)hd + eps);
    v[i] = x * r * (w ? w[i] : 1.f);
    __syncthreads();
    float o = v[i];
    if (cs) {
        int half = hd >> 1;
        if (i < half)
            o = v[i] * cs[t * half + i] - v[i + half] * sn[t * half + i];
        else
            o = v[i] * cs[t * half + i - half] + v[i - half] * sn[t * half + i - half];
    }
    if (h16)
        ((u16*)dst)[(prow + t) * dstride + hh * hd + i] = f2h(o);
    else
        ((float*)dst)[(prow + t) * dstride + hh * hd + i] = o;
}
extern "C" __global__ void g4_head_norm(const float* __restrict__ y, int ystride, int yoff, void* __restrict__ dst,
                                        int dstride, int hd, const float* __restrict__ w, float eps,
                                        const float* __restrict__ cs, const float* __restrict__ sn, int h16) {
    head_norm_rows(y, ystride, yoff, dst, dstride, hd, w, eps, cs, sn, h16, 0);
}
// the same, writing at row pos[psel] of dst: the position comes from device memory (CUDA graph replay)
extern "C" __global__ void g4_head_norm_pos(const float* __restrict__ y, int ystride, int yoff, void* __restrict__ dst,
                                            int dstride, int hd, const float* __restrict__ w, float eps,
                                            const float* __restrict__ cs, const float* __restrict__ sn, int h16,
                                            const int* __restrict__ pos, int psel) {
    head_norm_rows(y, ystride, yoff, dst, dstride, hd, w, eps, cs, sn, h16, (size_t)pos[psel]);
}
// KV cache element loads: f32 (Qwen engine) or fp16 (gemma4 engine)
__device__ __forceinline__ float4 ld_kv4(const float* p) { return __ldg((const float4*)p); }
__device__ __forceinline__ float4 ld_kv4(const u16* p) {
    uint2 u = __ldg((const uint2*)p);
    return make_float4(h2f(u.x & 0xffff), h2f(u.x >> 16), h2f(u.y & 0xffff), h2f(u.y >> 16));
}
__device__ __forceinline__ float ld_kv1(const float* p) { return __ldg(p); }
__device__ __forceinline__ float ld_kv1(const u16* p) { return h2f(__ldg(p)); }
// causal attention, GQA, optional sliding window (0 = full), any context length: warps walk the keys once with a
// running softmax (max, sum and value accumulator are rescaled when the maximum grows), so no score buffer exists.
// Query t is at position qpos0 + t; k, v hold positions 0.. . A block is 8 warps: with split = 1 each warp is one
// query (token, head); with few queries (decode) `split` = 2, 4 or 8 warps take every split-th key of one query and
// their partial results are merged in shared memory. grid ceil(rows * nh * split / 8), 256 threads.
// NV = float4 per lane when hd = 128 NV (lane l owns dims 4l + 128j), 0 = any multiple of 32 (scalar loads, <= 512).
template <int NV, typename T>
__device__ __forceinline__ void attn_warp(const float* __restrict__ q, const T* __restrict__ kc,
                                          const T* __restrict__ vc, int nh, int nkv, int hd, int qpos0, int window,
                                          float scale, int rows, int split, float* __restrict__ out, float* shared) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int id = blockIdx.x * (8 / split) + warp / split, w = warp % split;
    const bool on = id < rows * nh;
    const int t = on ? id / nh : 0, h = on ? id % nh : 0;
    const int np = on ? qpos0 + t + 1 : 0;
    const int lo = window > 0 && np > window ? np - window : 0;
    const int kvh = h / (nh / nkv);
    const size_t qoff = (size_t)(t * nh + h) * hd;
    const int N = NV ? 4 * NV : 16;          // values held per lane
    const int nd = NV ? N : hd >> 5;
    float qv[N], acc[N];
    float mx = NEG_INF, sum = 0.f;
#pragma unroll
    for (int z = 0; z < N; z++) {
        int d = NV ? 4 * lane + 128 * (z >> 2) + (z & 3) : lane + 32 * z;
        qv[z] = (on && (NV || z < nd)) ? q[qoff + d] : 0.f;
        acc[z] = 0.f;
    }
    const int kvd = nkv * hd;
    for (int p = lo + w; p < np; p += split) {
        const size_t base = (size_t)p * kvd + kvh * hd;
        float a = 0.f;
        if (NV) {
#pragma unroll
            for (int j = 0; j < NV; j++) {
                float4 k4 = ld_kv4(kc + base + 128 * j + 4 * lane);
                a += qv[4 * j] * k4.x + qv[4 * j + 1] * k4.y + qv[4 * j + 2] * k4.z + qv[4 * j + 3] * k4.w;
            }
        } else
            for (int z = 0; z < nd; z++) a += qv[z] * ld_kv1(kc + base + lane + 32 * z);
        a = warp_sum(a) * scale;
        if (a > mx) {
            float f = expf(mx - a);
            sum *= f;
#pragma unroll
            for (int z = 0; z < N; z++) acc[z] *= f;
            mx = a;
        }
        float e = expf(a - mx);
        sum += e;
        if (NV) {
#pragma unroll
            for (int j = 0; j < NV; j++) {
                float4 v4 = ld_kv4(vc + base + 128 * j + 4 * lane);
                acc[4 * j] += e * v4.x;
                acc[4 * j + 1] += e * v4.y;
                acc[4 * j + 2] += e * v4.z;
                acc[4 * j + 3] += e * v4.w;
            }
        } else
            for (int z = 0; z < nd; z++) acc[z] += e * ld_kv1(vc + base + lane + 32 * z);
    }
    if (split > 1) {
        float* part = shared;  // [8 * 32 * N] partial sums, then the 8 maxima and 8 weight sums
        float* pm = shared + 8 * 32 * 16;
        float* ps = pm + 8;
#pragma unroll
        for (int z = 0; z < N; z++) part[(warp * 32 + lane) * N + z] = acc[z];
        if (lane == 0) {
            pm[warp] = mx;
            ps[warp] = sum;
        }
        __syncthreads();
        if (w != 0) return;
        mx = NEG_INF;
        for (int k = 0; k < split; k++) mx = fmaxf(mx, pm[warp + k]);
        sum = 0.f;
#pragma unroll
        for (int z = 0; z < N; z++) acc[z] = 0.f;
        for (int k = 0; k < split; k++) {
            float f = expf(pm[warp + k] - mx);  // an empty part has max -inf: weight 0
            sum += f * ps[warp + k];
#pragma unroll
            for (int z = 0; z < N; z++) acc[z] += f * part[((warp + k) * 32 + lane) * N + z];
        }
    }
    if (!on) return;
#pragma unroll
    for (int z = 0; z < N; z++) {
        int d = NV ? 4 * lane + 128 * (z >> 2) + (z & 3) : lane + 32 * z;
        if (NV || z < nd) out[qoff + d] = acc[z] / sum;
    }
}
// one buffer for all variants: static shared memory adds up over them, and with a separate array each (44 KB)
// only one block fits on a multiprocessor, which leaves this latency-bound loop 8 warps of work per SM
#define G4ATTN(name, T)                                                                                             \
    extern "C" __global__ void name(const float* __restrict__ q, const T* __restrict__ kc,                         \
                                    const T* __restrict__ vc, int nh, int nkv, int hd, int qpos0, int window,       \
                                    float scale, int rows, int split, float* __restrict__ out) {                    \
        __shared__ float sh[8 * 32 * 16 + 16];                                                                      \
        switch (hd) {                                                                                               \
            case 128: attn_warp<1>(q, kc, vc, nh, nkv, hd, qpos0, window, scale, rows, split, out, sh); break;      \
            case 256: attn_warp<2>(q, kc, vc, nh, nkv, hd, qpos0, window, scale, rows, split, out, sh); break;      \
            case 512: attn_warp<4>(q, kc, vc, nh, nkv, hd, qpos0, window, scale, rows, split, out, sh); break;      \
            default: attn_warp<0>(q, kc, vc, nh, nkv, hd, qpos0, window, scale, rows, split, out, sh);              \
        }                                                                                                           \
    }
G4ATTN(g4_attn, float)   // f32 cache (Qwen engine)
G4ATTN(g4_attn_h, u16)   // fp16 cache (gemma4 engine without Tensor Cores / other head sizes)

// Attention without Tensor Cores (any sm_61+), fp16 cache, f32 math; the same blocks, chunks and outputs as g4_fattn
// (16 query rows of one KV head per block, chunk partials merged by g4_fattn_comb, absolute tiles of 32 keys and chunks, at_chunk_start), so a
// token's result does not depend on the batch. Warp = 2 rows: every key and value read serves both, lane = 4
// dims per 128 for the products; the 32 partial dots of a tile are reduce-scattered across the lanes (31 shuffles
// per row instead of 5 per key), so lane = key for the softmax. No shared memory. grid (nkv * tiles, chunks), 256.
// key chunks (absolute positions): 64 keys up to position 1024 (short contexts: decode, one tile of rows, still
// spreads over several blocks), then 128 (long prompts: fewer partials). Same in cuda_g4.rs (at_chunk*).
__device__ __forceinline__ int at_chunk_start(int c) { return c < 16 ? c * 64 : 1024 + (c - 16) * 128; }
#define LOG2E 1.4426950408889634f
__device__ __forceinline__ float shfl_idx(float v, int src) {
    float r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(src));
    return r;
}
// SM = 1: K / V tiles converted to f32 once per block in shared memory (prompt batches); SM = 0: every warp reads
// them itself (decode: one tile of rows, fewer barriers). Both do the same arithmetic in the same order.
template <int D, int SM, int BKT>
__device__ __forceinline__ void attn_t(const float* __restrict__ q, const u16* __restrict__ kc,
                                       const u16* __restrict__ vc, int nh, int nkv, int qpos0, int window,
                                       float scale, int ntok, int tile0, int c0, int direct, float* __restrict__ out,
                                       float* __restrict__ po, float2* __restrict__ pml, float* __restrict__ kvs) {
    // softmax tile BK keys; SM: staged through shared memory (kvs, 32 KB: fits any sm_61+) HB keys at a time, as f32
    constexpr int R = 16, RW = 2, NV = D / 128, BK = BKT, HB = SM ? (8192 / D < BK ? 8192 / D : BK) : BK, NH = BK / HB;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int G = nh / nkv, kvh = blockIdx.x % nkv, tile = tile0 + blockIdx.x / nkv;
    const int kvd = nkv * D, rows_all = ntok * G, gr0 = tile * R;
    const int t_first = gr0 / G, t_last = min(ntok - 1, (gr0 + R - 1) / G);
    const int hi = qpos0 + t_last + 1;
    const int lo = window > 0 ? max(0, qpos0 + t_first + 1 - window) : 0;
    const int cs = at_chunk_start(c0 + blockIdx.y);
    const int kb0 = max(cs, lo & ~31), ke = min(at_chunk_start(c0 + blockIdx.y + 1), hi);
    const int Rg = gridDim.x / nkv * R, rl0 = (tile - tile0) * R;
    if (kb0 >= ke) {
        if (tid < R) pml[((size_t)blockIdx.y * nkv + kvh) * Rg + rl0 + tid] = make_float2(NEG_INF, 0.f);
        return;
    }
    int qp[RW], rlo[RW];
    float qv[RW][4 * NV], acc[RW][4 * NV], m[RW], l[RW];
    int wmin = 0x7fffffff, wmax = -1;  // key range of the warp's rows
#pragma unroll
    for (int i = 0; i < RW; i++) {
        const int g = gr0 + warp * RW + i;
        const bool on = g < rows_all;
        qp[i] = on ? qpos0 + g / G : -1;
        rlo[i] = window > 0 ? qp[i] + 1 - window : 0;
        if (on) {
            wmin = min(wmin, max(rlo[i], 0));
            wmax = max(wmax, qp[i]);
        }
        const float* qr = q + ((size_t)(on ? g / G : 0) * nh + kvh * G + (on ? g % G : 0)) * D;
#pragma unroll
        for (int j = 0; j < NV; j++) {
            float4 x = on ? *(const float4*)(qr + 128 * j + 4 * lane) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[i][4 * j] = x.x;
            qv[i][4 * j + 1] = x.y;
            qv[i][4 * j + 2] = x.z;
            qv[i][4 * j + 3] = x.w;
        }
#pragma unroll
        for (int z = 0; z < 4 * NV; z++) acc[i][z] = 0.f;
        m[i] = NEG_INF;
        l[i] = 0.f;
    }
    const float sl = scale * LOG2E;
    auto load = [&](const u16* src, int kb) {  // HB rows of the head into kvs, f32
        if (SM)
        for (int c = tid; c < HB * D / 4; c += 256) {
            const int k = c / (D / 4), d = (c % (D / 4)) * 4;
            *(float4*)(kvs + k * D + d) = ld_kv4(src + (size_t)min(kb + k, hi - 1) * kvd + (size_t)kvh * D + d);
        }
    };
    for (int kb = kb0; kb < ke; kb += BK) {
        const bool act = kb <= wmax && kb + BK > wmin;  // some key of the tile visible to this warp's rows
        float ep[RW];
        float part[RW][BK];
#pragma unroll
        for (int hb = 0; hb < NH; hb++) {
            load(kc, kb + hb * HB);
            if (SM) __syncthreads();
            if (act) {
#pragma unroll
                for (int k = hb * HB; k < (hb + 1) * HB; k++) {
#pragma unroll
                    for (int i = 0; i < RW; i++) part[i][k] = 0.f;
#pragma unroll
                    for (int j = 0; j < NV; j++) {
                        const float4 kf = SM ? *(const float4*)(kvs + (k - hb * HB) * D + 128 * j + 4 * lane) : ld_kv4(kc + (size_t)min(kb + k, hi - 1) * kvd + (size_t)kvh * D + 128 * j + 4 * lane);
#pragma unroll
                        for (int i = 0; i < RW; i++)
                            part[i][k] += qv[i][4 * j] * kf.x + qv[i][4 * j + 1] * kf.y + qv[i][4 * j + 2] * kf.z + qv[i][4 * j + 3] * kf.w;
                    }
                }
            }
            if (SM) __syncthreads();
        }
        if (act) {
#pragma unroll
            for (int i = 0; i < RW; i++) {
                // reduce-scatter: afterwards lane L holds the full dot of key L % BK
#pragma unroll
                for (int h = BK / 2; h >= 1; h >>= 1) {
                    const bool up = (lane & h) != 0;
#pragma unroll
                    for (int z = 0; z < h; z++) {
                        const float send = up ? part[i][z] : part[i][z + h], keep = up ? part[i][z + h] : part[i][z];
                        part[i][z] = keep + shfl_xor(send, h);
                    }
                }
                if (BK == 16) part[i][0] += shfl_xor(part[i][0], 16);  // the two half-warps' dims
                const int p = kb + (lane & (BK - 1));
                const bool ok = p >= rlo[i] && p <= qp[i];
                const float v = ok ? part[i][0] * sl : NEG_INF;
                const float mn = fmaxf(m[i], warp_max(v));
                const float a = mn == NEG_INF ? 1.f : exp2f(m[i] - mn);
                const float e = ok ? exp2f(v - mn) : 0.f;
                l[i] = l[i] * a + warp_sum(lane < BK ? e : 0.f);
                m[i] = mn;
                ep[i] = e;
#pragma unroll
                for (int z = 0; z < 4 * NV; z++) acc[i][z] *= a;
            }
        }
#pragma unroll
        for (int hb = 0; hb < NH; hb++) {
        load(vc, kb + hb * HB);
        if (SM) __syncthreads();
        if (act) {
#pragma unroll 4
            for (int k = hb * HB; k < (hb + 1) * HB; k++) {
                float pk[RW];
#pragma unroll
                for (int i = 0; i < RW; i++) pk[i] = shfl_idx(ep[i], k);
#pragma unroll
                for (int j = 0; j < NV; j++) {
                    const float4 vf = SM ? *(const float4*)(kvs + (k - hb * HB) * D + 128 * j + 4 * lane) : ld_kv4(vc + (size_t)min(kb + k, hi - 1) * kvd + (size_t)kvh * D + 128 * j + 4 * lane);
#pragma unroll
                    for (int i = 0; i < RW; i++) {
                        acc[i][4 * j] += pk[i] * vf.x;
                        acc[i][4 * j + 1] += pk[i] * vf.y;
                        acc[i][4 * j + 2] += pk[i] * vf.z;
                        acc[i][4 * j + 3] += pk[i] * vf.w;
                    }
                }
            }
        }
        if (SM) __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < RW; i++) {
        const int r = warp * RW + i, g = gr0 + r;
        if (g >= rows_all) continue;
        if (direct) {
            float* dst = out + ((size_t)(g / G) * nh + kvh * G + g % G) * D + 4 * lane;
#pragma unroll
            for (int j = 0; j < NV; j++)
                *(float4*)(dst + 128 * j) = make_float4(acc[i][4 * j] / l[i], acc[i][4 * j + 1] / l[i], acc[i][4 * j + 2] / l[i], acc[i][4 * j + 3] / l[i]);
        } else {
            const size_t pr = ((size_t)blockIdx.y * nkv + kvh) * Rg + rl0 + r;
            float* dst = po + pr * D + 4 * lane;
#pragma unroll
            for (int j = 0; j < NV; j++) *(float4*)(dst + 128 * j) = make_float4(acc[i][4 * j], acc[i][4 * j + 1], acc[i][4 * j + 2], acc[i][4 * j + 3]);
            if (lane == 0) pml[pr] = make_float2(m[i], l[i]);
        }
    }
}
#define ATTNT(name, D, SM)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) name(                                                        \
        const float* q, const u16* kc, const u16* vc, int nh, int nkv, int qpos0, int window, float scale,         \
        int ntok, int tile0, int c0, int direct, float* out, float* po, float2* pml) {                             \
        __shared__ __align__(16) float kvs[SM ? 8192 : 4];                                                         \
        /* tiles of 32 keys; hd 512 past position 1024 (long prompts): 16, fewer registers. By key position, */      \
        /* so prompt and decode agree */                                                                            \
        if (D >= 512 && at_chunk_start(c0 + blockIdx.y) >= 1024)                                                   \
            attn_t<D, SM, 16>(q, kc, vc, nh, nkv, qpos0, window, scale, ntok, tile0, c0, direct, out, po, pml, kvs);\
        else                                                                                                        \
            attn_t<D, SM, 32>(q, kc, vc, nh, nkv, qpos0, window, scale, ntok, tile0, c0, direct, out, po, pml, kvs);               \
    }
ATTNT(g4_attn_t128, 128, 1)
ATTNT(g4_attn_t256, 256, 1)
ATTNT(g4_attn_t512, 512, 1)
ATTNT(g4_attn_d128, 128, 0)
ATTNT(g4_attn_d256, 256, 0)
ATTNT(g4_attn_d512, 512, 0)

// ------------------------------------------------------------------------------------------------------------
// Tensor Core attention (sm_80+) on the fp16 KV cache: fp16 mma.sync m16n8k16 with f32 accumulation and an f32
// streaming softmax (FlashAttention-2 scheme, as in llama.cpp's fattn-mma; written from scratch for this layout).
// A block = MT m-tiles of 16 query rows of one KV head; row r = (token r / G, head r % G) with G = nh / nkv, so the
// GQA heads of a token share every key read. Warp (mt, ds): m-tile mt, quarter ds of the head dims: it computes the
// partial scores of its quarter (summed over the four quarters in shared memory, fixed order) and owns that quarter
// of the output. Keys stream through shared memory in tiles of FA_BK (cp.async; V is fetched during the softmax).
// The keys are cut into chunks of FA_KC absolute positions (gridDim.y = chunks, from chunk c0): every block works
// on one chunk, partial (O, max, sum) go to po / pml and g4_fattn_comb merges them in chunk order; a launch with
// one chunk writes out directly (the same arithmetic). Chunk and tile bounds are absolute positions, and keys that
// a row cannot see contribute exact zeros, so a token's result does not depend on the batch it is computed in.
#define FA_BK 32
#define FA_KC 512
#define LOG2E 1.4426950408889634f
__device__ __forceinline__ u32 smem_addr(const void* p) {
    u32 a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_addr(s)), "l"(g) : "memory");
#endif
}
__device__ __forceinline__ void cp_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void cp_wait() {  // at most N of the latest groups still in flight
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ u32 pack_h2(float lo, float hi) {
    u32 r;
#if __CUDA_ARCH__ >= 800
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
#else
    r = (u32)f2h(lo) | ((u32)f2h(hi) << 16);  // cvt.rn.f16x2.f32 needs sm_80
#endif
    return r;
}
__device__ __forceinline__ void mma_f16(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr)
                 : "memory");
#endif
}
__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr)
                 : "memory");
#endif
}
__device__ __forceinline__ void ldsm_x2(u32& r0, u32& r1, u32 addr) {
#if __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
#endif
}
// P2 = 1: keys and values in two buffers, so the next tile's keys load during this tile's softmax and PV, and its
// values during the next scores (needs about twice the shared memory)
template <int D, int MT, int P2>
__device__ __forceinline__ void fattn(const float* __restrict__ q, const u16* __restrict__ kc,
                                      const u16* __restrict__ vc, int nh, int nkv, int qpos0, int window, float scale,
                                      int ntok, int tile0, int c0, int direct, float* __restrict__ out,
                                      float* __restrict__ po, float2* __restrict__ pml) {
    constexpr int R = 16 * MT, NW = 4 * MT, NT = NW * 32, BK = FA_BK;
    constexpr int DC = D / 4, KS = DC / 16, NO = DC / 8;
    constexpr int KVS = D + 8, SPS = BK + 8, PS = BK + 8, NN = BK / 8;
    // softmax: BK lanes per row, RPP rows per pass, NP passes over the warp's 4 rows
    constexpr int RPP = 32 / BK, NP = 4 / RPP;
    static_assert(BK == 16 || BK == 32, "FA_BK");
    extern __shared__ __align__(16) unsigned char fa_sm[];
    u16* kbuf = (u16*)fa_sm;                // [BK][KVS] keys (P2 = 0: then the values) of the current tile
    u16* vbuf = kbuf + P2 * BK * KVS;       // [BK][KVS] values
    float* sp = (float*)(vbuf + BK * KVS);  // [4][R][SPS] partial scores per dim quarter
    u16* ps = (u16*)(sp + 4 * R * SPS);     // [R][PS] probabilities
    float* alpha = (float*)(ps + R * PS);   // [R] rescale factor of the tile
    float* fm = alpha + R;                  // [R] final max, sum
    float* fl = fm + R;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, t4 = lane & 3;
    const int mt = warp >> 2, ds = warp & 3;
    const int G = nh / nkv, kvh = blockIdx.x % nkv, tile = tile0 + blockIdx.x / nkv;
    const int kvd = nkv * D, rows_all = ntok * G, gr0 = tile * R;
    const int t_first = gr0 / G, t_last = min(ntok - 1, (gr0 + R - 1) / G);
    const bool full = qpos0 < 0;
    const int hi = full ? ntok : qpos0 + t_last + 1;
    const int lo = window > 0 ? max(0, qpos0 + t_first + 1 - window) : 0;
    const int cs = (c0 + blockIdx.y) * FA_KC;
    const int kb0 = max(cs, lo & ~(BK - 1)), ke = min(cs + FA_KC, hi);
    const int Rg = gridDim.x / nkv * R, rl0 = (tile - tile0) * R;
    if (kb0 >= ke) {  // no key of this chunk is visible to these rows (split launches only)
        if (tid < R) pml[((size_t)blockIdx.y * nkv + kvh) * Rg + rl0 + tid] = make_float2(NEG_INF, 0.f);
        return;
    }
    auto load = [&](u16* dst, const u16* src, int kb) {
        for (int c = tid; c < BK * (D / 8); c += NT) {
            int i = c / (D / 8), j = c % (D / 8);
            int p = min(kb + i, hi - 1);  // past the end: a valid row, masked below
            cp_async16(dst + i * KVS + j * 8, src + (size_t)p * kvd + kvh * D + j * 8);
        }
        cp_commit();
    };
    load(kbuf, kc, kb0);
    if (P2) load(vbuf, vc, kb0);
    // Q fragments of this warp's rows and dim quarter (fp16), kept in registers
    u32 qa[KS][4];
    {
        const int ra = gr0 + mt * 16 + gid, rb = ra + 8;
        const float* qa_p = ra < rows_all ? q + ((size_t)(ra / G) * nh + kvh * G + ra % G) * D : nullptr;
        const float* qb_p = rb < rows_all ? q + ((size_t)(rb / G) * nh + kvh * G + rb % G) * D : nullptr;
        const float2 z = make_float2(0.f, 0.f);
#pragma unroll
        for (int k = 0; k < KS; k++) {
            int d = ds * DC + k * 16 + 2 * t4;
            float2 x0 = qa_p ? *(const float2*)(qa_p + d) : z, x1 = qb_p ? *(const float2*)(qb_p + d) : z;
            float2 x2 = qa_p ? *(const float2*)(qa_p + d + 8) : z, x3 = qb_p ? *(const float2*)(qb_p + d + 8) : z;
            qa[k][0] = pack_h2(x0.x, x0.y);
            qa[k][1] = pack_h2(x1.x, x1.y);
            qa[k][2] = pack_h2(x2.x, x2.y);
            qa[k][3] = pack_h2(x3.x, x3.y);
        }
    }
    // softmax rows of this warp: warp * 4 + i * RPP + sub, lane kk of the row = key kk of the tile
    const int sub = lane / BK, kk = lane % BK;
    int qp[NP], rlo[NP];
    float m[NP], l[NP];
#pragma unroll
    for (int i = 0; i < NP; i++) {
        int g = gr0 + warp * 4 + i * RPP + sub;
        qp[i] = g < rows_all ? (full ? ntok - 1 : qpos0 + g / G) : -1;
        rlo[i] = window > 0 ? qp[i] + 1 - window : 0;
        m[i] = NEG_INF;
        l[i] = 0.f;
    }
    float o[NO][4];
#pragma unroll
    for (int n = 0; n < NO; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    const float sl = scale * LOG2E;
    for (int kb = kb0; kb < ke; kb += BK) {
        const bool more = kb + BK < ke;
        if (P2)
            cp_wait<1>();  // this tile's keys (its values may still be in flight)
        else
            cp_wait<0>();
        __syncthreads();
        float s[NN][4];
#pragma unroll
        for (int n = 0; n < NN; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
        {
            const u32 ka = smem_addr(kbuf + (lane & 7) * KVS + ds * DC + (lane >> 3) * 8);
#pragma unroll
            for (int n = 0; n < NN; n++)
            {
                if (KS == 1) {
                    u32 b0, b1;
                    ldsm_x2(b0, b1, ka + n * 8 * KVS * 2);
                    mma_f16(s[n], qa[0][0], qa[0][1], qa[0][2], qa[0][3], b0, b1);
                } else {
#pragma unroll
                    for (int k = 0; k < KS; k += 2) {
                        u32 b0, b1, b2, b3;
                        ldsm_x4(b0, b1, b2, b3, ka + (n * 8 * KVS + k * 16) * 2);
                        mma_f16(s[n], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1);
                        mma_f16(s[n], qa[(k + 1) % KS][0], qa[(k + 1) % KS][1], qa[(k + 1) % KS][2], qa[(k + 1) % KS][3], b2, b3);
                    }
                }
            }
        }
        {
            float* w0 = sp + (ds * R + mt * 16 + gid) * SPS + 2 * t4;
#pragma unroll
            for (int n = 0; n < NN; n++) {
                *(float2*)(w0 + n * 8) = make_float2(s[n][0], s[n][1]);
                *(float2*)(w0 + 8 * SPS + n * 8) = make_float2(s[n][2], s[n][3]);
            }
        }
        __syncthreads();
        if (!P2)
            load(vbuf, vc, kb);  // values of this tile arrive during the softmax
        else if (more)
            load(kbuf, kc, kb + BK);  // next keys arrive during the softmax and PV
#pragma unroll
        for (int i = 0; i < NP; i++) {
            const int r = warp * 4 + i * RPP + sub, p = kb + kk;
            float v = (sp[r * SPS + kk] + sp[(R + r) * SPS + kk]) + (sp[(2 * R + r) * SPS + kk] + sp[(3 * R + r) * SPS + kk]);
            const bool ok = p >= rlo[i] && p <= qp[i];
            v = ok ? v * sl : NEG_INF;
            float mx = v;
#pragma unroll
            for (int o2 = BK / 2; o2; o2 >>= 1) mx = fmaxf(mx, shfl_xor(mx, o2));
            const float mn = fmaxf(m[i], mx);
            const float a = mn == NEG_INF ? 1.f : exp2f(m[i] - mn);
            const float e = ok ? exp2f(v - mn) : 0.f;
            float se = e;
#pragma unroll
            for (int o2 = BK / 2; o2; o2 >>= 1) se += shfl_xor(se, o2);
            l[i] = l[i] * a + se;
            m[i] = mn;
            ps[r * PS + kk] = f2h(e);
            if (kk == 0) alpha[r] = a;
        }
        if (P2 && more)
            cp_wait<1>();  // this tile's values (the next keys may still be in flight)
        else
            cp_wait<0>();
        __syncthreads();
        {
            const float al = alpha[mt * 16 + gid], ah = alpha[mt * 16 + gid + 8];
#pragma unroll
            for (int n = 0; n < NO; n++) {
                o[n][0] *= al;
                o[n][1] *= al;
                o[n][2] *= ah;
                o[n][3] *= ah;
            }
        }
#pragma unroll
        for (int k = 0; k < BK / 16; k++) {
            const u16* pr = ps + (mt * 16 + gid) * PS + k * 16 + 2 * t4;
            const u32 a0 = *(const u32*)pr, a1 = *(const u32*)(pr + 8 * PS), a2 = *(const u32*)(pr + 8),
                      a3 = *(const u32*)(pr + 8 * PS + 8);
            const u32 va = smem_addr(vbuf + (k * 16 + (lane & 15)) * KVS + ds * DC + (lane >> 4) * 8);
#pragma unroll
            for (int n = 0; n < NO / 2; n++) {
                u32 b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, va + n * 32);
                mma_f16(o[2 * n], a0, a1, a2, a3, b0, b1);
                mma_f16(o[2 * n + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
        if (more) {
            if (P2)
                load(vbuf, vc, kb + BK);
            else
                load(kbuf, kc, kb + BK);
        }
    }
    if (kk == 0)
#pragma unroll
        for (int i = 0; i < NP; i++) {
            fm[warp * 4 + i * RPP + sub] = m[i];
            fl[warp * 4 + i * RPP + sub] = l[i];
        }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = mt * 16 + gid + 8 * h, g = gr0 + r;
        if (g >= rows_all) continue;
        if (direct) {
            const float L = fl[r];
            float* dst = out + ((size_t)(g / G) * nh + kvh * G + g % G) * D + ds * DC + 2 * t4;
#pragma unroll
            for (int n = 0; n < NO; n++) *(float2*)(dst + n * 8) = make_float2(o[n][2 * h] / L, o[n][2 * h + 1] / L);
        } else {
            const size_t pr = ((size_t)blockIdx.y * nkv + kvh) * Rg + rl0 + r;
            float* dst = po + pr * D + ds * DC + 2 * t4;
#pragma unroll
            for (int n = 0; n < NO; n++) *(float2*)(dst + n * 8) = make_float2(o[n][2 * h], o[n][2 * h + 1]);
            if (ds == 0 && t4 == 0) pml[pr] = make_float2(fm[r], fl[r]);
        }
    }
}
#define FATTN(name, D, MT, P2)                                                                                      \
    extern "C" __global__ void __launch_bounds__(128 * MT) name(                                                   \
        const float* q, const u16* kc, const u16* vc, int nh, int nkv, int qpos0, int window, float scale,         \
        int ntok, int tile0, int c0, int direct, float* out, float* po, float2* pml) {                             \
        fattn<D, MT, P2>(q, kc, vc, nh, nkv, qpos0, window, scale, ntok, tile0, c0, direct, out, po, pml);         \
    }
FATTN(g4_fattn64_2p, 64, 2, 1)
FATTN(g4_fattn128_1, 128, 1, 0)
FATTN(g4_fattn256_1, 256, 1, 0)
FATTN(g4_fattn512_1, 512, 1, 0)
FATTN(g4_fattn128_2, 128, 2, 0)
FATTN(g4_fattn256_2, 256, 2, 0)
FATTN(g4_fattn512_2, 512, 2, 0)
FATTN(g4_fattn128_1p, 128, 1, 1)
FATTN(g4_fattn256_1p, 256, 1, 1)
FATTN(g4_fattn512_1p, 512, 1, 1)
FATTN(g4_fattn128_2p, 128, 2, 1)
FATTN(g4_fattn256_2p, 256, 2, 1)
FATTN(g4_fattn512_2p, 512, 2, 1)
// Decode (one query row) with the position in device memory, so that a CUDA graph can be replayed token after token:
// the same kernel and arithmetic as the split launch of g4_fattn, but the chunk range is worked out here from
// pos[psel] and the grid has room for the most chunks any position can need (blocks past the range end at once).
__device__ __forceinline__ void fa_range(int qpos, int window, int ntok, int* c0, int* nch) {
    // rows qpos .. qpos + ntok - 1: from the first row's window start to the last row's position
    const int lo = window > 0 ? max(0, qpos + 1 - window) : 0;
    *c0 = (lo & ~(FA_BK - 1)) / FA_KC;
    *nch = (qpos + ntok - 1) / FA_KC + 1 - *c0;
}
#define FATTN_DEV(name, D, P2)                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) name(                                                         \
        const float* q, const u16* kc, const u16* vc, int nh, int nkv, const int* pos, int psel, int window,        \
        float scale, int ntok, float* po, float2* pml) {                                                            \
        const int qpos0 = pos[psel];                                                                                \
        int c0, nch;                                                                                                \
        fa_range(qpos0, window, ntok, &c0, &nch);                                                                   \
        if ((int)blockIdx.y >= nch) return;                                                                         \
        fattn<D, 1, P2>(q, kc, vc, nh, nkv, qpos0, window, scale, ntok, 0, c0, 0, nullptr, po, pml);                \
    }
FATTN_DEV(g4_fattn128_dev, 128, 0)
FATTN_DEV(g4_fattn256_dev, 256, 0)
FATTN_DEV(g4_fattn512_dev, 512, 0)
FATTN_DEV(g4_fattn128_devp, 128, 1)
FATTN_DEV(g4_fattn256_devp, 256, 1)
FATTN_DEV(g4_fattn512_devp, 512, 1)
// merge the chunk partials of g4_fattn, chunk order. grid nkv * Rg (row r of the launch = query row gr0 + r),
// 128 threads, dynamic shared memory nch floats.
extern "C" __global__ void g4_fattn_comb(const float* __restrict__ po, const float2* __restrict__ pml, int nch,
                                         int nkv, int nh, int D, int Rg, int gr0, int ntok, float* __restrict__ out) {
    extern __shared__ float wsh[];
    const int kvh = blockIdx.x % nkv, r = blockIdx.x / nkv, G = nh / nkv, g = gr0 + r;
    if (g >= ntok * G) return;
    float M = NEG_INF;
    for (int c = 0; c < nch; c++) M = fmaxf(M, pml[((size_t)c * nkv + kvh) * Rg + r].x);
    float L = 0.f;
    for (int c = 0; c < nch; c++) {
        float2 ml = pml[((size_t)c * nkv + kvh) * Rg + r];
        float w = ml.x == NEG_INF ? 0.f : exp2f(ml.x - M);
        L += w * ml.y;
        if (threadIdx.x == 0) wsh[c] = w;
    }
    __syncthreads();
    float* dst = out + ((size_t)(g / G) * nh + kvh * G + g % G) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.f;
        for (int c = 0; c < nch; c++)
            if (wsh[c] != 0.f) acc += wsh[c] * po[(((size_t)c * nkv + kvh) * Rg + r) * D + d];
        dst[d] = acc / L;
    }
}
// g4_fattn_comb for one query row, chunk range from device memory (see FATTN_DEV); dynamic shared memory: the most chunks
extern "C" __global__ void g4_fattn_comb_dev(const float* __restrict__ po, const float2* __restrict__ pml,
                                             const int* __restrict__ pos, int psel, int window, int ntok, int nkv, int nh,
                                             int D, int Rg, float* __restrict__ out) {
    extern __shared__ float wsh[];
    const int kvh = blockIdx.x % nkv, r = blockIdx.x / nkv, G = nh / nkv;
    if (r >= ntok * G) return;
    int c0, nch;
    fa_range(pos[psel], window, ntok, &c0, &nch);
    float M = NEG_INF;
    for (int c = 0; c < nch; c++) M = fmaxf(M, pml[((size_t)c * nkv + kvh) * Rg + r].x);
    float L = 0.f;
    for (int c = 0; c < nch; c++) {
        float2 ml = pml[((size_t)c * nkv + kvh) * Rg + r];
        float w = ml.x == NEG_INF ? 0.f : exp2f(ml.x - M);
        L += w * ml.y;
        if (threadIdx.x == 0) wsh[c] = w;
    }
    __syncthreads();
    float* dst = out + ((size_t)(r / G) * nh + kvh * G + r % G) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.f;
        for (int c = 0; c < nch; c++)
            if (wsh[c] != 0.f) acc += wsh[c] * po[(((size_t)c * nkv + kvh) * Rg + r) * D + d];
        dst[d] = acc / L;
    }
}
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.f + tanhf(0.7978846f * (x + 0.044715f * x * x * x)));
}
// out[t * w + i] = gelu_tanh(a[t * as + ao + i]) * b[t * bs + bo + i]
extern "C" __global__ void g4_gelu_mul(const float* __restrict__ a, int as, int ao, const float* __restrict__ b, int bs,
                                       int bo, float* __restrict__ out, int w, int total) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    int t = e / w, i = e % w;
    out[e] = gelu_tanh(a[(size_t)t * as + ao + i]) * b[(size_t)t * bs + bo + i];
}
// f32 product y (n x rows) = x (n x cols) W^T: a warp per row, 8 tokens per weight read. grid (rows/8, n/8), 256.
extern "C" __global__ void g4_f32_mm(const float* __restrict__ w, int rows, int cols, const float* __restrict__ x, int n,
                                     float* __restrict__ y) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t0 = blockIdx.y * 8;
    if (r >= rows) return;
    int nt = min(n - t0, 8);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c = lane; c < cols; c += 32) {
        float v = w[(size_t)r * cols + c];
        for (int k = 0; k < nt; k++) acc[k] += v * x[(size_t)(t0 + k) * cols + c];
    }
    for (int k = 0; k < nt; k++) {
        float s = warp_sum(acc[k]);
        if (lane == 0) y[(size_t)(t0 + k) * rows + r] = s;
    }
}
// Q8 head for up to 8 tokens per block (same integer dots as q8_matvec, one weight read). grid (rows/8, ntok/8), 256.
extern "C" __global__ void q8_mm8(const uint4* __restrict__ w, const float* __restrict__ d, int rows, int cols,
                                  const uint4* __restrict__ xq, const float* __restrict__ sx, int ntok,
                                  float* __restrict__ y) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t0 = blockIdx.y * 8;
    if (r >= rows) return;
    int nt = min(ntok - t0, 8), nb = cols >> 5;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = lane; b < nb; b += 32) {
        uint4 w0 = __ldg(w + ((size_t)r * nb + b) * 2), w1 = __ldg(w + ((size_t)r * nb + b) * 2 + 1);
        float wd = __ldg(d + (size_t)r * nb + b);
        for (int k = 0; k < nt; k++) {
            size_t tb = (size_t)(t0 + k) * nb + b;
            uint4 x0 = __ldg(xq + 2 * tb), x1 = __ldg(xq + 2 * tb + 1);
            int S = dp4a(w0.x, x0.x, 0);
            S = dp4a(w0.y, x0.y, S);
            S = dp4a(w0.z, x0.z, S);
            S = dp4a(w0.w, x0.w, S);
            S = dp4a(w1.x, x1.x, S);
            S = dp4a(w1.y, x1.y, S);
            S = dp4a(w1.z, x1.z, S);
            S = dp4a(w1.w, x1.w, S);
            acc[k] += wd * __ldg(sx + tb) * (float)S;
        }
    }
    for (int k = 0; k < nt; k++) {
        float v = warp_sum(acc[k]);
        if (lane == 0) y[(size_t)(t0 + k) * rows + r] = v;
    }
}
// dst[t * ds + off + i] = src[t * r + i]: place one matrix of a group that cannot be fused
extern "C" __global__ void g4_scatter(const float* __restrict__ src, int r, float* __restrict__ dst, int ds, int off,
                                      int total) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= total) return;
    dst[(size_t)(e / r) * ds + off + e % r] = src[e];
}

// per-layer inputs (trit::gemma4::G4::ple_finish on the device): per (token, layer) block of p values,
// ple = (rmsnorm(ctx * proj_scale) * w + ple) * in_scale, ple holding the scaled table rows. grid n * L, 256 threads.
extern "C" __global__ void g4_ple_finish(const float* __restrict__ ctx, float* __restrict__ ple,
                                         const float* __restrict__ w, int p, float proj_scale, float eps,
                                         float in_scale) {
    __shared__ float red[8];
    const float* c = ctx + (size_t)blockIdx.x * p;
    float* o = ple + (size_t)blockIdx.x * p;
    float ss = 0.f;
    for (int i = threadIdx.x; i < p; i += 256) {
        float v = c[i] * proj_scale;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int k = 0; k < 8; k++) tot += red[k];
    float r = 1.f / sqrtf(tot / (float)p + eps);
    for (int i = threadIdx.x; i < p; i += 256) o[i] = (c[i] * proj_scale * r * w[i] + o[i]) * in_scale;
}
// logits = cap * tanh(logits / cap)
extern "C" __global__ void g4_softcap(float* __restrict__ l, int n, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) l[i] = cap * tanhf(l[i] * (1.f / cap));
}
// GQA attention over any key span (bidirectional, causal, windowed, packed sequences): query row t attends to key
// rows lo[t] .. hi[t]. A warp is one (row, head): lane l owns ND consecutive dims and walks the keys once with a
// running softmax (rescaled when the maximum grows). out / q: (n, nh * hd), k / v: (n, nkv * hd).
// grid ceil(n * nh / 8), 256 threads; hd = 32 * ND.
template <int ND>
__device__ __forceinline__ void span_warp(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                          const int* __restrict__ lo, const int* __restrict__ hi, int rows, int nh, int nkv,
                                          float scale, float* __restrict__ out) {
    const int lane = threadIdx.x & 31, id = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (id >= rows * nh) return;
    const int t = id / nh, h = id % nh, hd = 32 * ND;
    const size_t qo = (size_t)id * hd + lane * ND, kvd = (size_t)nkv * hd, base = (size_t)(h / (nh / nkv)) * hd + lane * ND;
    float qv[ND], acc[ND];
#pragma unroll
    for (int z = 0; z < ND; z++) { qv[z] = q[qo + z] * scale; acc[z] = 0.f; }
    float mx = -1e30f, sum = 0.f;
    for (int j = lo[t]; j < hi[t]; j++) {
        const float2* kp = (const float2*)(k + j * kvd + base);
        float a = 0.f;
#pragma unroll
        for (int z = 0; z < ND; z += 2) { float2 x = __ldg(kp + z / 2); a += qv[z] * x.x + qv[z + 1] * x.y; }
        a = warp_sum(a);
        if (a > mx) {
            float f = expf(mx - a);
            sum *= f;
#pragma unroll
            for (int z = 0; z < ND; z++) acc[z] *= f;
            mx = a;
        }
        float w = expf(a - mx);
        sum += w;
        const float2* vp = (const float2*)(v + j * kvd + base);
#pragma unroll
        for (int z = 0; z < ND; z += 2) { float2 x = __ldg(vp + z / 2); acc[z] += w * x.x; acc[z + 1] += w * x.y; }
    }
#pragma unroll
    for (int z = 0; z < ND; z++) out[qo + z] = acc[z] / sum;
}
// The same attention for small heads over long spans (image patches), tiled: a block is 8 query rows of one head
// (one per warp) and walks the keys 32 at a time through shared memory, lane = key for the scores, lane = 2 dims for
// the values, so the reads are shared and no thread waits on global memory per key.
// grid (ceil(rows / 8), nh), 256 threads, hd = 64.
extern "C" __global__ void span_attn_t64(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                         const int* __restrict__ lo, const int* __restrict__ hi, int rows, int nh, int nkv,
                                         float scale, float* __restrict__ out) {
    __shared__ float qs[8][64], ks[32][64], vs[32][64], ws[8][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, h = blockIdx.y, t = blockIdx.x * 8 + warp;
    const size_t kvd = (size_t)nkv * 64, base = (size_t)(h / (nh / nkv)) * 64;
    const bool on = t < rows;
    int first = 0x7fffffff, last = 0;
    for (int i = 0; i < 8; i++) {
        int r = blockIdx.x * 8 + i;
        if (r < rows) { first = min(first, lo[r]); last = max(last, hi[r]); }
    }
    for (int d = 2 * lane; d < 2 * lane + 2; d++) qs[warp][d] = on ? q[((size_t)t * nh + h) * 64 + d] * scale : 0.f;
    const int tlo = on ? lo[t] : 0, thi = on ? hi[t] : 0;
    float mx = -1e30f, sum = 0.f, a0 = 0.f, a1 = 0.f;
    for (int j0 = first; j0 < last; j0 += 32) {
        __syncthreads();
        for (int i = tid; i < 32 * 64; i += 256) {
            int j = j0 + (i >> 6);
            ks[i >> 6][i & 63] = j < last ? __ldg(k + j * kvd + base + (i & 63)) : 0.f;
            vs[i >> 6][i & 63] = j < last ? __ldg(v + j * kvd + base + (i & 63)) : 0.f;
        }
        __syncthreads();
        const int j = j0 + lane;
        float a = -1e30f;
        if (j >= tlo && j < thi) {
            a = 0.f;
#pragma unroll
            for (int d = 0; d < 64; d++) a += qs[warp][d] * ks[lane][d];
        }
        float m = a;
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (m > mx) {
            float f = expf(mx - m);
            sum *= f; a0 *= f; a1 *= f;
            mx = m;
        }
        float w = a > -1e29f ? expf(a - mx) : 0.f;
        sum += warp_sum(w);
        ws[warp][lane] = w;
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 32; i++) {
            a0 += ws[warp][i] * vs[i][2 * lane];
            a1 += ws[warp][i] * vs[i][2 * lane + 1];
        }
    }
    if (!on) return;
    float* o = out + ((size_t)t * nh + h) * 64 + 2 * lane;
    o[0] = a0 / sum;
    o[1] = a1 / sum;
}

extern "C" __global__ void span_attn(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                     const int* __restrict__ lo, const int* __restrict__ hi, int rows, int nh, int nkv, int hd,
                                     float scale, float* __restrict__ out) {
    switch (hd) {
        case 128: span_warp<4>(q, k, v, lo, hi, rows, nh, nkv, scale, out); break;
        case 256: span_warp<8>(q, k, v, lo, hi, rows, nh, nkv, scale, out); break;
        case 512: span_warp<16>(q, k, v, lo, hi, rows, nh, nkv, scale, out); break;
    }
}

// ------------------------------------------------------------------------------------------------------------
// EmbeddingGemma 2 towers. Elementwise op over `total` values (grid total / 256, 256 threads):
// mode 0 silu(a); 1 a += b; 2 clamp(a, lo, hi); 3 a *= b[e % m]; 4 gelu_tanh(a) * b.
extern "C" __global__ void eg2_op(float* __restrict__ a, const float* __restrict__ b, int total, int mode, int m, float lo,
                                  float hi) {
    int e = blockIdx.x * 256 + threadIdx.x;
    if (e >= total) return;
    float x = a[e];
    if (mode == 0) x = x / (1.f + expf(-x));
    else if (mode == 1) x += b[e];
    else if (mode == 2) x = fminf(fmaxf(x, lo), hi);
    else if (mode == 3) x *= b[e % m];
    a[e] = x;
}
// GLU: out[t, i] = in[t, i] * sigmoid(in[t, d + i]). grid (n * d / 256).
extern "C" __global__ void eg2_glu(const float* __restrict__ in, float* __restrict__ out, int d, int total) {
    int e = blockIdx.x * 256 + threadIdx.x;
    if (e >= total) return;
    int t = e / d, i = e % d;
    out[e] = in[(size_t)t * 2 * d + i] / (1.f + expf(-in[(size_t)t * 2 * d + d + i]));
}
// causal depthwise convolution over time: w is (d, k). grid (n * d / 256).
extern "C" __global__ void eg2_dconv(const float* __restrict__ in, float* __restrict__ out, const float* __restrict__ w,
                                     int d, int k, int total) {
    int e = blockIdx.x * 256 + threadIdx.x;
    if (e >= total) return;
    int t = e / d, i = e % d;
    float s = 0.f;
    for (int j = 0; j < k; j++)
        if (t + j + 1 >= k) s += w[i * k + j] * in[(size_t)(t + j + 1 - k) * d + i];
    out[e] = s;
}
// 2-D rope on (n, nh * hd): within each head, half 0 rotates by x, half 1 by y; cs / sn are (n, hd / 2). grid (n, nh).
extern "C" __global__ void eg2_rope2d(float* __restrict__ x, int nh, int hd, const float* __restrict__ cs,
                                      const float* __restrict__ sn) {
    int t = blockIdx.x, h = blockIdx.y, q = hd / 4, half = hd / 2;
    float* r = x + ((size_t)t * nh + h) * hd;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        int axis = j / q, i = j % q;
        float* p = r + axis * half;
        float c = cs[t * half + j], s = sn[t * half + j], u = p[i], v = p[i + q];
        p[i] = u * c - v * s;
        p[i + q] = v * c + u * s;
    }
}
// audio attention: query t reads keys t - past .. t; logit = cap * tanh(q (k + rel[t - key]) / cap). grid (n, nh), hd threads.
extern "C" __global__ void eg2_aattn(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                     const float* __restrict__ rel, int nh, int hd, int past, float cap,
                                     float* __restrict__ out) {
    __shared__ float part[64][8];
    __shared__ float w[64];
    int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int lo = t > past ? t - past : 0, nk = t - lo + 1;
    size_t qd = (size_t)nh * hd, ho = (size_t)h * hd;
    float qv = q[t * qd + ho + tid];
    for (int j = 0; j < nk; j++) {
        float a = warp_sum(qv * (k[(lo + j) * qd + ho + tid] + rel[(t - lo - j) * qd + ho + tid]));
        if (lane == 0) part[j][warp] = a;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -1e30f, sum = 0.f;
        for (int j = 0; j < nk; j++) {
            float a = 0.f;
            for (int z = 0; z < (hd >> 5); z++) a += part[j][z];
            w[j] = cap * tanhf(a / cap);
            mx = fmaxf(mx, w[j]);
        }
        for (int j = 0; j < nk; j++) { w[j] = expf(w[j] - mx); sum += w[j]; }
        for (int j = 0; j < nk; j++) w[j] /= sum;
    }
    __syncthreads();
    float a = 0.f;
    for (int j = 0; j < nk; j++) a += w[j] * v[(lo + j) * qd + ho + tid];
    out[t * qd + ho + tid] = a;
}
// stride-2 3x3 convolution (pad 1) of (T, F, cin) then LayerNorm over channels (weight) and ReLU.
// w is (cout, cin, 3, 3). One block per output position: grid (T2 * F2), 128 threads = one channel each (cout <= 128).
extern "C" __global__ void eg2_conv(const float* __restrict__ x, float* __restrict__ out, const float* __restrict__ w,
                                    const float* __restrict__ ln, int t, int f, int cin, int cout, int f2, float eps) {
    __shared__ float red[4], mean;
    int pos = blockIdx.x, ot = pos / f2, of = pos % f2, c = threadIdx.x;
    float s = 0.f;
    if (c < cout)
        for (int dt = 0; dt < 3; dt++) {
            int it = 2 * ot + dt - 1;
            if (it < 0 || it >= t) continue;
            for (int df = 0; df < 3; df++) {
                int iff = 2 * of + df - 1;
                if (iff < 0 || iff >= f) continue;
                const float* xp = x + ((size_t)it * f + iff) * cin;
                for (int ci = 0; ci < cin; ci++) s += w[((c * cin + ci) * 3 + dt) * 3 + df] * xp[ci];
            }
        }
    float v = warp_sum(c < cout ? s : 0.f);
    if ((c & 31) == 0) red[c >> 5] = v;
    __syncthreads();
    if (c == 0) mean = (red[0] + red[1] + red[2] + red[3]) / cout;
    __syncthreads();
    float d = c < cout ? s - mean : 0.f;
    v = warp_sum(d * d);
    __syncthreads();
    if ((c & 31) == 0) red[c >> 5] = v;
    __syncthreads();
    float var = (red[0] + red[1] + red[2] + red[3]) / cout;
    if (c < cout) out[(size_t)pos * cout + c] = fmaxf(d / sqrtf(var + eps) * ln[c], 0.f);
}

// f32 -> fp16 (the Tensor Core attention reads fp16 keys and values). grid total / 256, 256 threads.
extern "C" __global__ void eg2_h16(const float* __restrict__ in, u16* __restrict__ out, int total) {
    int e = blockIdx.x * 256 + threadIdx.x;
    if (e < total) out[e] = f2h(in[e]);
}
