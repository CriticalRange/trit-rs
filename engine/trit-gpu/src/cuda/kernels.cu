// Trit CUDA kernels (compiled at runtime by NVRTC for the device's compute capability).
// No CUDA headers are needed: fp16 conversion, dp4a, shuffles and mma.sync use inline PTX.
//
// Weight format "G2" (see src/format.rs): packing.py "2bit" code layout (byte i of a row = weights 4i..4i+3,
// 2 bits each, LSB first), so one 64-weight group = 16 bytes = one uint4. Per group an fp16 scale whose sign
// bit is the group type: 0 = ternary (value = alpha*(c-1)), 1 = u4 (value = alpha*(2c-3), c in 0..3).
// Activations: int8 per 64-group (s = amax/127, as trit::act::quantize), stored "P16"-permuted:
// inside each 16-chunk, xp[16c + 4m + j] = x[16c + 4j + m], so (word >> 2m) & 0x03030303 of a code word
// lines up with int32 m of the chunk for dp4a / mma.
// Every group's integer dot uses the code c directly: sum_j v_j q_j = a*S + b*sum(q), S = sum c q,
// (a,b) = (1,-1) ternary, (2,-3) u4.

typedef unsigned int u32;
typedef unsigned short u16;
typedef signed char i8;
typedef unsigned char u8;

#define M2 0x03030303u
#define M4 0x0F0F0F0Fu

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("{ .reg .f16 t; mov.b16 t, %1; cvt.f32.f16 %0, t; }" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ int dp4a(u32 a, u32 b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ float shfl_xor(float v, int m) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(m));
    return r;
}
__device__ __forceinline__ int shfl_xor_i(int v, int m) {
    int r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(m));
    return r;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += shfl_xor(v, m);
    return v;
}
__device__ __forceinline__ int warp_sum_i(int v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += shfl_xor_i(v, m);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, shfl_xor(v, m));
    return v;
}
// group scale with the type in the sign bit -> (alpha, a, b)
__device__ __forceinline__ void gscale(u16 h, float& alpha, int& a, int& b) {
    alpha = h2f(h & 0x7fff);
    bool u4 = (h & 0x8000) != 0;
    a = u4 ? 2 : 1;
    b = u4 ? -3 : -1;
}
// 16 codes (one u32) . 16 permuted activations (one uint4)
__device__ __forceinline__ int dot16(u32 w, uint4 x, int s) {
    s = dp4a(w & M2, x.x, s);
    s = dp4a((w >> 2) & M2, x.y, s);
    s = dp4a((w >> 4) & M2, x.z, s);
    s = dp4a((w >> 6) & M2, x.w, s);
    return s;
}

// ------------------------------------------------------------------------------------------------------------
// Activation quantization: int8 per group of gs (32 or 64) values, one warp per group.
// x: n values (n % gs == 0; several tokens back to back are fine since cols % gs == 0).
// perm = 1 writes the P16 layout (ternary kernels), 0 natural order (Q8/Q4 head).
// meta (optional): float2 {s, s*sum(q)} at [group_in_token * tpad + token] for the Tensor Core kernels
// (tpad = token capacity rounded up to 16; ngt = groups per token).
extern "C" __global__ void quant_act(const float* __restrict__ x, int n, int gs, int perm, i8* __restrict__ xq,
                                     float* __restrict__ sx, int* __restrict__ sumq, float2* __restrict__ meta,
                                     int ngt, int tpad) {
    int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (g * gs >= n) return;
    const float* xg = x + (size_t)g * gs;
    int per = gs >> 5;  // 1 or 2 values per lane
    float v0 = xg[lane], v1 = per > 1 ? xg[lane + 32] : 0.f;
    float amax = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    float s = amax / 127.f;
    float inv = s > 0.f ? 1.f / s : 0.f;
    int q0 = (int)fminf(fmaxf(roundf(v0 * inv), -127.f), 127.f);
    int q1 = per > 1 ? (int)fminf(fmaxf(roundf(v1 * inv), -127.f), 127.f) : 0;
    int sum = warp_sum_i(q0 + q1);
    i8* o = xq + (size_t)g * gs;
    for (int k = 0; k < per; k++) {
        int e = lane + 32 * k;
        int d = perm ? ((e & ~15) | ((e & 3) << 2) | ((e >> 2) & 3)) : e;
        o[d] = (i8)(k ? q1 : q0);
    }
    if (lane == 0) {
        sx[g] = s;
        sumq[g] = sum;
        if (meta) meta[(size_t)(g % ngt) * tpad + g / ngt] = make_float2(s, s * (float)sum);
    }
}

// ------------------------------------------------------------------------------------------------------------
// Decode matvec, G2 ternary/u4: y[r] = sum_g alpha_g s_g (a_g S_g + b_g sumq_g).
// One warp per R rows, lane = group (lane, lane+32, ...); x of the lane's group is loaded once for all R rows.
template <int R>
__device__ __forceinline__ void g2_matvec(const uint4* __restrict__ codes, const u16* __restrict__ sc, int rows,
                                          int cols, const uint4* __restrict__ xq, const float* __restrict__ sx,
                                          const int* __restrict__ sumq, float* __restrict__ y) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int r0 = warp * R;
    if (r0 >= rows) return;
    int ng = cols >> 6;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int g = lane; g < ng; g += 32) {
        uint4 w[R];
        u16 h[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            int row = min(r0 + r, rows - 1);
            w[r] = __ldg(codes + (size_t)row * ng + g);
            h[r] = __ldg(sc + (size_t)row * ng + g);
        }
        uint4 x0 = __ldg(xq + g * 4), x1 = __ldg(xq + g * 4 + 1), x2 = __ldg(xq + g * 4 + 2), x3 = __ldg(xq + g * 4 + 3);
        float s = __ldg(sx + g);
        int sq = __ldg(sumq + g);
#pragma unroll
        for (int r = 0; r < R; r++) {
            int S = dot16(w[r].x, x0, 0);
            S = dot16(w[r].y, x1, S);
            S = dot16(w[r].z, x2, S);
            S = dot16(w[r].w, x3, S);
            float alpha;
            int a, b;
            gscale(h[r], alpha, a, b);
            acc[r] += alpha * s * (float)(a * S + b * sq);
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float v = warp_sum(acc[r]);
        if (lane == 0 && r0 + r < rows) y[r0 + r] = v;
    }
}
extern "C" __global__ void g2_matvec_r1(const uint4* codes, const u16* sc, int rows, int cols, const uint4* xq,
                                        const float* sx, const int* sumq, float* y) {
    g2_matvec<1>(codes, sc, rows, cols, xq, sx, sumq, y);
}
extern "C" __global__ void g2_matvec_r2(const uint4* codes, const u16* sc, int rows, int cols, const uint4* xq,
                                        const float* sx, const int* sumq, float* y) {
    g2_matvec<2>(codes, sc, rows, cols, xq, sx, sumq, y);
}
extern "C" __global__ void g2_matvec_r4(const uint4* codes, const u16* sc, int rows, int cols, const uint4* xq,
                                        const float* sx, const int* sumq, float* y) {
    g2_matvec<4>(codes, sc, rows, cols, xq, sx, sumq, y);
}

// ------------------------------------------------------------------------------------------------------------
// Verification / prompt path: Y (ntok x rows) = X (ntok x cols) W^T with Tensor Core INT8 mma.sync m16n8k32.
// Block = NW warps on one 16-row tile and one 16-token tile (gridDim.y); split-K over group pairs across warps.
// Thread (gid = lane/4, t = lane%4) loads code word t (weights 16t..16t+15) of the group for rows gid, gid+8
// and decodes it in registers: (w >> 2m) & 0x03030303 = codes of weights 16t+4j+m (j = byte).
// k-step 0 uses m = 0,1, step 1 m = 2,3; the B fragment for token gid is the matching uint4 of the P16 activation.
__device__ __forceinline__ void mma_s8(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
#if __CUDA_ARCH__ >= 800  // sm_80 instruction; the kernels using it are never launched on older cards
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// MT m-tiles of 16 rows per block share the B fragments and activation meta (float4 = {s,s*sumq} of tokens 2t,2t+1).
template <int NT, int NW, int MT>
__device__ __forceinline__ void g2_mma(const u32* __restrict__ codes, const u16* __restrict__ sc, int rows, int cols,
                                       const uint4* __restrict__ xq, const float2* __restrict__ meta, int tpad,
                                       int ntok, float* __restrict__ y) {
    __shared__ float red[NW][MT * 16 * NT * 8];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, t = lane & 3;
    int ng = cols >> 6, wpr = cols >> 4;
    int rbase = blockIdx.x * 16 * MT;
    int tok0 = blockIdx.y * 16;
    int rc[MT][2];
#pragma unroll
    for (int m = 0; m < MT; m++) {
        rc[m][0] = min(rbase + m * 16 + gid, rows - 1);
        rc[m][1] = min(rbase + m * 16 + gid + 8, rows - 1);
    }
    float f[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
            for (int i = 0; i < 4; i++) f[m][n][i] = 0.f;
    int tb[NT], tc0[NT];
#pragma unroll
    for (int n = 0; n < NT; n++) {
        tb[n] = tok0 + n * 8 + gid;
        tc0[n] = tok0 + n * 8 + 2 * t;
    }
    for (int p = warp; p < (ng >> 1); p += NW) {
#pragma unroll
        for (int gg = 0; gg < 2; gg++) {
            int g = 2 * p + gg;
            uint4 X[NT];
            float4 M[NT];
#pragma unroll
            for (int n = 0; n < NT; n++) {
                X[n] = make_uint4(0, 0, 0, 0);
                if (tb[n] < ntok) X[n] = __ldg(xq + (size_t)tb[n] * wpr + g * 4 + t);
                M[n] = __ldg((const float4*)(meta + (size_t)g * tpad + tc0[n]));
            }
#pragma unroll
            for (int m = 0; m < MT; m++) {
                u32 wl = __ldg(codes + (size_t)rc[m][0] * wpr + g * 4 + t);
                u32 wh = __ldg(codes + (size_t)rc[m][1] * wpr + g * 4 + t);
                float al, ah;
                int aal, bbl, aah, bbh;
                gscale(__ldg(sc + (size_t)rc[m][0] * ng + g), al, aal, bbl);
                gscale(__ldg(sc + (size_t)rc[m][1] * ng + g), ah, aah, bbh);
                u32 l0 = wl & M2, l1 = (wl >> 2) & M2, l2 = (wl >> 4) & M2, l3 = (wl >> 6) & M2;
                u32 h0 = wh & M2, h1 = (wh >> 2) & M2, h2 = (wh >> 4) & M2, h3 = (wh >> 6) & M2;
                float fal = (float)aal, fbl = (float)bbl, fah = (float)aah, fbh = (float)bbh;
#pragma unroll
                for (int n = 0; n < NT; n++) {
                    int c[4] = {0, 0, 0, 0};
                    mma_s8(c, l0, h0, l1, h1, X[n].x, X[n].y);
                    mma_s8(c, l2, h2, l3, h3, X[n].z, X[n].w);
                    f[m][n][0] += al * fmaf(fal * M[n].x, (float)c[0], fbl * M[n].y);
                    f[m][n][1] += al * fmaf(fal * M[n].z, (float)c[1], fbl * M[n].w);
                    f[m][n][2] += ah * fmaf(fah * M[n].x, (float)c[2], fbh * M[n].y);
                    f[m][n][3] += ah * fmaf(fah * M[n].z, (float)c[3], fbh * M[n].w);
                }
            }
        }
    }
    const int RT = 16 * MT;
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int n = 0; n < NT; n++) {
            red[warp][(n * 8 + 2 * t) * RT + m * 16 + gid] = f[m][n][0];
            red[warp][(n * 8 + 2 * t + 1) * RT + m * 16 + gid] = f[m][n][1];
            red[warp][(n * 8 + 2 * t) * RT + m * 16 + gid + 8] = f[m][n][2];
            red[warp][(n * 8 + 2 * t + 1) * RT + m * 16 + gid + 8] = f[m][n][3];
        }
    __syncthreads();
    for (int o = threadIdx.x; o < RT * NT * 8; o += NW * 32) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) v += red[w][o];
        int tok = tok0 + o / RT, row = rbase + o % RT;
        if (tok < ntok && row < rows) y[(size_t)tok * rows + row] = v;
    }
}
#define G2MMA(name, NT, NW, MT)                                                                                    \
    extern "C" __global__ void name(const u32* codes, const u16* sc, int rows, int cols, const uint4* xq,         \
                                    const float2* meta, int tpad, int ntok, float* y) {                           \
        g2_mma<NT, NW, MT>(codes, sc, rows, cols, xq, meta, tpad, ntok, y);                                       \
    }
G2MMA(g2_mma_n8_m1, 1, 8, 1)
G2MMA(g2_mma_n16_m1, 2, 8, 1)
G2MMA(g2_mma_n8_m2, 1, 8, 2)
G2MMA(g2_mma_n16_m2, 2, 8, 2)

// Batched dp4a fallback (no Tensor Cores): same math, one warp per row, up to 16 tokens.
// Used for k-scaling comparison and for devices below sm_80.
extern "C" __global__ void g2_batch_dp4a(const uint4* __restrict__ codes, const u16* __restrict__ sc, int rows,
                                         int cols, const uint4* __restrict__ xq, const float* __restrict__ sx,
                                         const int* __restrict__ sumq, int ntok, float* __restrict__ y) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    int ng = cols >> 6;
    float acc[16];
#pragma unroll
    for (int k = 0; k < 16; k++) acc[k] = 0.f;
    for (int g = lane; g < ng; g += 32) {
        uint4 w = __ldg(codes + (size_t)row * ng + g);
        float alpha;
        int a, b;
        gscale(__ldg(sc + (size_t)row * ng + g), alpha, a, b);
#pragma unroll
        for (int k = 0; k < 16; k++) {
            if (k < ntok) {
                const uint4* xk = xq + (size_t)k * (cols >> 4) + g * 4;
                int S = dot16(w.x, __ldg(xk), 0);
                S = dot16(w.y, __ldg(xk + 1), S);
                S = dot16(w.z, __ldg(xk + 2), S);
                S = dot16(w.w, __ldg(xk + 3), S);
                acc[k] += alpha * __ldg(sx + (size_t)k * ng + g) * (float)(a * S + b * __ldg(sumq + (size_t)k * ng + g));
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 16; k++) {
        if (k < ntok) {
            float v = warp_sum(acc[k]);
            if (lane == 0) y[(size_t)k * rows + row] = v;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// Head: Q8 (int8 w, f32 d per 32) and Q4_0 (16 B nibbles per 32 as llama.cpp, fp16 d, value d*(u-8)),
// activation int8 per 32 in natural order. One warp per R rows, lane = 32-block.
template <int R>
__device__ __forceinline__ void q8_matvec(const uint4* __restrict__ w, const float* __restrict__ d, int rows, int cols,
                                          const uint4* __restrict__ xq, const float* __restrict__ sx,
                                          float* __restrict__ y) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int r0 = warp * R;
    if (r0 >= rows) return;
    int nb = cols >> 5;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        uint4 x0 = __ldg(xq + 2 * b), x1 = __ldg(xq + 2 * b + 1);
        float s = __ldg(sx + b);
#pragma unroll
        for (int r = 0; r < R; r++) {
            int row = min(r0 + r, rows - 1);
            uint4 w0 = __ldg(w + ((size_t)row * nb + b) * 2), w1 = __ldg(w + ((size_t)row * nb + b) * 2 + 1);
            int S = dp4a(w0.x, x0.x, 0);
            S = dp4a(w0.y, x0.y, S);
            S = dp4a(w0.z, x0.z, S);
            S = dp4a(w0.w, x0.w, S);
            S = dp4a(w1.x, x1.x, S);
            S = dp4a(w1.y, x1.y, S);
            S = dp4a(w1.z, x1.z, S);
            S = dp4a(w1.w, x1.w, S);
            acc[r] += __ldg(d + (size_t)row * nb + b) * s * (float)S;
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float v = warp_sum(acc[r]);
        if (lane == 0 && r0 + r < rows) y[r0 + r] = v;
    }
}
extern "C" __global__ void q8_matvec_r2(const uint4* w, const float* d, int rows, int cols, const uint4* xq,
                                        const float* sx, float* y) {
    q8_matvec<2>(w, d, rows, cols, xq, sx, y);
}

template <int R>
__device__ __forceinline__ void q4_matvec(const uint4* __restrict__ qs, const u16* __restrict__ d, int rows, int cols,
                                          const uint4* __restrict__ xq, const float* __restrict__ sx,
                                          const int* __restrict__ sumq, float* __restrict__ y) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int r0 = warp * R;
    if (r0 >= rows) return;
    int nb = cols >> 5;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        uint4 q[R];
        u16 hd[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            int row = min(r0 + r, rows - 1);
            q[r] = __ldg(qs + (size_t)row * nb + b);
            hd[r] = __ldg(d + (size_t)row * nb + b);
        }
        uint4 x0 = __ldg(xq + 2 * b), x1 = __ldg(xq + 2 * b + 1);
        float s = __ldg(sx + b);
        int sq = __ldg(sumq + b);
#pragma unroll
        for (int r = 0; r < R; r++) {
            int S = dp4a(q[r].x & M4, x0.x, 0);
            S = dp4a(q[r].y & M4, x0.y, S);
            S = dp4a(q[r].z & M4, x0.z, S);
            S = dp4a(q[r].w & M4, x0.w, S);
            S = dp4a((q[r].x >> 4) & M4, x1.x, S);
            S = dp4a((q[r].y >> 4) & M4, x1.y, S);
            S = dp4a((q[r].z >> 4) & M4, x1.z, S);
            S = dp4a((q[r].w >> 4) & M4, x1.w, S);
            acc[r] += h2f(hd[r]) * s * (float)(S - 8 * sq);
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float v = warp_sum(acc[r]);
        if (lane == 0 && r0 + r < rows) y[r0 + r] = v;
    }
}
extern "C" __global__ void q4_matvec_r2(const uint4* qs, const u16* d, int rows, int cols, const uint4* xq,
                                        const float* sx, const int* sumq, float* y) {
    q4_matvec<2>(qs, d, rows, cols, xq, sx, sumq, y);
}

// Batched Q4_0 head screen with Tensor Cores (verify pass: k tokens read the 175 MB head once).
// One 32-block = one k-step: code word t of a block holds u[4t..4t+3] (low nibbles) and u[16+4t..] (high),
// exactly the A fragment's natural columns; B = natural-order int8 activation (gs = 32).
template <int NT, int NW, int MT>
__device__ __forceinline__ void q4_mma(const u32* __restrict__ qs, const u16* __restrict__ d, int rows, int cols,
                                       const u32* __restrict__ xq, const float2* __restrict__ meta, int tpad,
                                       int ntok, float* __restrict__ y) {
    __shared__ float red[NW][MT * 16 * NT * 8];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, t = lane & 3;
    int nb = cols >> 5, wpr = cols >> 3, xw = cols >> 2;
    int rbase = blockIdx.x * 16 * MT;
    int tok0 = blockIdx.y * 16;
    int rc[MT][2];
#pragma unroll
    for (int m = 0; m < MT; m++) {
        rc[m][0] = min(rbase + m * 16 + gid, rows - 1);
        rc[m][1] = min(rbase + m * 16 + gid + 8, rows - 1);
    }
    float f[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
            for (int i = 0; i < 4; i++) f[m][n][i] = 0.f;
    int tb[NT], tc0[NT];
#pragma unroll
    for (int n = 0; n < NT; n++) {
        tb[n] = tok0 + n * 8 + gid;
        tc0[n] = tok0 + n * 8 + 2 * t;
    }
    for (int p = warp; p < (nb >> 1); p += NW) {
#pragma unroll
        for (int bb = 0; bb < 2; bb++) {
            int b = 2 * p + bb;
            u32 B0[NT], B1[NT];
            float4 M[NT];
#pragma unroll
            for (int n = 0; n < NT; n++) {
                B0[n] = 0;
                B1[n] = 0;
                if (tb[n] < ntok) {
                    B0[n] = __ldg(xq + (size_t)tb[n] * xw + b * 8 + t);
                    B1[n] = __ldg(xq + (size_t)tb[n] * xw + b * 8 + 4 + t);
                }
                M[n] = __ldg((const float4*)(meta + (size_t)b * tpad + tc0[n]));
            }
#pragma unroll
            for (int m = 0; m < MT; m++) {
                u32 wl = __ldg(qs + (size_t)rc[m][0] * wpr + b * 4 + t);
                u32 wh = __ldg(qs + (size_t)rc[m][1] * wpr + b * 4 + t);
                float dl = h2f(__ldg(d + (size_t)rc[m][0] * nb + b)), dh = h2f(__ldg(d + (size_t)rc[m][1] * nb + b));
#pragma unroll
                for (int n = 0; n < NT; n++) {
                    int c[4] = {0, 0, 0, 0};
                    mma_s8(c, wl & M4, wh & M4, (wl >> 4) & M4, (wh >> 4) & M4, B0[n], B1[n]);
                    f[m][n][0] += dl * fmaf(M[n].x, (float)c[0], -8.f * M[n].y);
                    f[m][n][1] += dl * fmaf(M[n].z, (float)c[1], -8.f * M[n].w);
                    f[m][n][2] += dh * fmaf(M[n].x, (float)c[2], -8.f * M[n].y);
                    f[m][n][3] += dh * fmaf(M[n].z, (float)c[3], -8.f * M[n].w);
                }
            }
        }
    }
    const int RT = 16 * MT;
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int n = 0; n < NT; n++) {
            red[warp][(n * 8 + 2 * t) * RT + m * 16 + gid] = f[m][n][0];
            red[warp][(n * 8 + 2 * t + 1) * RT + m * 16 + gid] = f[m][n][1];
            red[warp][(n * 8 + 2 * t) * RT + m * 16 + gid + 8] = f[m][n][2];
            red[warp][(n * 8 + 2 * t + 1) * RT + m * 16 + gid + 8] = f[m][n][3];
        }
    __syncthreads();
    for (int o = threadIdx.x; o < RT * NT * 8; o += NW * 32) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) v += red[w][o];
        int tok = tok0 + o / RT, row = rbase + o % RT;
        if (tok < ntok && row < rows) y[(size_t)tok * rows + row] = v;
    }
}
#define Q4MMA(name, NT, NW, MT)                                                                                    \
    extern "C" __global__ void name(const u32* qs, const u16* d, int rows, int cols, const u32* xq,               \
                                    const float2* meta, int tpad, int ntok, float* y) {                           \
        q4_mma<NT, NW, MT>(qs, d, rows, cols, xq, meta, tpad, ntok, y);                                           \
    }
Q4MMA(q4_mma_n8, 1, 4, 2)
Q4MMA(q4_mma_n16, 2, 4, 2)

// Stand-in for the engine's small per-layer kernels (rmsnorm, rope, attention at short context, swiglu,
// residual): one tiny launch, used by the full-model projection so launch gaps are counted.
extern "C" __global__ void small_op(float* __restrict__ y, const float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = y[i] * 0.5f + x[i];
}

// ------------------------------------------------------------------------------------------------------------
// Top-k (k = 64): each 512-thread block bitonic-sorts 1024 (value, index) pairs in shared memory, descending by
// value (ties: smaller index first; NaN treated as -inf) and writes its first K. Rounds: n -> ceil(n/1024)*K.
#define TK 64
#define NEG_INF __int_as_float(0xff800000)
__device__ __forceinline__ bool before(float va, int ia, float vb, int ib) {  // a ranks before b
    return va > vb || (va == vb && (unsigned)ia < (unsigned)ib);
}
// gridDim.y = tokens: token t reads vals/idx + t*in_stride and writes ov/oi + t*out_stride.
extern "C" __global__ void topk_round(const float* __restrict__ vals, const int* __restrict__ idx, int n,
                                      float* __restrict__ ov, int* __restrict__ oi, int in_stride, int out_stride) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    vals += (size_t)blockIdx.y * in_stride;
    if (idx) idx += (size_t)blockIdx.y * in_stride;
    ov += (size_t)blockIdx.y * out_stride;
    oi += (size_t)blockIdx.y * out_stride;
    int base = blockIdx.x * 1024;
    for (int i = threadIdx.x; i < 1024; i += 512) {
        int e = base + i;
        float v = -INFINITY;
        int id = -1;
        if (e < n) {
            v = vals[e];
            if (v != v) v = -INFINITY;
            id = idx ? idx[e] : e;
        }
        sv[i] = v;
        si[i] = id;
    }
    __syncthreads();
    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < 1024; i += 512) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool desc = (i & k) == 0;
                    float a = sv[i], b = sv[ixj];
                    int ia = si[i], ib = si[ixj];
                    // desc block: element i must rank before ixj
                    bool sw = desc ? before(b, ib, a, ia) : before(a, ia, b, ib);
                    if (sw) {
                        sv[i] = b; sv[ixj] = a;
                        si[i] = ib; si[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (threadIdx.x < TK) {
        ov[blockIdx.x * TK + threadIdx.x] = sv[threadIdx.x];
        oi[blockIdx.x * TK + threadIdx.x] = si[threadIdx.x];
    }
}

// Fast top-64 (per token, gridDim.y / blockIdx.x = token):
// 1) chunk_max: max of every 64-chunk of y (one warp per chunk).
// 2) topk_select (one 1024-thread block per token): sort the <= 4096 chunk maxima, T = 64th largest. Every element
//    >= T lies in one of the 64 best chunks and those hold >= 64 such elements, so the 64 x 64 elements of these
//    chunks contain a valid top-64; they are filtered (>= T) and sorted. Output descending by value.
extern "C" __global__ void chunk_max(const float* __restrict__ y, int n, float* __restrict__ cmax, int nch) {
    int c = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (c >= nch) return;
    const float* yt = y + (size_t)blockIdx.y * n;
    float v = NEG_INF;
    for (int e = c * 64 + lane; e < min(n, c * 64 + 64); e += 32) {
        float x = yt[e];
        v = fmaxf(v, x == x ? x : NEG_INF);
    }
    v = warp_max(v);
    if (lane == 0) cmax[(size_t)blockIdx.y * nch + c] = v;
}
// bitonic sort (descending) of sv/si[0..P), P a power of two <= 4096, 1024 threads
__device__ __forceinline__ void bitonic(float* sv, int* si, int P) {
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < P; i += 1024) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool desc = (i & k) == 0;
                    float a = sv[i], b = sv[ixj];
                    int ia = si[i], ib = si[ixj];
                    bool sw = desc ? before(b, ib, a, ia) : before(a, ia, b, ib);
                    if (sw) {
                        sv[i] = b; sv[ixj] = a;
                        si[i] = ib; si[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
}
extern "C" __global__ void topk_select(const float* __restrict__ y, int n, const float* __restrict__ cmax, int nch,
                                       int* __restrict__ oi, float* __restrict__ ov) {
    __shared__ float sv[4096];
    __shared__ int si[4096];
    __shared__ int chunks[TK];
    __shared__ int cnt;
    const float* yt = y + (size_t)blockIdx.x * n;
    const float* ct = cmax + (size_t)blockIdx.x * nch;
    // T = 64th largest chunk max, by a 32-step bitwise search on order-preserving keys (counts via smem atomics)
    __shared__ int ccount[2];
    if (threadIdx.x < TK) chunks[threadIdx.x] = 0x7fffffff;
    unsigned keys[4];
    int nk = 0;
    for (int i = threadIdx.x; i < nch; i += 1024) {
        unsigned b = __float_as_uint(ct[i]);
        keys[nk++] = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    }
    unsigned K = 0;
    for (int bit = 31; bit >= 0; bit--) {
        unsigned cand = K | (1u << bit);
        int c = 0;
        for (int q = 0; q < nk; q++) c += keys[q] >= cand;
        c = warp_sum_i(c);
        if (threadIdx.x == 0) ccount[bit & 1] = 0;
        __syncthreads();
        if ((threadIdx.x & 31) == 0 && c) atomicAdd(&ccount[bit & 1], c);
        __syncthreads();
        if (ccount[bit & 1] >= TK) K = cand;
        __syncthreads();
    }
    float T = __uint_as_float((K & 0x80000000u) ? (K & 0x7fffffffu) : ~K);
    // the 64 chunks: all with max > T, then ties == T
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    for (int q = 0; q < nk; q++)
        if (keys[q] > K) chunks[atomicAdd(&cnt, 1)] = threadIdx.x + q * 1024;
    __syncthreads();
    for (int q = 0; q < nk; q++)
        if (keys[q] == K) {
            int p = atomicAdd(&cnt, 1);
            if (p < TK) chunks[p] = threadIdx.x + q * 1024;
        }
    __syncthreads();
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    // compact the elements >= T of the 64 best chunks (<= 4096)
    for (int i = threadIdx.x; i < 4096; i += 1024) {
        int c = chunks[i >> 6], e = c * 64 + (i & 63);
        if (c < nch && e < n) {
            float x = yt[e];
            if (x == x && x >= T) {
                int p = atomicAdd(&cnt, 1);
                sv[p] = x;
                si[p] = e;
            }
        }
    }
    __syncthreads();
    int m = cnt;
    int Q = 64;
    while (Q < m) Q <<= 1;
    for (int i = m + threadIdx.x; i < Q; i += 1024) {
        sv[i] = NEG_INF;
        si[i] = 0x7fffffff;
    }
    __syncthreads();
    bitonic(sv, si, Q);
    if (threadIdx.x < TK) {
        oi[blockIdx.x * TK + threadIdx.x] = si[threadIdx.x];
        ov[blockIdx.x * TK + threadIdx.x] = sv[threadIdx.x];
    }
}

// Two-stage head, stage 2: recompute the K candidate rows with the Q8 head, write them into y, and output the
// candidate indices sorted by the rescored logit (descending). One block of 256 threads per token (blockIdx.x):
// cand + t*cand_stride, x of token t, y + t*rows, out + t*64.
extern "C" __global__ void rescore_q8(const int* __restrict__ cand, int k, const uint4* __restrict__ w,
                                      const float* __restrict__ d, int cols, const uint4* __restrict__ xq,
                                      const float* __restrict__ sx, float* __restrict__ y, int* __restrict__ out_idx,
                                      float* __restrict__ out_val, int cand_stride, int rows) {
    __shared__ float sv[TK];
    __shared__ int si[TK];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nb = cols >> 5;
    int tk = blockIdx.x;
    cand += (size_t)tk * cand_stride;
    xq += (size_t)tk * (cols >> 4);
    sx += (size_t)tk * nb;
    y += (size_t)tk * rows;
    out_idx += tk * TK;
    out_val += tk * TK;
    for (int c = warp; c < TK; c += 8) {
        if (c >= k) {
            if (lane == 0) { sv[c] = -INFINITY; si[c] = 0x7fffffff; }
            continue;
        }
        int row = cand[c];
        float acc = 0.f;
        for (int b = lane; b < nb; b += 32) {
            uint4 w0 = __ldg(w + ((size_t)row * nb + b) * 2), w1 = __ldg(w + ((size_t)row * nb + b) * 2 + 1);
            uint4 x0 = __ldg(xq + 2 * b), x1 = __ldg(xq + 2 * b + 1);
            int S = dp4a(w0.x, x0.x, 0);
            S = dp4a(w0.y, x0.y, S);
            S = dp4a(w0.z, x0.z, S);
            S = dp4a(w0.w, x0.w, S);
            S = dp4a(w1.x, x1.x, S);
            S = dp4a(w1.y, x1.y, S);
            S = dp4a(w1.z, x1.z, S);
            S = dp4a(w1.w, x1.w, S);
            acc += __ldg(d + (size_t)row * nb + b) * __ldg(sx + b) * (float)S;
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            y[row] = acc;
            sv[c] = acc;
            si[c] = row;
        }
    }
    __syncthreads();
    // bitonic sort of TK=64 by thread 0..31 (pairs)
    for (int kk = 2; kk <= TK; kk <<= 1) {
        for (int j = kk >> 1; j > 0; j >>= 1) {
            if (threadIdx.x < TK) {
                int i = threadIdx.x, ixj = i ^ j;
                if (ixj > i) {
                    bool desc = (i & kk) == 0;
                    float a = sv[i], b = sv[ixj];
                    int ia = si[i], ib = si[ixj];
                    bool sw = desc ? before(b, ib, a, ia) : before(a, ia, b, ib);
                    if (sw) {
                        sv[i] = b; sv[ixj] = a;
                        si[i] = ib; si[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (threadIdx.x < k) {
        out_idx[threadIdx.x] = si[threadIdx.x];
        out_val[threadIdx.x] = sv[threadIdx.x];
    }
}

// ------------------------------------------------------------------------------------------------------------
// Online Hadamard for the ffn_down input (had_down.py): u <- (H12^T (x) H512) u * s/sqrt(6144) on the
// (12, 512) view. One 512-thread block per token; optional fused int8/P16 quantization of the result.
__constant__ signed char H12[144];  // H12[i*12 + i']
extern "C" __global__ void hadamard6144(const float* __restrict__ u, const float* __restrict__ ss,
                                        float* __restrict__ out, i8* __restrict__ xq, float* __restrict__ sx,
                                        int* __restrict__ sumq, float2* __restrict__ meta, int tpad,
                                        int in_stride, int up_off) {
    // in_stride: floats between tokens of u; up_off > 0: u holds [gate | up] and the input is silu(gate) * up
    __shared__ float a[6144];
    const float* ut = u + (size_t)blockIdx.x * in_stride;
    int j = threadIdx.x;
    float v[12];
#pragma unroll
    for (int i = 0; i < 12; i++) {
        float g = ut[i * 512 + j];
        v[i] = up_off ? g / (1.f + expf(-g)) * ut[up_off + i * 512 + j] : g;
    }
#pragma unroll
    for (int ip = 0; ip < 12; ip++) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 12; i++) s += H12[i * 12 + ip] > 0 ? v[i] : -v[i];
        a[ip * 512 + j] = s;
    }
    __syncthreads();
    // FWHT-512 on each of the 12 rows: 12*256 butterflies per stage, 6 per thread
    for (int h = 1; h < 512; h <<= 1) {
#pragma unroll
        for (int k = 0; k < 6; k++) {
            int bidx = j + 512 * k;  // 0..3071
            int r = bidx >> 8, b = bidx & 255;
            int i0 = r * 512 + (b / h) * 2 * h + (b % h);
            float x0 = a[i0], x1 = a[i0 + h];
            a[i0] = x0 + x1;
            a[i0 + h] = x0 - x1;
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 12; i++) {
        int e = i * 512 + j;
        a[e] *= ss[e];
    }
    __syncthreads();
    if (out) {
        float* ot = out + (size_t)blockIdx.x * 6144;
#pragma unroll
        for (int i = 0; i < 12; i++) ot[i * 512 + j] = a[i * 512 + j];
    }
    if (xq) {
        int warp = j >> 5, lane = j & 31;
        for (int g = warp; g < 96; g += 16) {
            float v0 = a[g * 64 + lane], v1 = a[g * 64 + lane + 32];
            float amax = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            float s = amax / 127.f;
            float inv = s > 0.f ? 1.f / s : 0.f;
            int q0 = (int)fminf(fmaxf(roundf(v0 * inv), -127.f), 127.f);
            int q1 = (int)fminf(fmaxf(roundf(v1 * inv), -127.f), 127.f);
            int sum = warp_sum_i(q0 + q1);
            i8* o = xq + (size_t)blockIdx.x * 6144 + g * 64;
            int e0 = lane, e1 = lane + 32;
            o[(e0 & ~15) | ((e0 & 3) << 2) | ((e0 >> 2) & 3)] = (i8)q0;
            o[(e1 & ~15) | ((e1 & 3) << 2) | ((e1 >> 2) & 3)] = (i8)q1;
            if (lane == 0) {
                sx[blockIdx.x * 96 + g] = s;
                sumq[blockIdx.x * 96 + g] = sum;
                if (meta) meta[(size_t)g * tpad + blockIdx.x] = make_float2(s, s * (float)sum);
            }
        }
    }
}

// ============================================================================================================
// Engine kernels (forward pass on the device)

// quantize the gs-group held in smem `h` (group start e0, gs values) by one warp; writes token t's activation
__device__ __forceinline__ void warp_quant_group(const float* h, int e0, int gs, int perm, int t, int gidx, int ngt,
                                                 int cols, i8* xq, float* sx, int* sumq, float2* meta, int tpad) {
    int lane = threadIdx.x & 31;
    int per = gs >> 5;
    float v0 = h[e0 + lane], v1 = per > 1 ? h[e0 + lane + 32] : 0.f;
    float amax = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
    float s = amax / 127.f;
    float inv = s > 0.f ? 1.f / s : 0.f;
    int q0 = (int)fminf(fmaxf(roundf(v0 * inv), -127.f), 127.f);
    int q1 = per > 1 ? (int)fminf(fmaxf(roundf(v1 * inv), -127.f), 127.f) : 0;
    int sum = warp_sum_i(q0 + q1);
    i8* o = xq + (size_t)t * cols + (size_t)gidx * gs;
    for (int k = 0; k < per; k++) {
        int e = lane + 32 * k;
        int d = perm ? ((e & ~15) | ((e & 3) << 2) | ((e >> 2) & 3)) : e;
        o[d] = (i8)(k ? q1 : q0);
    }
    if (lane == 0) {
        sx[(size_t)t * ngt + gidx] = s;
        sumq[(size_t)t * ngt + gidx] = sum;
        if (meta) meta[(size_t)gidx * tpad + t] = make_float2(s, s * (float)sum);
    }
}

// x[t] += delta[t] (optional), h = rmsnorm(x[t]) * w, then int8-quantize h (gs, perm) into token (t - tok0)
// of the activation; optional f32 copy of h. One 256-thread block per token t in [tok0, tok0 + gridDim.x).
extern "C" __global__ void add_rmsnorm_quant(float* __restrict__ x, const float* __restrict__ delta,
                                             const float* __restrict__ w, int d, float eps, int tok0,
                                             float* __restrict__ hout, i8* __restrict__ xq, float* __restrict__ sx,
                                             int* __restrict__ sumq, float2* __restrict__ meta, int gs, int perm,
                                             int tpad) {
    __shared__ float h[8192];
    __shared__ float red[8];
    int t = tok0 + blockIdx.x, to = blockIdx.x;
    float* xt = x + (size_t)t * d;
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += 256) {
        float v = xt[i];
        if (delta) {
            v += delta[(size_t)t * d + i];
            xt[i] = v;
        }
        h[i] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; i++) tot += red[i];
    float r = 1.f / sqrtf(tot / (float)d + eps);
    for (int i = threadIdx.x; i < d; i += 256) {
        float v = h[i] * r * w[i];
        h[i] = v;
        if (hout) hout[(size_t)to * d + i] = v;
    }
    __syncthreads();
    if (xq) {
        int ngt = d / gs;
        for (int g = threadIdx.x >> 5; g < ngt; g += 8)
            warp_quant_group(h, g * gs, gs, perm, to, g, ngt, d, xq, sx, sumq, meta, tpad);
    }
}

// per token t (blockIdx.x) and head slot (blockIdx.y): q heads [0, nh), k heads [nh, nh+nkv), v heads after.
// y: n x R (R = qd + 2 kvd) output of the fused qkv product. q/k: rmsnorm over head_dim * weight, NEOX rope with
// cos/sin (n x hd/2, from the host in f64); q -> qout (n x qd); k, v -> cache rows pos0 + t.
extern "C" __global__ void qk_rope_kv(const float* __restrict__ y, int R, int nh, int nkv, int hd, float eps,
                                      const float* __restrict__ qn, const float* __restrict__ kn,
                                      const float* __restrict__ cs, const float* __restrict__ sn,
                                      float* __restrict__ qout, float* __restrict__ kc, float* __restrict__ vc,
                                      int pos0, const int* __restrict__ pos0p) {
    if (pos0p) pos0 = *pos0p;  // device-side position (CUDA graph replay)
    __shared__ float v[256];
    __shared__ float red[8];
    int t = blockIdx.x, slot = blockIdx.y, i = threadIdx.x;  // blockDim = hd
    int qd = nh * hd, kvd = nkv * hd;
    const float* yt = y + (size_t)t * R;
    if (slot >= nh + nkv) {
        int hh = slot - nh - nkv;
        vc[(size_t)(pos0 + t) * kvd + hh * hd + i] = yt[qd + kvd + hh * hd + i];
        return;
    }
    bool isq = slot < nh;
    int hh = isq ? slot : slot - nh;
    float x = isq ? yt[hh * hd + i] : yt[qd + hh * hd + i];
    float ss = warp_sum(x * x);
    if ((i & 31) == 0) red[i >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int k = 0; k < (hd >> 5); k++) tot += red[k];
    float r = 1.f / sqrtf(tot / (float)hd + eps);
    v[i] = x * r * (isq ? qn[i] : kn[i]);
    __syncthreads();
    int half = hd >> 1;
    float o;
    if (i < half) {
        float c = cs[t * half + i], s_ = sn[t * half + i];
        o = v[i] * c - v[i + half] * s_;
    } else {
        int j = i - half;
        float c = cs[t * half + j], s_ = sn[t * half + j];
        o = v[i] * c + v[j] * s_;
    }
    if (isq) qout[(size_t)t * qd + hh * hd + i] = o;
    else kc[(size_t)(pos0 + t) * kvd + hh * hd + i] = o;
}

// causal GQA attention: block (head h, token t), blockDim = hd (128). Scores in dynamic smem (pos0 + t + 1 floats).
// Output quantized (gs, perm) as token t of the activation (groups never straddle heads); optional f32 output.
extern "C" __global__ void attention(const float* __restrict__ q, const float* __restrict__ kc,
                                     const float* __restrict__ vc, int nh, int nkv, int hd, int pos0, float scale,
                                     float* __restrict__ out, i8* __restrict__ xq, float* __restrict__ sx,
                                     int* __restrict__ sumq, float2* __restrict__ meta, int gs, int perm, int tpad,
                                     const int* __restrict__ pos0p) {
    extern __shared__ float sc[];
    if (pos0p) pos0 = *pos0p;
    __shared__ float qs[256];
    __shared__ float o[256];
    __shared__ float red[8];
    int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    int kvh = h / (nh / nkv);
    int qd = nh * hd, kvd = nkv * hd;
    int np = pos0 + t + 1;
    int nw = hd >> 5;
    qs[i] = q[(size_t)t * qd + h * hd + i];
    __syncthreads();
    float mx = NEG_INF;
    for (int p = i; p < np; p += hd) {
        const float4* kr = (const float4*)(kc + (size_t)p * kvd + kvh * hd);
        float a = 0.f;
        for (int k = 0; k < (hd >> 2); k++) {
            float4 kv4 = __ldg(kr + k);
            a += qs[4 * k] * kv4.x + qs[4 * k + 1] * kv4.y + qs[4 * k + 2] * kv4.z + qs[4 * k + 3] * kv4.w;
        }
        a *= scale;
        sc[p] = a;
        mx = fmaxf(mx, a);
    }
    mx = warp_max(mx);
    if ((i & 31) == 0) red[i >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int k = 1; k < nw; k++) mx = fmaxf(mx, red[k]);
    __syncthreads();
    float sum = 0.f;
    for (int p = i; p < np; p += hd) {
        float e = expf(sc[p] - mx);
        sc[p] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    if ((i & 31) == 0) red[i >> 5] = sum;
    __syncthreads();
    float tot = 0.f;
    for (int k = 0; k < nw; k++) tot += red[k];
    float inv = 1.f / tot;
    float acc = 0.f;
    const float* vr = vc + kvh * hd + i;
    for (int p = 0; p < np; p++) acc += sc[p] * __ldg(vr + (size_t)p * kvd);
    float r = acc * inv;
    o[i] = r;
    if (out) out[(size_t)t * qd + h * hd + i] = r;
    __syncthreads();
    if (xq) {
        int ngt = qd / gs, gph = hd / gs;
        for (int g = i >> 5; g < gph; g += nw)
            warp_quant_group(o, g * gs, gs, perm, t, h * gph + g, ngt, qd, xq, sx, sumq, meta, tpad);
    }
}

// silu(gate) * up from the fused [gate | up] product (n x 2ff), quantized per gs (no Hadamard). Warp per group.
extern "C" __global__ void swiglu_quant(const float* __restrict__ y, int ff, int ntok, i8* __restrict__ xq,
                                        float* __restrict__ sx, int* __restrict__ sumq, float2* __restrict__ meta,
                                        int gs, int perm, int tpad) {
    __shared__ float h[8][64];
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int ngt = ff / gs;
    int gg = blockIdx.x * 8 + w;
    if (gg >= ngt * ntok) return;
    int t = gg / ngt, g = gg % ngt;
    const float* yt = y + (size_t)t * 2 * ff;
    for (int k = lane; k < gs; k += 32) {
        float a = yt[g * gs + k];
        h[w][k] = a / (1.f + expf(-a)) * yt[ff + g * gs + k];
    }
    __syncwarp();
    warp_quant_group(h[w], 0, gs, perm, t, g, ngt, ff, xq, sx, sumq, meta, tpad);
}

// y = x (optional) copy helper: out[i] = a[i] + b[i]
extern "C" __global__ void add2(float* __restrict__ out, const float* __restrict__ a, const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}
