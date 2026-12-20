
// ------------------------------------------------------------------------------------------------------------
// Google QAT matrices (trit::qat::QatMat): int2 / int4 / int8 weights in the checkpoint's byte layout, one f32
// scale per row, activations rounded to int8 with one static scale per matrix. The integer dot product is exact.
// Activation byte order so that dp4a lines up with a weight word (w >> ...) & mask:
//   int2: P16 (as the ternary kernels), int4: per 8 values [0,2,4,6 | 1,3,5,7], int8: natural.
extern "C" __global__ void qat_quant(const float* __restrict__ x, int n, float s, int bits, i8* __restrict__ xq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int q = (int)fminf(fmaxf(rintf(x[i] / s), -128.f), 127.f);
    int d = i;
    if (bits == 2) d = (i & ~15) | ((i & 3) << 2) | ((i >> 2) & 3);
    if (bits == 4) d = (i & ~7) | ((i & 1) << 2) | ((i >> 1) & 3);
    xq[d] = (i8)q;
}

// one block of 256 threads = 8 warps, R = 4 rows per warp, lane = 64-weight group; grid (rows / 32, tokens)
template <int B>
__device__ __forceinline__ void qat_mv(const uint4* __restrict__ w, const float* __restrict__ sc, int rows, int cols,
                                       const uint4* __restrict__ xq, float s_in, float s_out, float* __restrict__ y) {
    const int R = 4;
    const int wpg = B / 2;  // uint4 words per 64 weights
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int r0 = warp * R;
    if (r0 >= rows) return;
    int ng = cols >> 6;
    xq += (size_t)blockIdx.y * (cols >> 4);
    y += (size_t)blockIdx.y * rows;
    int acc[R] = {0, 0, 0, 0};
    int sum = 0;
    for (int g = lane; g < ng; g += 32) {
        uint4 x[4];
        for (int k = 0; k < 4; k++) x[k] = __ldg(xq + g * 4 + k);
        if (B != 8) {  // sum of the group's activations, for the zero point
            for (int k = 0; k < 4; k++) {
                sum = dp4a(0x01010101u, x[k].x, sum);
                sum = dp4a(0x01010101u, x[k].y, sum);
                sum = dp4a(0x01010101u, x[k].z, sum);
                sum = dp4a(0x01010101u, x[k].w, sum);
            }
        }
        const int* xi = (const int*)x;
#pragma unroll
        for (int r = 0; r < R; r++) {
            int row = min(r0 + r, rows - 1);
            const uint4* wr = w + ((size_t)row * ng + g) * wpg;
            int S = acc[r];
            if (B == 2) {
                uint4 v = __ldg(wr);
                S = dot16(v.x, x[0], S);
                S = dot16(v.y, x[1], S);
                S = dot16(v.z, x[2], S);
                S = dot16(v.w, x[3], S);
            } else if (B == 4) {
                uint4 v0 = __ldg(wr), v1 = __ldg(wr + 1);
                u32 v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    S = dp4a(v[k] & M4, (u32)xi[2 * k], S);
                    S = dp4a((v[k] >> 4) & M4, (u32)xi[2 * k + 1], S);
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    uint4 v = __ldg(wr + k);
                    S = dp4a(v.x, x[k].x, S);
                    S = dp4a(v.y, x[k].y, S);
                    S = dp4a(v.z, x[k].z, S);
                    S = dp4a(v.w, x[k].w, S);
                }
            }
            acc[r] = S;
        }
    }
    const int z = B == 2 ? 2 : (B == 4 ? 8 : 0);
#pragma unroll
    for (int r = 0; r < R; r++) {
        int S = warp_sum_i(acc[r] - z * sum);
        if (lane == 0 && r0 + r < rows) {
            float v = s_in * sc[r0 + r] * (float)S;
            if (s_out != 0.f) v = fminf(fmaxf(rintf(v / s_out), -128.f), 127.f) * s_out;
            y[r0 + r] = v;
        }
    }
}
#define QATMV(name, B)                                                                                              \
    extern "C" __global__ void name(const uint4* w, const float* sc, int rows, int cols, const uint4* xq,          \
                                    float s_in, float s_out, float* y) {                                           \
        qat_mv<B>(w, sc, rows, cols, xq, s_in, s_out, y);                                                          \
    }
QATMV(qat_mv2, 2)
QATMV(qat_mv4, 4)
QATMV(qat_mv8, 8)

// candidate decode kernels (same arguments and results as qat_mv; grid rows / 32): U consecutive 64-weight groups per lane
// per step, all their weight loads issued before any is used, so more bytes are in flight per thread
#ifndef MVX_U
#define MVX_U 2
#endif
template <int B, int U>
__device__ __forceinline__ void qat_mvx(const uint4* __restrict__ w, const float* __restrict__ sc, int rows, int cols,
                                        const uint4* __restrict__ xq, float s_in, float s_out, float* __restrict__ y) {
    const int R = 4;
    const int wpg = B / 2;  // uint4 words per 64 weights
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int r0 = warp * R;
    if (r0 >= rows) return;
    int ng = cols >> 6;
    int acc[R] = {0, 0, 0, 0};
    int sum = 0;
    for (int g0 = lane * U; g0 < ng; g0 += 32 * U) {
        uint4 x[U][4];
        uint4 wv[U][R][B == 2 ? 1 : (B == 4 ? 2 : 4)];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int g = min(g0 + u, ng - 1);
#pragma unroll
            for (int k = 0; k < 4; k++) x[u][k] = __ldg(xq + g * 4 + k);
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint4* wr = w + ((size_t)min(r0 + r, rows - 1) * ng + g) * wpg;
#pragma unroll
                for (int k = 0; k < (B == 2 ? 1 : (B == 4 ? 2 : 4)); k++) wv[u][r][k] = __ldg(wr + k);
            }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            if (g0 + u >= ng) break;
            if (B != 8) {
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    sum = dp4a(0x01010101u, x[u][k].x, sum);
                    sum = dp4a(0x01010101u, x[u][k].y, sum);
                    sum = dp4a(0x01010101u, x[u][k].z, sum);
                    sum = dp4a(0x01010101u, x[u][k].w, sum);
                }
            }
            const int* xi = (const int*)x[u];
#pragma unroll
            for (int r = 0; r < R; r++) {
                int S = acc[r];
                if (B == 2) {
                    uint4 v = wv[u][r][0];
                    S = dot16(v.x, x[u][0], S);
                    S = dot16(v.y, x[u][1], S);
                    S = dot16(v.z, x[u][2], S);
                    S = dot16(v.w, x[u][3], S);
                } else if (B == 4) {
                    uint4 v0 = wv[u][r][0], v1 = wv[u][r][1];
                    u32 v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        S = dp4a(v[k] & M4, (u32)xi[2 * k], S);
                        S = dp4a((v[k] >> 4) & M4, (u32)xi[2 * k + 1], S);
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        uint4 v = wv[u][r][k];
                        S = dp4a(v.x, x[u][k].x, S);
                        S = dp4a(v.y, x[u][k].y, S);
                        S = dp4a(v.z, x[u][k].z, S);
                        S = dp4a(v.w, x[u][k].w, S);
                    }
                }
                acc[r] = S;
            }
        }
    }
    const int z = B == 2 ? 2 : (B == 4 ? 8 : 0);
#pragma unroll
    for (int r = 0; r < R; r++) {
        int S = warp_sum_i(acc[r] - z * sum);
        if (lane == 0 && r0 + r < rows) {
            float v = s_in * sc[r0 + r] * (float)S;
            if (s_out != 0.f) v = fminf(fmaxf(rintf(v / s_out), -128.f), 127.f) * s_out;
            y[r0 + r] = v;
        }
    }
}
#define QATMVX(name, B)                                                                                             \
    extern "C" __global__ void name(const uint4* w, const float* sc, int rows, int cols, const uint4* xq,          \
                                    float s_in, float s_out, float* y) {                                           \
        qat_mvx<B, MVX_U>(w, sc, rows, cols, xq, s_in, s_out, y);                                                  \
    }
QATMVX(qat_mvx2, 2)
QATMVX(qat_mvx4, 4)
QATMVX(qat_mvx8, 8)

// 2 to 8 tokens (a speculative verification batch): the structure of qat_mvx (a warp = 4 rows, lane = 64-weight groups, U
// groups per step) with T tokens per weight read. Sums are exact integers, so every token's result equals qat_mv's
// bit for bit. y is ntok x rows. grid rows / 32, 256 threads.
template <int B, int T, int U>
__device__ __forceinline__ void qat_mvn(const uint4* __restrict__ w, const float* __restrict__ sc, int rows, int cols,
                                        const uint4* __restrict__ xq, float s_in, float s_out, int ntok,
                                        float* __restrict__ y) {
    const int R = 4;
    const int WP = B == 2 ? 1 : (B == 4 ? 2 : 4);
    const int wpg = B / 2;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int r0 = warp * R;
    if (r0 >= rows) return;
    int ng = cols >> 6;
    const int xs = cols >> 4;  // uint4 per token
    int acc[R][T];
    int sum[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        sum[t] = 0;
#pragma unroll
        for (int r = 0; r < R; r++) acc[r][t] = 0;
    }
    for (int g0 = lane * U; g0 < ng; g0 += 32 * U) {
        uint4 wv[U][R][WP];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const int g = min(g0 + u, ng - 1);
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint4* wr = w + ((size_t)min(r0 + r, rows - 1) * ng + g) * wpg;
#pragma unroll
                for (int k = 0; k < WP; k++) wv[u][r][k] = __ldg(wr + k);
            }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            if (g0 + u >= ng) break;
            const int g = g0 + u;
#pragma unroll
            for (int t = 0; t < T; t++) {
                if (t >= ntok) break;
                uint4 x[4];
#pragma unroll
                for (int k = 0; k < 4; k++) x[k] = __ldg(xq + (size_t)t * xs + g * 4 + k);
                if (B != 8) {
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        sum[t] = dp4a(0x01010101u, x[k].x, sum[t]);
                        sum[t] = dp4a(0x01010101u, x[k].y, sum[t]);
                        sum[t] = dp4a(0x01010101u, x[k].z, sum[t]);
                        sum[t] = dp4a(0x01010101u, x[k].w, sum[t]);
                    }
                }
                const int* xi = (const int*)x;
#pragma unroll
                for (int r = 0; r < R; r++) {
                    int S = acc[r][t];
                    if (B == 2) {
                        uint4 v = wv[u][r][0];
                        S = dot16(v.x, x[0], S);
                        S = dot16(v.y, x[1], S);
                        S = dot16(v.z, x[2], S);
                        S = dot16(v.w, x[3], S);
                    } else if (B == 4) {
                        uint4 v0 = wv[u][r][0], v1 = wv[u][r][1];
                        u32 v[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                        for (int k = 0; k < 8; k++) {
                            S = dp4a(v[k] & M4, (u32)xi[2 * k], S);
                            S = dp4a((v[k] >> 4) & M4, (u32)xi[2 * k + 1], S);
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            uint4 v = wv[u][r][k];
                            S = dp4a(v.x, x[k].x, S);
                            S = dp4a(v.y, x[k].y, S);
                            S = dp4a(v.z, x[k].z, S);
                            S = dp4a(v.w, x[k].w, S);
                        }
                    }
                    acc[r][t] = S;
                }
            }
        }
    }
    const int z = B == 2 ? 2 : (B == 4 ? 8 : 0);
#pragma unroll
    for (int t = 0; t < T; t++) {
        if (t >= ntok) break;
#pragma unroll
        for (int r = 0; r < R; r++) {
            int S = warp_sum_i(acc[r][t] - z * sum[t]);
            if (lane == 0 && r0 + r < rows) {
                float v = s_in * sc[r0 + r] * (float)S;
                if (s_out != 0.f) v = fminf(fmaxf(rintf(v / s_out), -128.f), 127.f) * s_out;
                y[(size_t)t * rows + r0 + r] = v;
            }
        }
    }
}
#define QATMVN(name, B, T, U)                                                                                       \
    extern "C" __global__ void name(const uint4* w, const float* sc, int rows, int cols, const uint4* xq,          \
                                    float s_in, float s_out, int ntok, float* y) {                                 \
        qat_mvn<B, T, U>(w, sc, rows, cols, xq, s_in, s_out, ntok, y);                                             \
    }
#define QATMVN_T(B, U) QATMVN(qat_mvn##B##_2_##U, B, 2, U) QATMVN(qat_mvn##B##_4_##U, B, 4, U) QATMVN(qat_mvn##B##_8_##U, B, 8, U)
QATMVN_T(2, 1)
QATMVN_T(2, 2)
QATMVN_T(4, 1)
QATMVN_T(4, 2)
QATMVN_T(8, 1)
QATMVN_T(8, 2)

// Prompt path without Tensor Cores (dp4a, sm_61+): qat_mv for T tokens per block, each weight word read once for all
// of them (same activation layout and integers as qat_mv, so equal to it bit for bit). grid (rows / 32, ntok / T).
template <int B, int T>
__device__ __forceinline__ void qat_bmv(const uint4* __restrict__ w, const float* __restrict__ sc, int rows, int cols,
                                        const uint4* __restrict__ xq, float s_in, float s_out, int ntok,
                                        float* __restrict__ y) {
    const int R = 4;
    const int wpg = B / 2;  // uint4 words per 64 weights
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int r0 = warp * R;
    if (r0 >= rows) return;
    int ng = cols >> 6, t0 = blockIdx.y * T, nt = min(T, ntok - t0);
    xq += (size_t)t0 * (cols >> 4);
    int acc[T][R], sum[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        sum[t] = 0;
#pragma unroll
        for (int r = 0; r < R; r++) acc[t][r] = 0;
    }
    for (int g = lane; g < ng; g += 32) {
        // the group's weights of R rows, decoded once into the 16 words that dp4a pairs with activation word i
        u32 dw[R][16];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint4* wr = w + ((size_t)min(r0 + r, rows - 1) * ng + g) * wpg;
            if (B == 2) {
                uint4 v = __ldg(wr);
                const u32 c[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int k = 0; k < 4; k++)
#pragma unroll
                    for (int m = 0; m < 4; m++) dw[r][4 * k + m] = (c[k] >> (2 * m)) & M2;
            } else if (B == 4) {
                uint4 v0 = __ldg(wr), v1 = __ldg(wr + 1);
                const u32 c[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    dw[r][2 * k] = c[k] & M4;
                    dw[r][2 * k + 1] = (c[k] >> 4) & M4;
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    uint4 v = __ldg(wr + k);
                    dw[r][4 * k] = v.x;
                    dw[r][4 * k + 1] = v.y;
                    dw[r][4 * k + 2] = v.z;
                    dw[r][4 * k + 3] = v.w;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; t++) {
            if (t >= nt) break;
            uint4 x[4];
#pragma unroll
            for (int k = 0; k < 4; k++) x[k] = __ldg(xq + (size_t)t * (cols >> 4) + g * 4 + k);
            const u32* xi = (const u32*)x;
            if (B != 8) {
#pragma unroll
                for (int i = 0; i < 16; i++) sum[t] = dp4a(0x01010101u, xi[i], sum[t]);
            }
#pragma unroll
            for (int r = 0; r < R; r++) {
                int S = acc[t][r];
#pragma unroll
                for (int i = 0; i < 16; i++) S = dp4a(dw[r][i], xi[i], S);
                acc[t][r] = S;
            }
        }
    }
    const int z = B == 2 ? 2 : (B == 4 ? 8 : 0);
#pragma unroll
    for (int t = 0; t < T; t++) {
        if (t >= nt) break;
#pragma unroll
        for (int r = 0; r < R; r++) {
            int S = warp_sum_i(acc[t][r] - z * sum[t]);
            if (lane == 0 && r0 + r < rows) {
                float v = s_in * sc[r0 + r] * (float)S;
                if (s_out != 0.f) v = fminf(fmaxf(rintf(v / s_out), -128.f), 127.f) * s_out;
                y[(size_t)(t0 + t) * rows + r0 + r] = v;
            }
        }
    }
}
#define QATBMV(name, B)                                                                                             \
    extern "C" __global__ void name(const uint4* w, const float* sc, int rows, int cols, const uint4* xq,          \
                                    float s_in, float s_out, int ntok, float* y) {                                 \
        qat_bmv<B, 16>(w, sc, rows, cols, xq, s_in, s_out, ntok, y);                                                \
    }
QATBMV(qat_bmv2, 2)
QATBMV(qat_bmv4, 4)
QATBMV(qat_bmv8, 8)

// Prompt path: Y (ntok x rows) with Tensor Core INT8 mma.sync m16n8k32, each weight read once per 16 tokens. Weights
// are widened in registers to signed int8 (int2: code - 2, int4: code - 8), activations are natural-order int8
// (qat_quant with bits = 8), so the int32 sums are exact and the result equals qat_mv bit for bit.
// Block = NW warps over one MT x 16-row tile and NT x 8 tokens, warps split the 32-column k blocks.
// grid (rows / (16 MT), ntok / (8 NT)), NW * 32 = 128 threads.
template <int B>
__device__ __forceinline__ u32 qat_frag(const unsigned char* __restrict__ row, int i) {  // 4 weights from index 4i
    if (B == 8) return __ldg((const u32*)row + i);
    if (B == 4) {
        u32 h = __ldg((const u16*)row + i);
        u32 v = (h & 0xfu) | ((h & 0xf0u) << 4) | ((h & 0xf00u) << 8) | ((h & 0xf000u) << 12);
        v ^= 0x08080808u;
        return v | (((v >> 3) & 0x01010101u) * 0xf0u);
    }
    u32 h = __ldg(row + i);
    u32 v = (h & 3u) | ((h & 0xcu) << 6) | ((h & 0x30u) << 12) | ((h & 0xc0u) << 18);
    v ^= 0x02020202u;
    return v | (((v >> 1) & 0x01010101u) * 0xfcu);
}
template <int B, int NT, int NW, int MT>
__device__ __forceinline__ void qat_mma(const unsigned char* __restrict__ w, const float* __restrict__ sc, int rows,
                                        int cols, const u32* __restrict__ xq, float s_in, float s_out, int ntok,
                                        float* __restrict__ y) {
    const int RT = 16 * MT;
    // the warps' partial sums are added with shared-memory integer atomics (exact in any order): one buffer, so
    // more blocks fit on a multiprocessor than with one buffer per warp
    __shared__ int red[RT * NT * 8];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, t = lane & 3;
    int nk = cols >> 5, xw = cols >> 2;
    size_t rb = (size_t)cols * B / 8;
    int rbase = blockIdx.x * RT, tok0 = blockIdx.y * NT * 8;
    int c[MT][NT][4];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
            for (int i = 0; i < 4; i++) c[m][n][i] = 0;
    for (int o = threadIdx.x; o < RT * NT * 8; o += NW * 32) red[o] = 0;
    __syncthreads();
    for (int b = warp; b < nk; b += NW) {
        u32 B0[NT], B1[NT];
#pragma unroll
        for (int n = 0; n < NT; n++) {
            int tb = tok0 + n * 8 + gid;
            B0[n] = tb < ntok ? __ldg(xq + (size_t)tb * xw + b * 8 + t) : 0u;
            B1[n] = tb < ntok ? __ldg(xq + (size_t)tb * xw + b * 8 + 4 + t) : 0u;
        }
#pragma unroll
        for (int m = 0; m < MT; m++) {
            const unsigned char* rl = w + (size_t)min(rbase + m * 16 + gid, rows - 1) * rb + (size_t)b * 4 * B;
            const unsigned char* rh = w + (size_t)min(rbase + m * 16 + gid + 8, rows - 1) * rb + (size_t)b * 4 * B;
            u32 a0 = qat_frag<B>(rl, t), a1 = qat_frag<B>(rh, t);
            u32 a2 = qat_frag<B>(rl, 4 + t), a3 = qat_frag<B>(rh, 4 + t);
#pragma unroll
            for (int n = 0; n < NT; n++) mma_s8(c[m][n], a0, a1, a2, a3, B0[n], B1[n]);
        }
    }
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int n = 0; n < NT; n++) {
            int col = (n * 8 + 2 * t) * RT, r = m * 16 + gid;
            atomicAdd(&red[col + r], c[m][n][0]);
            atomicAdd(&red[col + RT + r], c[m][n][1]);
            atomicAdd(&red[col + r + 8], c[m][n][2]);
            atomicAdd(&red[col + RT + r + 8], c[m][n][3]);
        }
    __syncthreads();
    for (int o = threadIdx.x; o < RT * NT * 8; o += NW * 32) {
        int S = red[o];
        int tok = tok0 + o / RT, row = rbase + o % RT;
        if (tok < ntok && row < rows) {
            float v = s_in * sc[row] * (float)S;
            if (s_out != 0.f) v = fminf(fmaxf(rintf(v / s_out), -128.f), 127.f) * s_out;
            y[(size_t)tok * rows + row] = v;
        }
    }
}
#define QATMMA(name, B, NT)                                                                                         \
    extern "C" __global__ void name(const unsigned char* w, const float* sc, int rows, int cols, const u32* xq,     \
                                    float s_in, float s_out, int ntok, float* y) {                                  \
        qat_mma<B, NT, 4, 2>(w, sc, rows, cols, xq, s_in, s_out, ntok, y);                                          \
    }
QATMMA(qat_mma2_n8, 2, 1)
QATMMA(qat_mma4_n8, 4, 1)
QATMMA(qat_mma8_n8, 8, 1)
QATMMA(qat_mma2_n16, 2, 2)
QATMMA(qat_mma4_n16, 4, 2)
QATMMA(qat_mma8_n16, 8, 2)
QATMMA(qat_mma2_n32, 2, 4)
QATMMA(qat_mma4_n32, 4, 4)
QATMMA(qat_mma8_n32, 8, 4)
QATMMA(qat_mma2_n64, 2, 8)
QATMMA(qat_mma4_n64, 4, 8)
QATMMA(qat_mma8_n64, 8, 8)

// Prompt path for 64+ tokens (sm_80+, cols % 64 == 0): the same integer products, as a tiled GEMM. A block = 4 warps
// on 64 rows x 64 tokens (warp = 32 x 32); weight and activation tiles of 64 columns stream through shared memory
// (cp.async, QG_ST stages), so many loads are in flight instead of one k block per warp. Exact int32 sums: equal to
// qat_mma / qat_mv bit for bit. grid (rows / 64, ntok / 64), 128 threads.
#define QG_ST 3
template <int B>
__device__ __forceinline__ u32 qat_frag_s(const unsigned char* row, int i) {  // qat_frag from shared memory
    if (B == 8) return *((const u32*)row + i);
    if (B == 4) {
        u32 h = *((const u16*)row + i);
        u32 v = (h & 0xfu) | ((h & 0xf0u) << 4) | ((h & 0xf00u) << 8) | ((h & 0xf000u) << 12);
        v ^= 0x08080808u;
        return v | (((v >> 3) & 0x01010101u) * 0xf0u);
    }
    u32 h = row[i];
    u32 v = (h & 3u) | ((h & 0xcu) << 6) | ((h & 0x30u) << 12) | ((h & 0xc0u) << 18);
    v ^= 0x02020202u;
    return v | (((v >> 1) & 0x01010101u) * 0xfcu);
}
template <int B>
__device__ __forceinline__ void qat_gemm(const unsigned char* __restrict__ w, const float* __restrict__ sc, int rows,
                                         int cols, const unsigned char* __restrict__ xq, float s_in, float s_out,
                                         int ntok, float* __restrict__ y) {
    constexpr int WS = 8 * B + (B == 8 ? 16 : 0);  // weight tile row stride (bytes): 64 weights, padded for int8
    constexpr int AS = 80;                         // activation tile row stride: 64 bytes + 16 (no bank conflicts)
    __shared__ __align__(16) unsigned char wt[QG_ST][64 * WS];
    __shared__ __align__(16) unsigned char at[QG_ST][64 * AS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const int r0 = blockIdx.x * 64, tok0 = blockIdx.y * 64;
    const size_t rb = (size_t)cols * B / 8;
    const int nks = cols >> 6;
    auto load = [&](int ks, int slot) {
        if (ks < nks) {
            for (int c = tid; c < 64 * (B / 2); c += 128) {
                int r = c / (B / 2), part = c % (B / 2);
                cp_async16(&wt[slot][r * WS + part * 16], w + (size_t)min(r0 + r, rows - 1) * rb + (size_t)ks * 8 * B + part * 16);
            }
            for (int c = tid; c < 64 * 4; c += 128) {
                int r = c >> 2, part = c & 3;
                cp_async16(&at[slot][r * AS + part * 16], xq + (size_t)min(tok0 + r, ntok - 1) * cols + (size_t)ks * 64 + part * 16);
            }
        }
        cp_commit();
    };
    int c[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int n = 0; n < 4; n++) c[m][n][0] = c[m][n][1] = c[m][n][2] = c[m][n][3] = 0;
#pragma unroll
    for (int s = 0; s < QG_ST - 1; s++) load(s, s);
    for (int ks = 0; ks < nks; ks++) {
        cp_wait<QG_ST - 2>();
        __syncthreads();
        load(ks + QG_ST - 1, (ks + QG_ST - 1) % QG_ST);
        const unsigned char* ws = wt[ks % QG_ST];
        const unsigned char* as = at[ks % QG_ST];
#pragma unroll
        for (int j = 0; j < 2; j++) {  // two k32 steps per tile
            u32 b0[4], b1[4];
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const unsigned char* ar = as + (wn * 32 + n * 8 + gid) * AS + j * 32;
                b0[n] = *(const u32*)(ar + 4 * t);
                b1[n] = *(const u32*)(ar + 16 + 4 * t);
            }
#pragma unroll
            for (int m = 0; m < 2; m++) {
                const unsigned char* rl = ws + (wm * 32 + m * 16 + gid) * WS + j * 4 * B;
                const unsigned char* rh = rl + 8 * WS;
                u32 a0 = qat_frag_s<B>(rl, t), a1 = qat_frag_s<B>(rh, t);
                u32 a2 = qat_frag_s<B>(rl, 4 + t), a3 = qat_frag_s<B>(rh, 4 + t);
#pragma unroll
                for (int n = 0; n < 4; n++) mma_s8(c[m][n], a0, a1, a2, a3, b0[n], b1[n]);
            }
        }
    }
    cp_wait<0>();
#pragma unroll
    for (int m = 0; m < 2; m++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int row = r0 + wm * 32 + m * 16 + gid + 8 * h;
            if (row >= rows) continue;
            const float f = s_in * sc[row];
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int tok = tok0 + wn * 32 + n * 8 + 2 * t + e;
                    if (tok >= ntok) continue;
                    float v = f * (float)c[m][n][2 * h + e];  // = s_in * sc[row] * S, as qat_mma
                    if (s_out != 0.f) v = fminf(fmaxf(rintf(v / s_out), -128.f), 127.f) * s_out;
                    y[(size_t)tok * rows + row] = v;
                }
        }
}
#define QATGEMM(name, B)                                                                                            \
    extern "C" __global__ void __launch_bounds__(128) name(const unsigned char* w, const float* sc, int rows,      \
                                                           int cols, const unsigned char* xq, float s_in,          \
                                                           float s_out, int ntok, float* y) {                      \
        qat_gemm<B>(w, sc, rows, cols, xq, s_in, s_out, ntok, y);                                                   \
    }
QATGEMM(qat_gemm2, 2)
QATGEMM(qat_gemm4, 4)
QATGEMM(qat_gemm8, 8)

// int2 matrix on f32 activations (the tied output head), integer form: each token's activations are split into three
// signed int8 digits of q = round(x / s), |q| <= 127 * 65536 (finer than the f32 accumulation they replace), so the
// product is dp4a on the packed codes, exact in q. xq holds ntok x 3 x cols digit bytes (P16 layout, digits high,
// middle, low), followed by one QatHeadMeta per token.
struct QatHeadMeta {
    long long sum;  // sum of q, for the zero point 2
    float s, pad;
};
// grid ntok, 256 threads
extern "C" __global__ void qat_head_q(const float* __restrict__ x, int cols, int ntok, i8* __restrict__ xq) {
    __shared__ float red[8];
    __shared__ long long sred[8];
    int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* xt = x + (size_t)t * cols;
    float mx = 0.f;
    for (int i = threadIdx.x; i < cols; i += 256) mx = fmaxf(mx, fabsf(xt[i]));
    mx = warp_max(mx);
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    mx = 0.f;
    for (int k = 0; k < 8; k++) mx = fmaxf(mx, red[k]);
    float s = mx > 0.f ? mx / 8323000.f : 1.f, inv = 1.f / s;
    i8* o = xq + (size_t)t * 3 * cols;
    long long sum = 0;
    for (int i = threadIdx.x; i < cols; i += 256) {
        int q = (int)rintf(xt[i] * inv);
        sum += q;
        int lo = ((q + 128) & 255) - 128;
        int q1 = (q - lo) >> 8;
        int mid = ((q1 + 128) & 255) - 128;
        int d = (i & ~15) | ((i & 3) << 2) | ((i >> 2) & 3);
        o[d] = (i8)((q1 - mid) >> 8);
        o[cols + d] = (i8)mid;
        o[2 * cols + d] = (i8)lo;
    }
    // (a warp sums at most cols / 8 values of 23 bits: reduce in 64 bit across lanes through shared memory)
    __shared__ long long part[256];
    part[threadIdx.x] = sum;
    __syncthreads();
    if (lane == 0) {
        long long v = 0;
        for (int k = 0; k < 32; k++) v += part[warp * 32 + k];
        sred[warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        long long v = 0;
        for (int k = 0; k < 8; k++) v += sred[k];
        QatHeadMeta* meta = (QatHeadMeta*)(xq + (size_t)ntok * 3 * cols);
        meta[t].sum = v;
        meta[t].s = s;
    }
}
// R = 4 rows per warp share the activation loads, lane = 16-weight word; grid (rows / 32, ntok), 256 threads
extern "C" __global__ void qat_head(const u32* __restrict__ w, const float* __restrict__ sc, int rows, int cols,
                                    const i8* __restrict__ xq, int ntok, float* __restrict__ y) {
    const int R = 4;
    int r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R, lane = threadIdx.x & 31;
    if (r0 >= rows) return;
    int nw = cols >> 4, t = blockIdx.y;
    const uint4* x = (const uint4*)(xq + (size_t)t * 3 * cols);
    int acc[R][3];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r][0] = acc[r][1] = acc[r][2] = 0;
    for (int i = lane; i < nw; i += 32) {
        uint4 xh = __ldg(x + i), xm = __ldg(x + nw + i), xl = __ldg(x + 2 * nw + i);
#pragma unroll
        for (int r = 0; r < R; r++) {
            u32 v = __ldg(w + (size_t)min(r0 + r, rows - 1) * nw + i);
            acc[r][0] = dot16(v, xh, acc[r][0]);
            acc[r][1] = dot16(v, xm, acc[r][1]);
            acc[r][2] = dot16(v, xl, acc[r][2]);
        }
    }
    const QatHeadMeta* meta = (const QatHeadMeta*)(xq + (size_t)ntok * 3 * cols);
#pragma unroll
    for (int r = 0; r < R; r++) {
        int h = warp_sum_i(acc[r][0]), m = warp_sum_i(acc[r][1]), l = warp_sum_i(acc[r][2]);
        if (lane == 0 && r0 + r < rows) {
            long long S = (long long)h * 65536 + (long long)m * 256 + l - 2 * meta[t].sum;
            y[(size_t)t * rows + r0 + r] = (float)S * meta[t].s * sc[r0 + r];
        }
    }
}
