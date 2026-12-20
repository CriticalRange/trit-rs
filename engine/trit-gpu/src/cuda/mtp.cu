
// ------------------------------------------------------------------------------------------------------------
// Gemma 4 multi-token-prediction drafter ("assistant" model): bf16 weights, one token per step. The layers reuse the
// kernels of g4.cu (norm, norm_add, head_norm, gelu_mul, attention); these are what is specific to the drafter.
__device__ __forceinline__ float bf2f(unsigned h) { return __uint_as_float(h << 16); }

// y[r] = sum_c w[r][c] * x[c], w bf16 (rows x cols, cols % 256 == 0); one warp per row, 16-byte loads
extern "C" __global__ void mtp_matvec(const unsigned short* __restrict__ w, int rows, int cols,
                                      const float* __restrict__ x, float* __restrict__ y) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const uint4* wr = (const uint4*)(w + (size_t)warp * cols);
    float acc = 0.f;
    for (int i = lane; i < (cols >> 3); i += 32) {
        const uint4 v = __ldg(wr + i);
        const float* xp = x + i * 8;
        acc += bf2f(v.x & 0xffffu) * xp[0] + bf2f(v.x >> 16) * xp[1] + bf2f(v.y & 0xffffu) * xp[2] + bf2f(v.y >> 16) * xp[3] +
               bf2f(v.z & 0xffffu) * xp[4] + bf2f(v.z >> 16) * xp[5] + bf2f(v.w & 0xffffu) * xp[6] + bf2f(v.w >> 16) * xp[7];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[warp] = acc;
}

// the k largest of 2048 values (ties: lower index first), best first; one block of 1024 threads
extern "C" __global__ void mtp_topk(const float* __restrict__ v, int k, int* __restrict__ out) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    const int tid = threadIdx.x;
    float a = v[tid], b = v[tid + 1024];
    for (int r = 0; r < k; r++) {
        const bool first = a >= b;
        sv[tid] = first ? a : b;
        si[tid] = first ? tid : tid + 1024;
        __syncthreads();
        for (int s = 512; s > 0; s >>= 1) {
            if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
            __syncthreads();
        }
        const int w = si[0];
        if (tid == 0) out[r] = w;
        if (w == tid) a = -INFINITY;
        if (w == tid + 1024) b = -INFINITY;
        __syncthreads();
    }
}

// logits of the candidate tokens: cluster c = sel[j / per], token = order[c * per + j % per], logit = h . embed[token];
// one warp per candidate, rows of 256 bf16
extern "C" __global__ void mtp_cand(const unsigned short* __restrict__ embed, const int* __restrict__ order,
                                    const int* __restrict__ sel, const float* __restrict__ h, int per, int ncand,
                                    float* __restrict__ cl, int* __restrict__ ct) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= ncand) return;
    const int tok = order[sel[warp / per] * per + warp % per];
    const uint4 v = __ldg((const uint4*)(embed + (size_t)tok * 256) + lane);
    const float* hp = h + lane * 8;
    float acc = bf2f(v.x & 0xffffu) * hp[0] + bf2f(v.x >> 16) * hp[1] + bf2f(v.y & 0xffffu) * hp[2] + bf2f(v.y >> 16) * hp[3] +
                bf2f(v.z & 0xffffu) * hp[4] + bf2f(v.z >> 16) * hp[5] + bf2f(v.w & 0xffffu) * hp[6] + bf2f(v.w >> 16) * hp[7];
    acc = warp_sum(acc);
    if (lane == 0) {
        cl[warp] = acc;
        ct[warp] = tok;
    }
}

// the best candidate (ties: lower token id); one block of 1024 threads
// also the softmax probability of the best candidate among the candidates: how sure the drafter is
extern "C" __global__ void mtp_argmax(const float* __restrict__ cl, const int* __restrict__ ct, int n, int* __restrict__ out, float* __restrict__ conf) {
    __shared__ float sv[1024];
    __shared__ int st[1024];
    const int tid = threadIdx.x;
    float best = -INFINITY;
    int tok = 0x7fffffff;
    for (int i = tid; i < n; i += 1024) {
        if (cl[i] > best || (cl[i] == best && ct[i] < tok)) {
            best = cl[i];
            tok = ct[i];
        }
    }
    sv[tid] = best;
    st[tid] = tok;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && st[tid + s] < st[tid]))) {
            sv[tid] = sv[tid + s];
            st[tid] = st[tid + s];
        }
        __syncthreads();
    }
    __shared__ float top;
    if (tid == 0) {
        out[0] = st[0];
        top = sv[0];
    }
    __syncthreads();
    float sum = 0.f;
    for (int i = tid; i < n; i += 1024) sum += __expf(cl[i] - top);
    sv[tid] = sum;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (tid < s) sv[tid] += sv[tid + s];
        __syncthreads();
    }
    if (tid == 0) conf[0] = 1.f / sv[0];
}
