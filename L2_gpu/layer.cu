// The whole transformer layer on one GPU (the T4), in three versions, checked against the golden file.
//
//   nvcc -O3 -arch=sm_75 L2_gpu/layer.cu -o bin/layer_gpu
//   bin/layer_gpu data/golden_T128.bin                          # small: checks EVERY op against a CPU reference
//   bin/layer_gpu data/golden_T1024.bin results/T4_layer.json   # full size: checks the output, times every op
//
//   g0_fp32_simple  the obvious way: a shared-memory-tiled matmul, then separate passes for bias / GELU / residual;
//                   attention writes the full H x T x T score matrix to DRAM (48 MB at T = 1024), softmaxes it in
//                   place, and reads it back for P V.
//   g1_fp32_fused   the register-tiled matmul of L1_roofline/cuda/gemm.cu (k2) with bias, GELU and the residual
//                   applied in its epilogue, and FlashAttention: scores live in registers, never in DRAM.
//   g2_fp16_tc      FP16 tensor cores (WMMA, FP32 accumulate) for every matmul AND inside FlashAttention (S = Q K^T and
//                   O += P V on tensor cores, the online softmax in FP32). Activations between ops are FP16, except
//                   the residual stream h and the output, which stay FP32. Weights are converted to FP16 once, untimed.
//   g3_fp16_flash2  g2 with attention reworked after the first T4 run (see flash_wmma2): occupancy, O in fragments,
//                   heavy tiles first.
//   g4_fp16_gemm2   g3 with the matmuls reworked after the second run (see gemm_wmma_db): double buffering, 64 x 32
//                   warp tiles.
//
// Shapes are those of spec/layer.py: d = 768, H = 12 (head dim 64), F = 3072; T must be a multiple of 128.
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "../L1_roofline/cuda/common.cuh"
#include "ref.h"
using namespace nvcuda;

enum { ACT_NONE, ACT_GELU };

__device__ __forceinline__ float gelu(float v) {
    return 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
}
__device__ __forceinline__ void put(float *p, float v) { *p = v; }
__device__ __forceinline__ void put(half *p, float v) { *p = __float2half(v); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ------------------------------------------------------------------------------------------------ LayerNorm
// One warp per row (8 rows per 256-thread block); two passes over the row for mean and variance. Output FP32 or FP16.
template <class OutT>
__global__ void layernorm(const float *x, const float *g, const float *b, OutT *y, int T, int d) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= T) return;
    const float *xr = x + (size_t)row * d;
    float s = 0;
    for (int j = lane; j < d; j += 32) s += xr[j];
    float mu = warp_sum(s) / d, v = 0;
    for (int j = lane; j < d; j += 32) v += (xr[j] - mu) * (xr[j] - mu);
    float r = rsqrtf(warp_sum(v) / d + 1e-5f);
    for (int j = lane; j < d; j += 32) put(&y[(size_t)row * d + j], (xr[j] - mu) * r * g[j] + b[j]);
}

// ------------------------------------------------------------------------------------------------ g0 kernels
// C = A B with 32 x 32 shared-memory tiles (k1 of the GEMM ladder). M, N, K multiples of 32.
__global__ void gemm_smem(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[32][32], Bs[32][33];
    int tx = threadIdx.x, ty = threadIdx.y, row = blockIdx.y * 32 + ty, col = blockIdx.x * 32 + tx;
    float s = 0;
    for (int k0 = 0; k0 < K; k0 += 32) {
        As[ty][tx] = A[(size_t)row * K + k0 + tx];
        Bs[ty][tx] = B[(size_t)(k0 + ty) * N + col];
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 32; k++) s += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[(size_t)row * N + col] = s;
}

// C = act(C + bias) + res, one thread per element: a separate full pass over C.
__global__ void epilogue(float *C, const float *bias, int act, const float *res, int M, int N) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)M * N) return;
    float v = C[i] + bias[i % N];
    if (act == ACT_GELU) v = gelu(v);
    if (res) v += res[i];
    C[i] = v;
}

// S[h][i][j] = q_i . k_j / sqrt(dh) for j <= i, -inf above the diagonal. One thread per score.
__global__ void attn_scores(const float *qkv, float *S, int T, int d, int dh) {
    int j = blockIdx.x * 32 + threadIdx.x, i = blockIdx.y * 8 + threadIdx.y, h = blockIdx.z, ld = 3 * d;
    float s = -INFINITY;
    if (j <= i) {
        const float *q = qkv + (size_t)i * ld + h * dh, *k = qkv + (size_t)j * ld + d + h * dh;
        s = 0;
        for (int c = 0; c < dh; c++) s += q[c] * k[c];
        s *= rsqrtf((float)dh);
    }
    S[((size_t)h * T + i) * T + j] = s;
}

// Row softmax in place, one warp per (head, row); masked entries become exactly 0.
__global__ void softmax_rows(float *S, int rows, int T) {
    int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= rows) return;
    float *s = S + (size_t)r * T, mx = -INFINITY, sum = 0;
    for (int j = lane; j < T; j += 32) mx = fmaxf(mx, s[j]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    for (int j = lane; j < T; j += 32) sum += expf(s[j] - mx);
    float inv = 1.0f / warp_sum(sum);
    for (int j = lane; j < T; j += 32) s[j] = expf(s[j] - mx) * inv;
}

// out[i][h*dh + c] = sum_j P[h][i][j] V[j][h*dh + c]. One block per (row, head), one thread per c.
__global__ void attn_pv(const float *S, const float *qkv, float *out, int T, int d, int dh) {
    int i = blockIdx.x, h = blockIdx.y, c = threadIdx.x, ld = 3 * d;
    const float *p = S + ((size_t)h * T + i) * T;
    float o = 0;
    for (int j = 0; j <= i; j++) o += p[j] * qkv[(size_t)j * ld + 2 * d + h * dh + c];
    out[(size_t)i * d + h * dh + c] = o;
}

// ------------------------------------------------------------------------------------------------ g1 kernels
// k2_regtile from the GEMM ladder (128 x 128 block tile, 8 x 8 outputs per thread) plus a fused epilogue:
// C = act(A B + bias) + res, written once. M, N multiples of 128, K a multiple of 8.
constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
__global__ void __launch_bounds__(256) gemm_reg(const float *A, const float *B, float *C, int M, int N, int K,
                                                const float *bias, int act, const float *res) {
    __shared__ float As[BK][BM], Bs[BK][BN];
    int tid = threadIdx.x, tr = tid / 16, tc = tid % 16;
    int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    float acc[TM][TN] = {};
    float ra[TM], rb[TN];
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int idx = tid + i * 256;
            As[idx % BK][idx / BK] = A[(size_t)(bm + idx / BK) * K + k0 + idx % BK];
            Bs[idx / BN][idx % BN] = B[(size_t)(k0 + idx / BN) * N + bn + idx % BN];
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; k++) {
#pragma unroll
            for (int i = 0; i < TM; i++) ra[i] = As[k][tr * TM + i];
#pragma unroll
            for (int j = 0; j < TN; j++) rb[j] = Bs[k][tc * TN + j];
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] += ra[i] * rb[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; i++) {
        size_t row = bm + tr * TM + i;
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
            int col = bn + tc * TN + j;
            float v[4];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                v[u] = acc[i][j + u] + bias[col + u];
                if (act == ACT_GELU) v[u] = gelu(v[u]);
                if (res) v[u] += res[row * N + col + u];
            }
            *(float4 *)&C[row * N + col] = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}

// FlashAttention in FP32, head dim 64. Block = 64 threads = 64 query rows of one head; each thread keeps its query
// row and output row in registers (64 + 64 floats). Key/value tiles of 64 rows are staged in shared memory; for each
// group of 16 keys the thread computes 16 scores, updates its running max m and sum l (online softmax), rescales its
// output once and adds p V. Causal: only key tiles up to the query tile are visited.
__global__ void __launch_bounds__(64) flash_fp32(const float *qkv, float *out, int T, int d) {
    constexpr int DH = 64, KT = 64, G = 16;
    __shared__ float Ks[KT][DH], Vs[KT][DH];
    int qt = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, i = qt * 64 + tid, ld = 3 * d;
    float q[DH], o[DH], m = -INFINITY, l = 0;
    const float scale = 0.125f;  // 1 / sqrt(64)
#pragma unroll
    for (int c = 0; c < DH; c++) q[c] = qkv[(size_t)i * ld + h * DH + c] * scale, o[c] = 0;
    for (int kt = 0; kt <= qt; kt++) {
        __syncthreads();
        for (int idx = tid; idx < KT * DH; idx += 64) {
            int r = idx / DH, c = idx % DH;
            size_t src = (size_t)(kt * KT + r) * ld + h * DH + c;
            Ks[r][c] = qkv[src + d];
            Vs[r][c] = qkv[src + 2 * d];
        }
        __syncthreads();
        for (int jj = 0; jj < KT; jj += G) {
            float s[G], mt = -INFINITY;
#pragma unroll
            for (int u = 0; u < G; u++) {
                float acc = 0;
#pragma unroll
                for (int c = 0; c < DH; c++) acc += q[c] * Ks[jj + u][c];
                s[u] = kt * KT + jj + u <= i ? acc : -INFINITY;
                mt = fmaxf(mt, s[u]);
            }
            float mnew = fmaxf(m, mt);
            if (mnew == -INFINITY) continue;  // every key so far masked (cannot happen for key 0, kept for safety)
            float alpha = __expf(m - mnew), psum = 0;
#pragma unroll
            for (int u = 0; u < G; u++) psum += s[u] = __expf(s[u] - mnew);
            l = l * alpha + psum;
            m = mnew;
#pragma unroll
            for (int c = 0; c < DH; c++) {
                float acc = o[c] * alpha;
#pragma unroll
                for (int u = 0; u < G; u++) acc += s[u] * Vs[jj + u][c];
                o[c] = acc;
            }
        }
    }
    float inv = 1.0f / l;
#pragma unroll
    for (int c = 0; c < DH; c++) out[(size_t)i * d + h * DH + c] = o[c] * inv;
}

// ------------------------------------------------------------------------------------------------ g2 kernels
// k3_wmma from the GEMM ladder (64 x 64 block tile, 4 warps, FP16 in, FP32 accumulate) plus a fused epilogue: the
// accumulators go through shared memory once so each element can get bias, GELU and the residual, and is written as
// FP16 (input of the next matmul) or FP32 (the residual stream). M, N multiples of 64, K a multiple of 32.
constexpr int WM = 64, WN = 64, WK = 32, PAD = 8;
template <class OutT>
__global__ void __launch_bounds__(128) gemm_wmma(const half *A, const half *B, OutT *C, int M, int N, int K,
                                                 const float *bias, int act, const float *res) {
    __shared__ __align__(32) half As[WM][WK + PAD];
    __shared__ __align__(32) half Bs[WK][WN + PAD];
    __shared__ __align__(32) float Cs[WM][WN + 4];
    int tid = threadIdx.x, warp = tid / 32, wy = warp / 2, wx = warp % 2;
    int bm = blockIdx.y * WM, bn = blockIdx.x * WN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += WK) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int idx = tid + i * 128;
            int ar = idx / 4, ac = idx % 4 * 8;
            *(int4 *)&As[ar][ac] = *(const int4 *)&A[(size_t)(bm + ar) * K + k0 + ac];
            int br = idx / 8, bc = idx % 8 * 8;
            *(int4 *)&Bs[br][bc] = *(const int4 *)&B[(size_t)(k0 + br) * N + bn + bc];
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < WK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf[2];
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(af[i], &As[wy * 32 + i * 16][kk], WK + PAD);
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(bf[j], &Bs[kk][wx * 32 + j * 16], WN + PAD);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            wmma::store_matrix_sync(&Cs[wy * 32 + i * 16][wx * 32 + j * 16], acc[i][j], WN + 4, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < WM * WN; idx += 128) {  // consecutive threads -> consecutive columns: coalesced
        int r = idx / WN, c = idx % WN;
        size_t g = (size_t)(bm + r) * N + bn + c;
        float v = Cs[r][c] + bias[bn + c];
        if (act == ACT_GELU) v = gelu(v);
        if (res) v += res[g];
        put(&C[g], v);
    }
}

// g4: the matmul reworked after the second T4 run (our WMMA matmuls at 9-14 TFLOP/s, cuBLAS at 24-32 on the same
// shapes). Two changes to gemm_wmma:
//  1. Double buffering. Each thread loads the NEXT k-tile from global memory into registers before the tensor cores
//     work on the current one, then stores it into the other shared-memory buffer. Loads and math overlap, and there
//     is one __syncthreads per k-step instead of two. (sm_75 has no cp.async, so the prefetch goes through registers.)
//  2. Larger warp tiles: 128 x 64 per block, 64 x 32 per warp (4 x 2 fragments). A warp now does 8 MMAs per 6
//     fragment loads instead of 4 per 4.
// The epilogue reuses the dead tile buffers: each warp stages 16 x 32 of its results at a time, and 32 lanes write one
// row of 32 consecutive columns, so stores stay coalesced. M a multiple of 128, N of 64, K of 32.
constexpr int GM = 128, GN = 64, GK = 32, GPAD = 8;
constexpr int GA_EL = GM * (GK + GPAD), GB_EL = GK * (GN + GPAD);
template <class OutT>
__global__ void __launch_bounds__(128) gemm_wmma_db(const half *A, const half *B, OutT *C, int M, int N, int K,
                                                    const float *bias, int act, const float *res) {
    __shared__ __align__(32) half smem[2 * GA_EL + 2 * GB_EL];
    auto As = [&](int buf, int r, int c) -> half * { return smem + buf * GA_EL + r * (GK + GPAD) + c; };
    auto Bs = [&](int buf, int r, int c) -> half * { return smem + 2 * GA_EL + buf * GB_EL + r * (GN + GPAD) + c; };
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, wy = warp / 2, wx = warp % 2;
    int bm = blockIdx.y * GM, bn = blockIdx.x * GN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);

    // The next tile, in flight in registers: A is 128 x 32 (4 int4 per thread), B is 32 x 64 (2 per thread).
    // Written out inline, loaded with __ldg: plain int4 struct copies went through a 96-byte stack frame (clang).
    int4 ra0, ra1, ra2, ra3, rb0, rb1;
    const int ar = tid / 4, ac = tid % 4 * 8, br = tid / 8, bc = tid % 8 * 8;  // rows ar + 32i, br + 16i
#define G4_LOAD(k0)                                                                                                    \
    ra0 = __ldg((const int4 *)&A[(size_t)(bm + ar) * K + (k0) + ac]);                                                  \
    ra1 = __ldg((const int4 *)&A[(size_t)(bm + ar + 32) * K + (k0) + ac]);                                             \
    ra2 = __ldg((const int4 *)&A[(size_t)(bm + ar + 64) * K + (k0) + ac]);                                             \
    ra3 = __ldg((const int4 *)&A[(size_t)(bm + ar + 96) * K + (k0) + ac]);                                             \
    rb0 = __ldg((const int4 *)&B[(size_t)((k0) + br) * N + bn + bc]);                                                  \
    rb1 = __ldg((const int4 *)&B[(size_t)((k0) + br + 16) * N + bn + bc]);
#define G4_STORE(buf)                                                                                                  \
    *(int4 *)As(buf, ar, ac) = ra0;                                                                                    \
    *(int4 *)As(buf, ar + 32, ac) = ra1;                                                                               \
    *(int4 *)As(buf, ar + 64, ac) = ra2;                                                                               \
    *(int4 *)As(buf, ar + 96, ac) = ra3;                                                                               \
    *(int4 *)Bs(buf, br, bc) = rb0;                                                                                    \
    *(int4 *)Bs(buf, br + 16, bc) = rb1;

    int nk = K / GK;
    G4_LOAD(0)
    G4_STORE(0)
    __syncthreads();
    for (int t = 0; t < nk; t++) {
        int buf = t & 1;
        if (t + 1 < nk) {  // issued now, used after the math below
            G4_LOAD((t + 1) * GK)
        }
#pragma unroll
        for (int kk = 0; kk < GK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf[2];
#pragma unroll
            for (int i = 0; i < 4; i++) wmma::load_matrix_sync(af[i], As(buf, wy * 64 + i * 16, kk), GK + GPAD);
#pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(bf[j], Bs(buf, kk, wx * 32 + j * 16), GN + GPAD);
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        // Safe with one barrier: buf ^ 1 was last read in step t - 1, and the barrier at the end of t - 1 is behind us.
        if (t + 1 < nk) {
            G4_STORE(buf ^ 1)
        }
        __syncthreads();
    }
#undef G4_LOAD
#undef G4_STORE

    constexpr int LDS = 32 + 4;
    float *S = reinterpret_cast<float *>(smem) + warp * 16 * LDS;  // 4 warps x 2.3 KB, inside the dead A buffers
    int col = bn + wx * 32 + lane;
    float b = bias[col];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        wmma::store_matrix_sync(S, acc[i][0], LDS, wmma::mem_row_major);
        wmma::store_matrix_sync(S + 16, acc[i][1], LDS, wmma::mem_row_major);
        __syncwarp();
#pragma unroll 4
        for (int r = 0; r < 16; r++) {
            size_t g = (size_t)(bm + wy * 64 + i * 16 + r) * N + col;
            float v = S[r * LDS + lane] + b;
            if (act == ACT_GELU) v = gelu(v);
            if (res) v += res[g];
            put(&C[g], v);
        }
        __syncwarp();
    }
}

// FlashAttention on tensor cores, head dim 64. Block = 4 warps = 64 query rows of one head; warp w owns rows
// 16w..16w+15. Per 64-key tile:  S (16 x 64) = Q K^T on tensor cores -> shared memory; the online softmax in FP32,
// two lanes per row (32 columns each); P as FP16 -> shared memory; P V (16 x 64) on tensor cores -> shared memory;
// each lane adds its half-row into the output it keeps in registers. Q stays in registers as 4 WMMA fragments.
__global__ void __launch_bounds__(128) flash_wmma(const half *qkv, half *out, int T, int d) {
    constexpr int DH = 64, KT = 64;
    __shared__ __align__(32) half Ks[KT * DH], Vs[KT * DH];
    __shared__ __align__(32) float Ss[4][16 * KT];
    __shared__ __align__(32) half Ps[4][16 * KT];
    int qt = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, w = tid / 32, lane = tid % 32, ld = 3 * d;
    int q0 = qt * 64 + w * 16, r = lane / 2, c0 = (lane % 2) * 32, i = q0 + r;
    const float scale = 0.125f;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa[4];
    for (int k = 0; k < 4; k++) wmma::load_matrix_sync(qa[k], qkv + (size_t)q0 * ld + h * DH + k * 16, ld);
    float o[32], m = -INFINITY, l = 0;
#pragma unroll
    for (int c = 0; c < 32; c++) o[c] = 0;
    float *S = Ss[w];
    half *P = Ps[w];

    for (int kt = 0; kt <= qt; kt++) {
        __syncthreads();  // everyone is done with the previous K/V tile
#pragma unroll
        for (int u = 0; u < 4; u++) {  // 64 rows x 8 int4 per tensor; 128 threads x 4
            int idx = tid + u * 128, row = idx / 8, c8 = idx % 8 * 8;
            size_t src = (size_t)(kt * KT + row) * ld + h * DH + c8;
            *(int4 *)&Ks[row * DH + c8] = *(const int4 *)&qkv[src + d];
            *(int4 *)&Vs[row * DH + c8] = *(const int4 *)&qkv[src + 2 * d];
        }
        __syncthreads();
        // S = Q K^T: B(k = dim, n = key) = K[key][dim], i.e. K stored row-major is K^T column-major.
        for (int n = 0; n < 4; n++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int k = 0; k < 4; k++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
                wmma::load_matrix_sync(kb, &Ks[(n * 16) * DH + k * 16], DH);
                wmma::mma_sync(acc, qa[k], kb, acc);
            }
            wmma::store_matrix_sync(&S[n * 16], acc, KT, wmma::mem_row_major);
        }
        __syncwarp();
        // Online softmax for row r, columns c0..c0+31; the two lanes of a row combine via shuffles.
        float s[32], mx = -INFINITY;
#pragma unroll
        for (int c = 0; c < 32; c++) {
            int j = kt * KT + c0 + c;
            s[c] = j <= i ? S[r * KT + c0 + c] * scale : -INFINITY;
            mx = fmaxf(mx, s[c]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        float mnew = fmaxf(m, mx);  // finite: key 0 is visible to every row in tile 0
        float alpha = __expf(m - mnew), psum = 0;
#pragma unroll
        for (int c = 0; c < 32; c++) {
            float p = __expf(s[c] - mnew);
            psum += p;
            P[r * KT + c0 + c] = __float2half(p);
            o[c] *= alpha;
        }
        psum += __shfl_xor_sync(0xffffffffu, psum, 1);
        l = l * alpha + psum;
        m = mnew;
        __syncwarp();
        // O_tile = P V on tensor cores, through shared memory (reusing S), added into the registers.
        for (int n = 0; n < 4; n++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int k = 0; k < 4; k++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
                wmma::load_matrix_sync(pa, &P[k * 16], KT);
                wmma::load_matrix_sync(vb, &Vs[(k * 16) * DH + n * 16], DH);
                wmma::mma_sync(acc, pa, vb, acc);
            }
            wmma::store_matrix_sync(&S[n * 16], acc, KT, wmma::mem_row_major);
        }
        __syncwarp();
#pragma unroll
        for (int c = 0; c < 32; c++) o[c] += S[r * KT + c0 + c];
        __syncwarp();
    }
    float inv = 1.0f / l;
#pragma unroll
    for (int c = 0; c < 32; c++) out[(size_t)i * d + h * DH + c0 + c] = __float2half(o[c] * inv);
}

// g3: FlashAttention on tensor cores, reworked after the first T4 run showed g2's attention at 1.75 TFLOP/s (44% of the
// layer). Three changes:
//  1. Occupancy. Key tiles of 32 instead of 64 halve the shared memory (~20 KB per block instead of 40), and the output
//     no longer needs a register copy, so 3 blocks (12 warps) fit on an SM instead of 1 block (4 warps).
//  2. The output O stays in tensor-core accumulator fragments across key tiles: P V accumulates straight into them,
//     with no trip through shared memory. The online softmax must rescale O row by row, but which row each fragment
//     element belongs to is not specified by CUDA, so the kernel finds out at start-up: it loads a 16 x 16 matrix whose
//     entries are their own row numbers into a fragment and reads the elements back.
//  3. Work order. Causal query tiles near the end visit up to 32 key tiles, the first ones 2; the heaviest tiles are
//     launched first, and a warp skips key tiles that are fully masked for its 16 rows.
__global__ void __launch_bounds__(128, 3) flash_wmma2(const half *qkv, half *out, int T, int d) {
    constexpr int DH = 64, KT = 32;
    __shared__ __align__(32) half Ks[KT * DH], Vs[KT * DH];
    __shared__ __align__(32) float Ss[4][16 * KT];
    __shared__ __align__(32) half Ps[4][16 * KT];
    __shared__ float Al[4][16], Lr[4][16];
    int h = blockIdx.x, qt = gridDim.y - 1 - blockIdx.y;  // heaviest query tiles first
    int tid = threadIdx.x, w = tid / 32, lane = tid % 32, ld = 3 * d;
    int q0 = qt * 64 + w * 16, r = lane / 2, c0 = (lane % 2) * 16, i = q0 + r;
    const float scale = 0.125f;
    float *S = Ss[w];
    half *P = Ps[w];

    // Which row of a 16 x 16 accumulator tile does each of this lane's fragment elements hold?
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[4], rowmap;
    constexpr int NE = sizeof(rowmap.x) / sizeof(rowmap.x[0]);
    for (int e = lane; e < 256; e += 32) S[e] = (float)(e / 16);
    __syncwarp();
    wmma::load_matrix_sync(rowmap, S, 16, wmma::mem_row_major);
    int rowof[NE];
#pragma unroll
    for (int e = 0; e < NE; e++) rowof[e] = (int)rowmap.x[e];
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa[4];
    for (int k = 0; k < 4; k++) wmma::load_matrix_sync(qa[k], qkv + (size_t)q0 * ld + h * DH + k * 16, ld);
    for (int n = 0; n < 4; n++) wmma::fill_fragment(oacc[n], 0.0f);
    float m = -INFINITY, l = 0;

    int nkt = (qt + 1) * 64 / KT;
    for (int kt = 0; kt < nkt; kt++) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 2; u++) {  // 32 rows x 8 int4 per tensor; 128 threads x 2
            int idx = tid + u * 128, row = idx / 8, c8 = idx % 8 * 8;
            size_t src = (size_t)(kt * KT + row) * ld + h * DH + c8;
            *(int4 *)&Ks[row * DH + c8] = *(const int4 *)&qkv[src + d];
            *(int4 *)&Vs[row * DH + c8] = *(const int4 *)&qkv[src + 2 * d];
        }
        __syncthreads();
        if (kt * KT > q0 + 15) continue;  // every key of this tile is in the future of all 16 rows of this warp
        for (int n = 0; n < KT / 16; n++) {  // S = Q K^T (16 x 32)
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int k = 0; k < 4; k++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
                wmma::load_matrix_sync(kb, &Ks[(n * 16) * DH + k * 16], DH);
                wmma::mma_sync(acc, qa[k], kb, acc);
            }
            wmma::store_matrix_sync(&S[n * 16], acc, KT, wmma::mem_row_major);
        }
        __syncwarp();
        float s[16], mx = -INFINITY;  // row r, columns c0..c0+15; two lanes per row
#pragma unroll
        for (int c = 0; c < 16; c++) {
            int j = kt * KT + c0 + c;
            s[c] = j <= i ? S[r * KT + c0 + c] * scale : -INFINITY;
            mx = fmaxf(mx, s[c]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        float mnew = fmaxf(m, mx);  // finite: key 0 is in tile 0 and visible to every row
        float alpha = __expf(m - mnew), psum = 0;
#pragma unroll
        for (int c = 0; c < 16; c++) {
            float p = __expf(s[c] - mnew);
            psum += p;
            P[r * KT + c0 + c] = __float2half(p);
        }
        psum += __shfl_xor_sync(0xffffffffu, psum, 1);
        l = l * alpha + psum;
        m = mnew;
        if (lane % 2 == 0) Al[w][r] = alpha;
        __syncwarp();
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < NE; e++) oacc[n].x[e] *= Al[w][rowof[e]];
        for (int n = 0; n < 4; n++)  // O += P V (16 x 64), accumulated in the fragments
            for (int k = 0; k < KT / 16; k++) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
                wmma::load_matrix_sync(pa, &P[k * 16], KT);
                wmma::load_matrix_sync(vb, &Vs[(k * 16) * DH + n * 16], DH);
                wmma::mma_sync(oacc[n], pa, vb, oacc[n]);
            }
        __syncwarp();
    }
    if (lane % 2 == 0) Lr[w][r] = l;
    __syncwarp();
    for (int n = 0; n < 4; n++) {  // O / l, through shared memory once, as FP16
        wmma::store_matrix_sync(S, oacc[n], 16, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            int rr = e / 16, cc = e % 16;
            out[(size_t)(q0 + rr) * d + h * DH + n * 16 + cc] = __float2half(S[e] / Lr[w][rr]);
        }
        __syncwarp();
    }
}

__global__ void to_half(const float *x, half *y, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}
__global__ void to_float(const half *x, float *y, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(x[i]);
}

// ------------------------------------------------------------------------------------------------ driver
enum { OP_LN1, OP_QKV, OP_ATTN, OP_ATTN_OUT, OP_LN2, OP_FC1, OP_FC2, NOPS };
static const char *OP_NAMES[NOPS] = {"ln1", "qkv", "attention", "attn_out+res", "ln2", "fc1+gelu", "fc2+res"};

struct Dev {
    int T, d, H, F;
    float *x, *w[NW];
    half *wh[NW] = {};  // FP16 copies of the four matrices (g2)
    float *a1, *qkv, *att, *h, *a2, *m, *y, *S;
    half *a1h, *qkvh, *atth, *a2h, *mh;
};

static float *upload(const std::vector<float> &v) {
    float *p;
    CK(cudaMalloc(&p, v.size() * 4));
    CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
}
template <class Tp>
static Tp *dalloc(size_t n) {
    Tp *p;
    CK(cudaMalloc(&p, n * sizeof(Tp)));
    return p;
}

struct Version {
    const char *name, *precision, *note;
    double tol;  // max |y - y_ref| allowed, as in L2_perf (FP32 1e-3; reduced precision 5e-2)
    std::function<void(Dev &, int)> op;  // run op i
    std::function<std::pair<const void *, bool>(Dev &, int)> stage;  // device pointer of stage i, is it FP16
};

static std::vector<Version> versions() {
    std::vector<Version> v;
    v.push_back({"g0_fp32_simple", "fp32", "smem-tiled matmul + separate bias/GELU/residual passes; scores in DRAM",
                 1e-3,
                 [](Dev &D, int op) {
                     int T = D.T, d = D.d, F = D.F, H = D.H, dh = d / H;
                     auto mm = [&](const float *A, const float *B, float *C, int M, int K, int N) {
                         gemm_smem<<<dim3(N / 32, M / 32), dim3(32, 32)>>>(A, B, C, M, N, K);
                     };
                     auto epi = [&](float *C, const float *b, int act, const float *res, int M, int N) {
                         epilogue<<<(unsigned)(((size_t)M * N + 255) / 256), 256>>>(C, b, act, res, M, N);
                     };
                     switch (op) {
                     case OP_LN1: layernorm<<<T / 8, 256>>>(D.x, D.w[W_LN1_G], D.w[W_LN1_B], D.a1, T, d); break;
                     case OP_QKV: mm(D.a1, D.w[W_QKV], D.qkv, T, d, 3 * d); epi(D.qkv, D.w[W_BQKV], ACT_NONE, nullptr, T, 3 * d); break;
                     case OP_ATTN:
                         attn_scores<<<dim3(T / 32, T / 8, H), dim3(32, 8)>>>(D.qkv, D.S, T, d, dh);
                         softmax_rows<<<H * T / 8, 256>>>(D.S, H * T, T);
                         attn_pv<<<dim3(T, H), dh>>>(D.S, D.qkv, D.att, T, d, dh);
                         break;
                     case OP_ATTN_OUT: mm(D.att, D.w[W_O], D.h, T, d, d); epi(D.h, D.w[W_BO], ACT_NONE, D.x, T, d); break;
                     case OP_LN2: layernorm<<<T / 8, 256>>>(D.h, D.w[W_LN2_G], D.w[W_LN2_B], D.a2, T, d); break;
                     case OP_FC1: mm(D.a2, D.w[W_1], D.m, T, d, F); epi(D.m, D.w[W_B1], ACT_GELU, nullptr, T, F); break;
                     case OP_FC2: mm(D.m, D.w[W_2], D.y, T, F, d); epi(D.y, D.w[W_B2], ACT_NONE, D.h, T, d); break;
                     }
                 },
                 [](Dev &D, int s) -> std::pair<const void *, bool> {
                     const float *p[NSTAGE] = {D.a1, D.qkv, D.att, D.h, D.a2, D.m, D.y};
                     return {p[s], false};
                 }});
    v.push_back({"g1_fp32_fused", "fp32", "register-tiled matmul with fused epilogue; FP32 FlashAttention", 1e-3,
                 [](Dev &D, int op) {
                     int T = D.T, d = D.d, F = D.F, H = D.H;
                     auto mm = [&](const float *A, const float *B, float *C, int M, int K, int N, const float *b, int act,
                                   const float *res) {
                         gemm_reg<<<dim3(N / BN, M / BM), 256>>>(A, B, C, M, N, K, b, act, res);
                     };
                     switch (op) {
                     case OP_LN1: layernorm<<<T / 8, 256>>>(D.x, D.w[W_LN1_G], D.w[W_LN1_B], D.a1, T, d); break;
                     case OP_QKV: mm(D.a1, D.w[W_QKV], D.qkv, T, d, 3 * d, D.w[W_BQKV], ACT_NONE, nullptr); break;
                     case OP_ATTN: flash_fp32<<<dim3(T / 64, H), 64>>>(D.qkv, D.att, T, d); break;
                     case OP_ATTN_OUT: mm(D.att, D.w[W_O], D.h, T, d, d, D.w[W_BO], ACT_NONE, D.x); break;
                     case OP_LN2: layernorm<<<T / 8, 256>>>(D.h, D.w[W_LN2_G], D.w[W_LN2_B], D.a2, T, d); break;
                     case OP_FC1: mm(D.a2, D.w[W_1], D.m, T, d, F, D.w[W_B1], ACT_GELU, nullptr); break;
                     case OP_FC2: mm(D.m, D.w[W_2], D.y, T, F, d, D.w[W_B2], ACT_NONE, D.h); break;
                     }
                 },
                 [](Dev &D, int s) -> std::pair<const void *, bool> {
                     const float *p[NSTAGE] = {D.a1, D.qkv, D.att, D.h, D.a2, D.m, D.y};
                     return {p[s], false};
                 }});
    v.push_back({"g2_fp16_tc", "fp16", "FP16 tensor cores for every matmul and inside FlashAttention", 5e-2,
                 [](Dev &D, int op) {
                     int T = D.T, d = D.d, F = D.F, H = D.H;
                     switch (op) {
                     case OP_LN1: layernorm<<<T / 8, 256>>>(D.x, D.w[W_LN1_G], D.w[W_LN1_B], D.a1h, T, d); break;
                     case OP_QKV:
                         gemm_wmma<<<dim3(3 * d / WN, T / WM), 128>>>(D.a1h, D.wh[W_QKV], D.qkvh, T, 3 * d, d,
                                                                      D.w[W_BQKV], ACT_NONE, (const float *)nullptr);
                         break;
                     case OP_ATTN: flash_wmma<<<dim3(T / 64, H), 128>>>(D.qkvh, D.atth, T, d); break;
                     case OP_ATTN_OUT:
                         gemm_wmma<<<dim3(d / WN, T / WM), 128>>>(D.atth, D.wh[W_O], D.h, T, d, d, D.w[W_BO], ACT_NONE, D.x);
                         break;
                     case OP_LN2: layernorm<<<T / 8, 256>>>(D.h, D.w[W_LN2_G], D.w[W_LN2_B], D.a2h, T, d); break;
                     case OP_FC1:
                         gemm_wmma<<<dim3(F / WN, T / WM), 128>>>(D.a2h, D.wh[W_1], D.mh, T, F, d, D.w[W_B1], ACT_GELU,
                                                                  (const float *)nullptr);
                         break;
                     case OP_FC2:
                         gemm_wmma<<<dim3(d / WN, T / WM), 128>>>(D.mh, D.wh[W_2], D.y, T, d, F, D.w[W_B2], ACT_NONE, D.h);
                         break;
                     }
                 },
                 [](Dev &D, int s) -> std::pair<const void *, bool> {
                     const void *p[NSTAGE] = {D.a1h, D.qkvh, D.atth, D.h, D.a2h, D.mh, D.y};
                     bool hf[NSTAGE] = {true, true, true, false, true, true, false};
                     return {p[s], hf[s]};
                 }});
    v.push_back({"g3_fp16_flash2", "fp16", "g2 + attention at 3 blocks/SM, O kept in tensor-core fragments, heavy tiles first", 5e-2,
                 [](Dev &D, int op) {
                     int T = D.T, d = D.d, F = D.F, H = D.H;
                     switch (op) {
                     case OP_LN1: layernorm<<<T / 8, 256>>>(D.x, D.w[W_LN1_G], D.w[W_LN1_B], D.a1h, T, d); break;
                     case OP_QKV:
                         gemm_wmma<<<dim3(3 * d / WN, T / WM), 128>>>(D.a1h, D.wh[W_QKV], D.qkvh, T, 3 * d, d,
                                                                      D.w[W_BQKV], ACT_NONE, (const float *)nullptr);
                         break;
                     case OP_ATTN: flash_wmma2<<<dim3(H, T / 64), 128>>>(D.qkvh, D.atth, T, d); break;
                     case OP_ATTN_OUT:
                         gemm_wmma<<<dim3(d / WN, T / WM), 128>>>(D.atth, D.wh[W_O], D.h, T, d, d, D.w[W_BO], ACT_NONE, D.x);
                         break;
                     case OP_LN2: layernorm<<<T / 8, 256>>>(D.h, D.w[W_LN2_G], D.w[W_LN2_B], D.a2h, T, d); break;
                     case OP_FC1:
                         gemm_wmma<<<dim3(F / WN, T / WM), 128>>>(D.a2h, D.wh[W_1], D.mh, T, F, d, D.w[W_B1], ACT_GELU,
                                                                  (const float *)nullptr);
                         break;
                     case OP_FC2:
                         gemm_wmma<<<dim3(d / WN, T / WM), 128>>>(D.mh, D.wh[W_2], D.y, T, d, F, D.w[W_B2], ACT_NONE, D.h);
                         break;
                     }
                 },
                 [](Dev &D, int s) -> std::pair<const void *, bool> {
                     const void *p[NSTAGE] = {D.a1h, D.qkvh, D.atth, D.h, D.a2h, D.mh, D.y};
                     bool hf[NSTAGE] = {true, true, true, false, true, true, false};
                     return {p[s], hf[s]};
                 }});
    v.push_back({"g4_fp16_gemm2", "fp16", "g3 + matmuls double-buffered with 64 x 32 warp tiles", 5e-2,
                 [](Dev &D, int op) {
                     int T = D.T, d = D.d, F = D.F, H = D.H;
                     switch (op) {
                     case OP_LN1: layernorm<<<T / 8, 256>>>(D.x, D.w[W_LN1_G], D.w[W_LN1_B], D.a1h, T, d); break;
                     case OP_QKV:
                         gemm_wmma_db<<<dim3(3 * d / GN, T / GM), 128>>>(D.a1h, D.wh[W_QKV], D.qkvh, T, 3 * d, d,
                                                                      D.w[W_BQKV], ACT_NONE, (const float *)nullptr);
                         break;
                     case OP_ATTN: flash_wmma2<<<dim3(H, T / 64), 128>>>(D.qkvh, D.atth, T, d); break;
                     case OP_ATTN_OUT:
                         gemm_wmma_db<<<dim3(d / GN, T / GM), 128>>>(D.atth, D.wh[W_O], D.h, T, d, d, D.w[W_BO], ACT_NONE, D.x);
                         break;
                     case OP_LN2: layernorm<<<T / 8, 256>>>(D.h, D.w[W_LN2_G], D.w[W_LN2_B], D.a2h, T, d); break;
                     case OP_FC1:
                         gemm_wmma_db<<<dim3(F / GN, T / GM), 128>>>(D.a2h, D.wh[W_1], D.mh, T, F, d, D.w[W_B1], ACT_GELU,
                                                                  (const float *)nullptr);
                         break;
                     case OP_FC2:
                         gemm_wmma_db<<<dim3(d / GN, T / GM), 128>>>(D.mh, D.wh[W_2], D.y, T, d, F, D.w[W_B2], ACT_NONE, D.h);
                         break;
                     }
                 },
                 [](Dev &D, int s) -> std::pair<const void *, bool> {
                     const void *p[NSTAGE] = {D.a1h, D.qkvh, D.atth, D.h, D.a2h, D.mh, D.y};
                     bool hf[NSTAGE] = {true, true, true, false, true, true, false};
                     return {p[s], hf[s]};
                 }});
    return v;
}

static std::vector<float> download(Dev &D, std::pair<const void *, bool> s, size_t n) {
    std::vector<float> out(n);
    if (s.second) {
        float *tmp = dalloc<float>(n);
        to_float<<<(unsigned)((n + 255) / 256), 256>>>((const half *)s.first, tmp, n);
        CK(cudaMemcpy(out.data(), tmp, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(tmp));
    } else {
        CK(cudaMemcpy(out.data(), s.first, n * 4, cudaMemcpyDeviceToHost));
    }
    return out;
}

static double total_flops(int T_, int d_, int H_, int F_) {  // must match op_inventory() in spec/layer.py
    double T = T_, d = d_, F = F_, H = H_, dh = d / H, tri = T * (T + 1) / 2;
    return 8 * T * d * 2 + (2 * T * d * 3 * d + T * 3 * d) + H * (4 * tri * dh + 5 * tri) +
           (2 * T * d * d + 2 * T * d) + (2 * T * d * F + 10 * T * F) + (2 * T * F * d + 2 * T * d);
}

int main(int argc, char **argv) {
    const char *golden = argc > 1 ? argv[1] : "data/golden_T1024.bin";
    const char *out_json = argc > 2 ? argv[2] : nullptr;
    print_device();
    Golden g = load_golden(golden);
    int T = g.T, d = g.d, H = g.H, F = g.F;
    if (T % 128 || d % 128 || F % 128 || d / H != 64) {
        fprintf(stderr, "needs T, d, F multiples of 128 and head dim 64 (got T=%d d=%d H=%d F=%d)\n", T, d, H, F);
        return 1;
    }
    Dev D{T, d, H, F};
    D.x = upload(g.x);
    for (int i = 0; i < NW; i++) D.w[i] = upload(g.w[i]);
    for (int i : {W_QKV, W_O, W_1, W_2}) {  // FP16 weights for g2, converted once
        size_t n = g.w[i].size();
        D.wh[i] = dalloc<half>(n);
        to_half<<<(unsigned)((n + 255) / 256), 256>>>(D.w[i], D.wh[i], n);
    }
    size_t Td = (size_t)T * d;
    D.a1 = dalloc<float>(Td), D.qkv = dalloc<float>(3 * Td), D.att = dalloc<float>(Td), D.h = dalloc<float>(Td);
    D.a2 = dalloc<float>(Td), D.m = dalloc<float>((size_t)T * F), D.y = dalloc<float>(Td);
    D.S = dalloc<float>((size_t)H * T * T);
    D.a1h = dalloc<half>(Td), D.qkvh = dalloc<half>(3 * Td), D.atth = dalloc<half>(Td), D.a2h = dalloc<half>(Td);
    D.mh = dalloc<half>((size_t)T * F);
    // Ask for the largest shared-memory carveout so 3 blocks of flash_wmma2 (~21 KB each) fit on an SM.
    CK(cudaFuncSetAttribute(flash_wmma2, cudaFuncAttributePreferredSharedMemoryCarveout,
                            (int)cudaSharedmemCarveoutMaxShared));
    int per_sm = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, flash_wmma, 128, 0));
    printf("attention blocks per SM: g2 flash_wmma %d", per_sm);
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, flash_wmma2, 128, 0));
    printf(", g3 flash_wmma2 %d\n", per_sm);
    CK(cudaDeviceSynchronize());

    // Per-op check against the CPU reference, only on small inputs (the reference is scalar CPU code).
    bool check_stages = T <= 256;
    RefStages ref;
    size_t ssz[NSTAGE] = {Td, 3 * Td, Td, Td, Td, (size_t)T * F, Td};
    if (check_stages) ref = ref_forward(g);

    double flops = total_flops(T, d, H, F);
    printf("T=%d d=%d H=%d F=%d, %.2f GFLOP per forward\n", T, d, H, F, flops / 1e9);
    cudaEvent_t ev[NOPS + 1];
    for (auto &e : ev) CK(cudaEventCreate(&e));
    FILE *f = out_json ? fopen(out_json, "w") : nullptr;
    if (out_json && !f) { perror(out_json); return 1; }
    if (f) fprintf(f, "{\n  \"device\": \"T4\", \"T\": %d, \"d\": %d, \"H\": %d, \"F\": %d, \"flops\": %.6g,\n  \"versions\": [\n",
                   T, d, H, F, flops);
    int failures = 0;
    auto vs = versions();
    for (size_t vi = 0; vi < vs.size(); vi++) {
        Version &v = vs[vi];
        for (int op = 0; op < NOPS; op++) v.op(D, op);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        if (check_stages) {
            printf("%s, every op vs the CPU reference (max |gpu - ref| / max |ref|):\n", v.name);
            double lim = v.tol == 1e-3 ? 1e-4 : 1e-2;
            for (int s = 0; s < NSTAGE; s++) {
                double e = rel_err(download(D, v.stage(D, s), ssz[s]), ref.s[s]);
                printf("    %-14s %.1e %s\n", STAGE_NAMES[s], e, e < lim ? "" : "  <-- WRONG");
            }
        }
        std::vector<float> y = download(D, v.stage(D, S_Y), Td);
        double err = 0;
        for (size_t i = 0; i < Td; i++) {
            double e = fabs((double)y[i] - g.y[i]);
            if (!(e <= err)) err = e;
        }
        bool ok = err < v.tol;
        failures += !ok;

        // Timing: 5 warm-up forwards, then 30 timed ones; per-op times from events between ops; medians.
        for (int r = 0; r < 5; r++)
            for (int op = 0; op < NOPS; op++) v.op(D, op);
        std::vector<double> tot, per[NOPS];
        for (int r = 0; r < 30; r++) {
            CK(cudaEventRecord(ev[0]));
            for (int op = 0; op < NOPS; op++) {
                v.op(D, op);
                CK(cudaEventRecord(ev[op + 1]));
            }
            CK(cudaEventSynchronize(ev[NOPS]));
            float ms;
            CK(cudaEventElapsedTime(&ms, ev[0], ev[NOPS]));
            tot.push_back(ms * 1e-3);
            for (int op = 0; op < NOPS; op++) {
                CK(cudaEventElapsedTime(&ms, ev[op], ev[op + 1]));
                per[op].push_back(ms * 1e-3);
            }
        }
        CK(cudaGetLastError());
        auto med = [](std::vector<double> x) { std::sort(x.begin(), x.end()); return x[x.size() / 2]; };
        double t = med(tot);
        printf("%-16s %8.3f ms  %7.0f GFLOP/s  max_err %.1e %s\n", v.name, t * 1e3, flops / t / 1e9, err,
               ok ? "OK" : "WRONG");
        for (int op = 0; op < NOPS; op++) printf("    %-14s %8.3f ms\n", OP_NAMES[op], med(per[op]) * 1e3);
        if (f) {
            fprintf(f, "    {\"version\": \"%s\", \"precision\": \"%s\", \"note\": \"%s\", \"seconds\": %.6g, "
                       "\"max_abs_err\": %.3g, \"correct\": %s,\n     \"ops\": {",
                    v.name, v.precision, v.note, t, err, ok ? "true" : "false");
            for (int op = 0; op < NOPS; op++) fprintf(f, "%s\"%s\": %.6g", op ? ", " : "", OP_NAMES[op], med(per[op]));
            fprintf(f, "}}%s\n", vi + 1 < vs.size() ? "," : "");
        }
    }
    if (f) {
        fprintf(f, "  ]\n}\n");
        fclose(f);
        printf("wrote %s\n", out_json);
    }
    return failures ? 2 : 0;
}
