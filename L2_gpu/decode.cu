// Inference decode: the same layer, generating one token at a time with a KV cache, on one GPU (the T4).
//
//   nvcc -O3 -arch=sm_75 L2_gpu/decode.cu -o bin/decode_gpu
//   bin/decode_gpu data/golden_T1024.bin results/T4_decode.json
//
// Prefill (L2_gpu/layer.cu) processes all T tokens at once: big matmuls, compute-bound, tensor cores. Decode processes
// ONE new token per sequence per step. Every step must still read all 14.2 MB of FP16 weights and every cached key and
// value of the sequence, to do about 2 FLOPs per weight byte: it is memory-bound, and the roof that matters is DRAM
// bandwidth (232 GB/s measured on the T4), not tensor-core FLOP/s. Batching B sequences reuses each weight B times.
//
// Versions (FP16 weights, KV cache and activations, FP32 accumulation; residual stream FP32, like g2/g3):
//   d0_simple  matrix-vector products with one thread per output column and the whole K loop in that thread; attention
//              with one block per (head, sequence). For N = 768 that is 6 blocks on a 40-SM GPU.
//   d1_split   split-K: each block does 64 columns x 64 rows of K, partial sums meet in FP32 with atomicAdd, and a
//              small epilogue adds bias / GELU / residual. Flash-decoding: each head's keys are split across blocks,
//              each block keeps its own softmax max and sum, and a combine kernel merges them exactly.
//   d2_fused   d1 in 5 kernels instead of 13: LayerNorm folded into the next matrix-vector product, the epilogue and
//              the KV append done by the last block of each column tile, the combine by the last attention block.
//   d3_graph   d2 captured as a CUDA graph and replayed: one launch per step. Position in device memory, so the same
//              graph serves every step, as in a real generation loop.
//   d4_adaptive  d3, except at batch 16 and 32: LayerNorm statistics computed once per step instead of in every
//              block, and the matrix-vector products on tensor cores (the batch is the M side of the tile).
//
// Check: starting from an empty cache, tokens 0 .. T-1 of the golden input are decoded one at a time (B = 1). The
// output at every position must match the golden output of the full-sequence layer, so the cache is checked too.
// Then each timed configuration (batch B, context length) is checked against the golden row it produces.
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "../L1_roofline/cuda/common.cuh"
#include "ref.h"

using namespace nvcuda;

constexpr int DH = 64, KS = 64, LMAX = 1024, BMAX = 32;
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
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// The two halves packed in a 32-bit word, as floats (low half first), without taking an address.
__device__ __forceinline__ float2 h2f(unsigned u) {
    return make_float2(__half2float(__ushort_as_half((unsigned short)(u & 0xffffu))),
                       __half2float(__ushort_as_half((unsigned short)(u >> 16))));
}

// One warp per row, as in layer.cu.
__global__ void layernorm_h(const float *x, const float *g, const float *b, half *y, int rows, int d) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    const float *xr = x + (size_t)row * d;
    float s = 0;
    for (int j = lane; j < d; j += 32) s += xr[j];
    float mu = warp_sum(s) / d, v = 0;
    for (int j = lane; j < d; j += 32) v += (xr[j] - mu) * (xr[j] - mu);
    float r = rsqrtf(warp_sum(v) / d + 1e-5f);
    for (int j = lane; j < d; j += 32) y[(size_t)row * d + j] = __float2half((xr[j] - mu) * r * g[j] + b[j]);
}

__global__ void to_half(const float *a, half *b, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) b[i] = __float2half(a[i]);
}

// ------------------------------------------------------------------------------------------------ matrix x vectors
// d0: Y[b][n] = sum_k X[b][k] W[k][n], one thread per column n, the whole K loop in one thread.
template <int NB>
__global__ void __launch_bounds__(128) gemv_simple(const half *X, const half *W, float *Y, int K, int N) {
    int n = blockIdx.x * 128 + threadIdx.x;
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) acc[b] = 0;
    for (int k = 0; k < K; k++) {
        float w = __half2float(W[(size_t)k * N + n]);
#pragma unroll
        for (int b = 0; b < NB; b++) acc[b] += __half2float(X[(size_t)b * K + k]) * w;
    }
#pragma unroll
    for (int b = 0; b < NB; b++) Y[(size_t)b * N + n] = acc[b];
}

// d1: split-K. Block (x, y) owns columns 64x .. 64x+63 and rows KS*y .. KS*y+63 of W. Lane l of every warp owns
// columns 2l, 2l+1 (one 4-byte load per row: a warp reads 128 contiguous bytes); warp w takes 16 of the 64 rows, four
// rows per step so one float4 of x from shared memory feeds 8 FMAs. The 4 warps reduce through shared memory, then one
// atomicAdd per (sequence, column) per block. Y must be zero beforehand (the epilogue re-zeroes it).
template <int NB>
__global__ void __launch_bounds__(128) gemv_splitk(const half *X, const half *W, float *Y, int K, int N) {
    __shared__ __align__(16) float xs[NB][KS];
    __shared__ float red[4][NB][64];
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int n0 = blockIdx.x * 64, k0 = blockIdx.y * KS;
    for (int i = tid; i < NB * KS; i += 128) xs[i / KS][i % KS] = __half2float(X[(size_t)(i / KS) * K + k0 + i % KS]);
    __syncthreads();
    float a0[NB], a1[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) a0[b] = a1[b] = 0;
    const unsigned *Wp = reinterpret_cast<const unsigned *>(W + (size_t)k0 * N + n0) + lane;  // 2 halves per lane
    int ld = N / 2;
#pragma unroll
    for (int r = 0; r < KS / 4; r += 4) {
        int kk = warp * (KS / 4) + r;
        float2 w0 = h2f(__ldg(Wp + (size_t)(kk + 0) * ld)), w1 = h2f(__ldg(Wp + (size_t)(kk + 1) * ld));
        float2 w2 = h2f(__ldg(Wp + (size_t)(kk + 2) * ld)), w3 = h2f(__ldg(Wp + (size_t)(kk + 3) * ld));
#pragma unroll
        for (int b = 0; b < NB; b++) {
            float4 xv = *reinterpret_cast<const float4 *>(&xs[b][kk]);
            a0[b] += xv.x * w0.x + xv.y * w1.x + xv.z * w2.x + xv.w * w3.x;
            a1[b] += xv.x * w0.y + xv.y * w1.y + xv.z * w2.y + xv.w * w3.y;
        }
    }
#pragma unroll
    for (int b = 0; b < NB; b++) red[warp][b][2 * lane] = a0[b], red[warp][b][2 * lane + 1] = a1[b];
    __syncthreads();
    for (int i = tid; i < NB * 64; i += 128) {
        int b = i / 64, c = i % 64;
        atomicAdd(&Y[(size_t)b * N + n0 + c], red[0][b][c] + red[1][b][c] + red[2][b][c] + red[3][b][c]);
    }
}

// out = act(Y + bias) + res, and Y is set back to zero for the next split-K matmul.
template <class OutT>
__global__ void epilogue(float *Y, const float *bias, int act, const float *res, OutT *out, int B, int N) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= B * N) return;
    float v = Y[i] + bias[i % N];
    Y[i] = 0;
    if (act == ACT_GELU) v = gelu(v);
    if (res) v += res[i];
    put(&out[i], v);
}

// d2: gemv_splitk with the rest of the op folded in, so a whole op is ONE kernel:
//  - LN: the input is the FP32 residual stream; each block computes the LayerNorm statistics of its rows (one warp per
//    row, from L2) and normalises its 64-row slice of x while loading it. No LayerNorm kernel, no normalised copy.
//  - The block that finishes LAST for its 64 columns (a counter per column tile, after a __threadfence) applies bias,
//    GELU and the residual, writes the output, and resets the accumulator and the counter. No epilogue kernel.
//  - OUT_QKV: that last block also writes the new token's k and v into the KV cache at the position in device memory.
enum { OUT_HALF, OUT_FLOAT, OUT_QKV };

// After a block has added its partial sums into Y: the block that arrives LAST for its 64 columns finishes the op.
// osum (optional): also add each row's sum and sum of squares of the output, for the next LayerNorm.
// COLS: columns per block. scale (optional): per-column factor for INT8 weights, applied to the finished sum.
template <int NB, int OUT, int COLS = 64>
__device__ __forceinline__ void fused_tail(float *Y, int *cnt, int N, const float *bias, int act, const float *res,
                                           void *out, float *osum, half *Kc, half *Vc, const int *dpos, int d, int H,
                                           int n0, const float *scale = nullptr) {
    __shared__ int last;
    int tid = threadIdx.x, lane = tid % 32;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(&cnt[blockIdx.x], 1) == (int)gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    int pos = OUT == OUT_QKV ? *dpos : 0;
    for (int i = tid; i < NB * COLS; i += 128) {  // a warp's 32 lanes are 32 columns of one row
        int b = i / COLS, n = n0 + i % COLS;
        size_t idx = (size_t)b * N + n;
        float v = atomicExch(&Y[idx], 0.0f);  // read the full sum from L2 and leave a zero behind
        if (scale) v *= scale[n];
        v += bias[n];
        if (act == ACT_GELU) v = gelu(v);
        if (res) v += res[idx];
        if (OUT == OUT_FLOAT) {
            reinterpret_cast<float *>(out)[idx] = v;
            if (osum) {
                float s = warp_sum(v), q = warp_sum(v * v);
                if (lane == 0) atomicAdd(&osum[2 * b], s), atomicAdd(&osum[2 * b + 1], q);
            }
        } else {
            half hv = __float2half(v);
            reinterpret_cast<half *>(out)[idx] = hv;
            if (OUT == OUT_QKV && n >= d) {
                int c = n % d;
                half *C = n < 2 * d ? Kc : Vc;
                C[(((size_t)b * H + c / DH) * LMAX + pos) * DH + c % DH] = hv;
            }
        }
    }
    if (tid == 0) cnt[blockIdx.x] = 0;
}
template <int NB, bool LN, int OUT>
__global__ void __launch_bounds__(128) gemv_fused(const float *xf, const float *lng, const float *lnb, const half *xh,
                                                  const half *W, float *Y, int *cnt, int K, int N, const float *bias,
                                                  int act, const float *res, void *out, half *Kc, half *Vc,
                                                  const int *dpos, int d, int H) {
    __shared__ __align__(16) float xs[NB][KS];
    __shared__ float red[4][NB][64];
    __shared__ float st[NB][2];
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int n0 = blockIdx.x * 64, k0 = blockIdx.y * KS;
    if (LN) {
        for (int b = warp; b < NB; b += 4) {
            const float *r = xf + (size_t)b * K;
            float s = 0;
            for (int j = lane; j < K; j += 32) s += r[j];
            float mu = warp_sum(s) / K, v = 0;
            for (int j = lane; j < K; j += 32) v += (r[j] - mu) * (r[j] - mu);
            float rs = rsqrtf(warp_sum(v) / K + 1e-5f);
            if (lane == 0) st[b][0] = mu, st[b][1] = rs;
        }
        __syncthreads();
        for (int i = tid; i < NB * KS; i += 128) {
            int b = i / KS, k = k0 + i % KS;
            xs[b][i % KS] = (xf[(size_t)b * K + k] - st[b][0]) * st[b][1] * lng[k] + lnb[k];
        }
    } else {
        for (int i = tid; i < NB * KS; i += 128)
            xs[i / KS][i % KS] = __half2float(xh[(size_t)(i / KS) * K + k0 + i % KS]);
    }
    __syncthreads();
    float a0[NB], a1[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) a0[b] = a1[b] = 0;
    const unsigned *Wp = reinterpret_cast<const unsigned *>(W + (size_t)k0 * N + n0) + lane;
    int ld = N / 2;
#pragma unroll
    for (int r = 0; r < KS / 4; r += 4) {
        int kk = warp * (KS / 4) + r;
        float2 w0 = h2f(__ldg(Wp + (size_t)(kk + 0) * ld)), w1 = h2f(__ldg(Wp + (size_t)(kk + 1) * ld));
        float2 w2 = h2f(__ldg(Wp + (size_t)(kk + 2) * ld)), w3 = h2f(__ldg(Wp + (size_t)(kk + 3) * ld));
#pragma unroll
        for (int b = 0; b < NB; b++) {
            float4 xv = *reinterpret_cast<const float4 *>(&xs[b][kk]);
            a0[b] += xv.x * w0.x + xv.y * w1.x + xv.z * w2.x + xv.w * w3.x;
            a1[b] += xv.x * w0.y + xv.y * w1.y + xv.z * w2.y + xv.w * w3.y;
        }
    }
#pragma unroll
    for (int b = 0; b < NB; b++) red[warp][b][2 * lane] = a0[b], red[warp][b][2 * lane + 1] = a1[b];
    __syncthreads();
    for (int i = tid; i < NB * 64; i += 128) {
        int b = i / 64, c = i % 64;
        atomicAdd(&Y[(size_t)b * N + n0 + c], red[0][b][c] + red[1][b][c] + red[2][b][c] + red[3][b][c]);
    }
    fused_tail<NB, OUT>(Y, cnt, N, bias, act, res, out, nullptr, Kc, Vc, dpos, d, H, n0);
}

// d4, batch 16 and 32: the same op on TENSOR CORES. The 16 or 32 sequences are the M side of a WMMA tile, so one
// block multiplies a 64-row slice of x (all sequences, as FP16) by a 64 x 64 weight tile. At batch 32 a weight byte
// feeds 32 FLOPs, the T4's FP32 ridge, so the CUDA-core version runs out of FLOPs; the tensor cores have 9x to spare.
// LayerNorm statistics are NOT recomputed per block: lsum holds each row's sum and sum of squares, made once per step.
template <int NB, bool LN, int OUT>
__global__ void __launch_bounds__(128) gemv_big(const float *xf, const float *lsum, const float *lng, const float *lnb,
                                                const half *xh, const half *W, float *Y, int *cnt, int K, int N,
                                                const float *bias, int act, const float *res, void *out, float *osum,
                                                half *Kc, half *Vc, const int *dpos, int d, int H) {
    static_assert(NB % 16 == 0, "batch is the M side of 16 x 16 tiles");
    constexpr int XL = KS + 8, CL = 64 + 4;  // padded strides (halves, floats)
    __shared__ __align__(32) half xa[NB][XL];
    __shared__ __align__(32) float cs[NB][CL];
    int tid = threadIdx.x, warp = tid / 32;
    int n0 = blockIdx.x * 64, k0 = blockIdx.y * KS;
    for (int i = tid; i < NB * KS; i += 128) {
        int b = i / KS, k = k0 + i % KS;
        float v;
        if (LN) {
            float mu = lsum[2 * b] / K, var = fmaxf(lsum[2 * b + 1] / K - mu * mu, 0.0f);
            v = (xf[(size_t)b * K + k] - mu) * rsqrtf(var + 1e-5f) * lng[k] + lnb[k];
        } else {
            v = __half2float(xh[(size_t)b * K + k]);
        }
        xa[b][i % KS] = __float2half(v);
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NB / 16];
#pragma unroll
    for (int t = 0; t < NB / 16; t++) wmma::fill_fragment(acc[t], 0.0f);
#pragma unroll
    for (int kk = 0; kk < KS; kk += 16) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bf;
        wmma::load_matrix_sync(bf, W + (size_t)(k0 + kk) * N + n0 + 16 * warp, N);  // straight from DRAM, read once
#pragma unroll
        for (int t = 0; t < NB / 16; t++) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::load_matrix_sync(af, &xa[16 * t][kk], XL);
            wmma::mma_sync(acc[t], af, bf, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NB / 16; t++) wmma::store_matrix_sync(&cs[16 * t][16 * warp], acc[t], CL, wmma::mem_row_major);
    __syncthreads();
    for (int i = tid; i < NB * 64; i += 128) atomicAdd(&Y[(size_t)(i / 64) * N + n0 + i % 64], cs[i / 64][i % 64]);
    fused_tail<NB, OUT>(Y, cnt, N, bias, act, res, out, osum, Kc, Vc, dpos, d, H, n0);
}

// d4: each row's sum and sum of squares of x, once per step, for the first LayerNorm; also clears the sums that the
// attention-output op accumulates for the second LayerNorm.
__global__ void row_sums(const float *x, int K, float *xsum, float *hsum) {
    __shared__ float r[2][8];
    int b = blockIdx.x, tid = threadIdx.x;
    float s = 0, q = 0;
    for (int j = tid; j < K; j += 256) {
        float v = x[(size_t)b * K + j];
        s += v, q += v * v;
    }
    s = warp_sum(s), q = warp_sum(q);
    if (tid % 32 == 0) r[0][tid / 32] = s, r[1][tid / 32] = q;
    __syncthreads();
    if (tid == 0) {
        s = q = 0;
        for (int w = 0; w < 8; w++) s += r[0][w], q += r[1][w];
        xsum[2 * b] = s, xsum[2 * b + 1] = q, hsum[2 * b] = hsum[2 * b + 1] = 0;
    }
}

// ------------------------------------------------------------------------------------------------ KV cache, attention
// Cache layout: [sequence][head][position][64] FP16, separately for K and V. The new token's k and v go to `pos`.
__global__ void append_kv(const half *qkvn, half *Kc, half *Vc, int d, int H, int pos) {
    int b = blockIdx.x;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        size_t at = (((size_t)b * H + c / DH) * LMAX + pos) * DH + c % DH;
        Kc[at] = qkvn[(size_t)b * 3 * d + d + c];
        Vc[at] = qkvn[(size_t)b * 3 * d + 2 * d + c];
    }
}

// Block (h, b, s) handles keys [s * chunk, (s + 1) * chunk) of head h of sequence b, of the n = pos + 1 visible keys.
// Scores: one thread per key, reading its 128-byte key row with 8 vector loads (neighbouring threads, neighbouring
// rows). Softmax max and sum over the block. Then P V with one thread per output dim, two groups of keys. It writes
// its unnormalised output with its own max m and sum l; attn_combine rescales and adds the S partial results.
__device__ __forceinline__ void attn_partial(const half *qkvn, const half *Kc, const half *Vc, float *pm, float *pl,
                                             float *po, int d, int H, int n, int S) {
    __shared__ float q[DH], sc[LMAX], red[4], og[2][DH];
    int h = blockIdx.x, b = blockIdx.y, s = blockIdx.z, tid = threadIdx.x, w = tid / 32, lane = tid % 32;
    int chunk = (n + S - 1) / S, j0 = s * chunk, j1 = min(n, j0 + chunk);
    if (tid < DH) q[tid] = __half2float(qkvn[(size_t)b * 3 * d + h * DH + tid]) * 0.125f;  // 1 / sqrt(64)
    __syncthreads();
    size_t base = ((size_t)b * H + h) * LMAX;
    float mx = -INFINITY;
    for (int j = j0 + tid; j < j1; j += 128) {
        const int4 *kr = reinterpret_cast<const int4 *>(Kc + (base + j) * DH);
        float acc = 0;
#pragma unroll
        for (int u = 0; u < 8; u++) {
            int4 v = __ldg(kr + u);
            float2 f0 = h2f(v.x), f1 = h2f(v.y), f2 = h2f(v.z), f3 = h2f(v.w);
            const float *qq = q + u * 8;
            acc += qq[0] * f0.x + qq[1] * f0.y + qq[2] * f1.x + qq[3] * f1.y + qq[4] * f2.x + qq[5] * f2.y +
                   qq[6] * f3.x + qq[7] * f3.y;
        }
        sc[j - j0] = acc;
        mx = fmaxf(mx, acc);
    }
    mx = warp_max(mx);
    if (lane == 0) red[w] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    float l = 0;
    if (j1 > j0)
        for (int j = j0 + tid; j < j1; j += 128) {
            float p = __expf(sc[j - j0] - mx);
            sc[j - j0] = p;
            l += p;
        }
    l = warp_sum(l);
    if (lane == 0) red[w] = l;
    __syncthreads();
    l = red[0] + red[1] + red[2] + red[3];
    int c = tid % DH, g = tid / DH;
    float o = 0;
    for (int j = j0 + g; j < j1; j += 2) o += sc[j - j0] * __half2float(Vc[(base + j) * DH + c]);
    og[g][c] = o;
    __syncthreads();
    if (tid < DH) {
        size_t idx = ((size_t)b * H + h) * S + s;
        po[idx * DH + tid] = og[0][tid] + og[1][tid];
        if (tid == 0) pm[idx] = mx, pl[idx] = l;
    }
}

__global__ void __launch_bounds__(128) attn_decode(const half *qkvn, const half *Kc, const half *Vc, float *pm,
                                                   float *pl, float *po, int d, int H, int n, int S) {
    attn_partial(qkvn, Kc, Vc, pm, pl, po, d, H, n, S);
}

// Read another block's result through L2, never a stale L1 line (volatile load).
__device__ __forceinline__ float ld_l2(const float *p) { return *reinterpret_cast<const volatile float *>(p); }

// Merge the S partial results of one (head, sequence): exact, using each part's max m and sum l.
__device__ __forceinline__ float combine_dim(const float *pm, const float *pl, const float *po, size_t i0, int S,
                                            int c) {
    float M = -INFINITY, L = 0, O = 0;
    for (int s = 0; s < S; s++)
        if (ld_l2(pl + i0 + s) > 0) M = fmaxf(M, ld_l2(pm + i0 + s));
    for (int s = 0; s < S; s++) {
        float ls = ld_l2(pl + i0 + s);
        if (ls > 0) {
            float e = __expf(ld_l2(pm + i0 + s) - M);
            L += ls * e;
            O += ld_l2(po + (i0 + s) * DH + c) * e;
        }
    }
    return O / L;
}

// d2: the same partials, and the LAST block of each (head, sequence) to finish merges them, so no second kernel.
// The position comes from device memory, so one captured CUDA graph serves every step. S is fixed for the maximum
// context; blocks whose chunk is empty still report in.
__global__ void __launch_bounds__(128) attn_fused(const half *qkvn, const half *Kc, const half *Vc, float *pm, float *pl,
                                                  float *po, int *cnt, half *out, int d, int H, const int *dpos,
                                                  int S) {
    __shared__ int last;
    int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    attn_partial(qkvn, Kc, Vc, pm, pl, po, d, H, *dpos + 1, S);
    __threadfence();  // our partial result is visible device-wide before we count ourselves in
    __syncthreads();
    if (tid == 0) last = atomicAdd(&cnt[b * H + h], 1) == S - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid < DH)
        out[(size_t)b * d + h * DH + tid] = __float2half(combine_dim(pm, pl, po, ((size_t)b * H + h) * S, S, tid));
    if (tid == 0) cnt[b * H + h] = 0;  // ready for the next step
}

__global__ void attn_combine(const float *pm, const float *pl, const float *po, half *out, int d, int H, int S) {
    int h = blockIdx.x, b = blockIdx.y, c = threadIdx.x;
    size_t i0 = ((size_t)b * H + h) * S;
    float M = -INFINITY, L = 0, O = 0;
    for (int s = 0; s < S; s++)
        if (pl[i0 + s] > 0) M = fmaxf(M, pm[i0 + s]);
    for (int s = 0; s < S; s++)
        if (pl[i0 + s] > 0) {
            float e = __expf(pm[i0 + s] - M);
            L += pl[i0 + s] * e;
            O += po[(i0 + s) * DH + c] * e;
        }
    out[(size_t)b * d + h * DH + c] = __float2half(O / L);
}

// ------------------------------------------------------------------------------------------------ host
template <class T>
static T *dalloc(size_t n) {
    T *p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
static float *upload(const std::vector<float> &v) {
    float *p = dalloc<float>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
}

enum { OP_LN1, OP_QKV, OP_APPEND, OP_ATTN, OP_ATTN_OUT, OP_LN2, OP_FC1, OP_FC2, NOP };
static const char *OP_NAMES[NOP] = {"ln1", "qkv", "kv_append", "attention", "attn_out+res", "ln2", "fc1+gelu",
                                    "fc2+res"};

struct Dev {
    int d, H, F, sms;
    float *w[NW];
    half *wh[NW];
    half *Kc, *Vc;                       // [BMAX][H][LMAX][64]
    float *x, *h, *y, *Y;                // x, h, y: [BMAX][d]; Y: split-K accumulator [BMAX][F]
    half *a1, *qkvn, *att, *a2, *m;      // activations
    float *pm, *pl, *po;                 // flash-decoding partials
    int *cnt, *acnt, *dpos;              // d2: per-tile arrival counters, and the position in device memory
    float *xsum, *hsum;                  // d4: per-row sum and sum of squares of x and h, for the LayerNorms
};

enum { K_SIMPLE, K_SPLIT, K_FUSED, K_GRAPH, K_ADAPT };
struct Version {
    const char *name, *note;
    int kind;
};

template <int NB>
static void gemm(const Dev &D, bool split, const half *X, const half *W, int K, int N) {
    if (split)
        gemv_splitk<NB><<<dim3(N / 64, K / KS), 128>>>(X, W, D.Y, K, N);
    else
        gemv_simple<NB><<<N / 128, 128>>>(X, W, D.Y, K, N);
}

template <int NB, class OutT>
static void linear(const Dev &D, bool split, const half *X, int wi, int bi, int K, int N, int act, const float *res,
                   OutT *out) {
    gemm<NB>(D, split, X, D.wh[wi], K, N);
    epilogue<<<(NB * N + 255) / 256, 256>>>(D.Y, D.w[bi], act, res, out, NB, N);
}

static int splits_for(const Dev &D, bool split, int B, int n) {
    if (!split) return 1;
    int want = (4 * D.sms + D.H * B - 1) / (D.H * B);  // about 4 blocks per SM in total
    return std::max(1, std::min(want, (n + 31) / 32));  // and at least 32 keys per block
}

template <int NB>
static void run_op(const Dev &D, bool split, int op, int pos) {
    int d = D.d, H = D.H, F = D.F, n = pos + 1;
    switch (op) {
    case OP_LN1: layernorm_h<<<(NB + 7) / 8, 256>>>(D.x, D.w[W_LN1_G], D.w[W_LN1_B], D.a1, NB, d); break;
    case OP_QKV: linear<NB>(D, split, D.a1, W_QKV, W_BQKV, d, 3 * d, ACT_NONE, (const float *)nullptr, D.qkvn); break;
    case OP_APPEND: append_kv<<<NB, 256>>>(D.qkvn, D.Kc, D.Vc, d, H, pos); break;
    case OP_ATTN: {
        int S = splits_for(D, split, NB, n);
        attn_decode<<<dim3(H, NB, S), 128>>>(D.qkvn, D.Kc, D.Vc, D.pm, D.pl, D.po, d, H, n, S);
        attn_combine<<<dim3(H, NB), DH>>>(D.pm, D.pl, D.po, D.att, d, H, S);
        break;
    }
    case OP_ATTN_OUT: linear<NB>(D, split, D.att, W_O, W_BO, d, d, ACT_NONE, D.x, D.h); break;
    case OP_LN2: layernorm_h<<<(NB + 7) / 8, 256>>>(D.h, D.w[W_LN2_G], D.w[W_LN2_B], D.a2, NB, d); break;
    case OP_FC1: linear<NB>(D, split, D.a2, W_1, W_B1, d, F, ACT_GELU, (const float *)nullptr, D.m); break;
    case OP_FC2: linear<NB>(D, split, D.m, W_2, W_B2, F, d, ACT_NONE, D.h, D.y); break;
    }
}

static void run_op(const Dev &D, bool split, int op, int B, int pos) {
    switch (B) {
    case 1: run_op<1>(D, split, op, pos); break;
    case 4: run_op<4>(D, split, op, pos); break;
    case 16: run_op<16>(D, split, op, pos); break;
    case 32: run_op<32>(D, split, op, pos); break;
    default: fprintf(stderr, "batch %d not compiled in\n", B); exit(1);
    }
}

// d2: five kernels per step. Position and inputs are read from device memory (set_pos, set_inputs).
template <int NB>
static void step_fused(const Dev &D, cudaStream_t st) {
    int d = D.d, H = D.H, F = D.F, S = splits_for(D, true, NB, LMAX);
    const float *nf = nullptr;
    const half *nh = nullptr;
    gemv_fused<NB, true, OUT_QKV><<<dim3(3 * d / 64, d / KS), 128, 0, st>>>(
        D.x, D.w[W_LN1_G], D.w[W_LN1_B], nh, D.wh[W_QKV], D.Y, D.cnt, d, 3 * d, D.w[W_BQKV], ACT_NONE, nf, D.qkvn, D.Kc,
        D.Vc, D.dpos, d, H);
    attn_fused<<<dim3(H, NB, S), 128, 0, st>>>(D.qkvn, D.Kc, D.Vc, D.pm, D.pl, D.po, D.acnt, D.att, d, H, D.dpos, S);
    gemv_fused<NB, false, OUT_FLOAT><<<dim3(d / 64, d / KS), 128, 0, st>>>(
        nf, nf, nf, D.att, D.wh[W_O], D.Y, D.cnt, d, d, D.w[W_BO], ACT_NONE, D.x, D.h, nullptr, nullptr, D.dpos, d, H);
    gemv_fused<NB, true, OUT_HALF><<<dim3(F / 64, d / KS), 128, 0, st>>>(
        D.h, D.w[W_LN2_G], D.w[W_LN2_B], nh, D.wh[W_1], D.Y, D.cnt, d, F, D.w[W_B1], ACT_GELU, nf, D.m, nullptr, nullptr,
        D.dpos, d, H);
    gemv_fused<NB, false, OUT_FLOAT><<<dim3(d / 64, F / KS), 128, 0, st>>>(
        nf, nf, nf, D.m, D.wh[W_2], D.Y, D.cnt, F, d, D.w[W_B2], ACT_NONE, D.h, D.y, nullptr, nullptr, D.dpos, d, H);
}

// d4 at batch 16 and 32: LayerNorm statistics made once (row_sums for x, accumulated by attn_out for h) and every
// matrix-vector product on tensor cores. Six kernels.
template <int NB>
static void step_big(const Dev &D, cudaStream_t st) {
    int d = D.d, H = D.H, F = D.F, S = splits_for(D, true, NB, LMAX);
    const float *nf = nullptr;
    const half *nh = nullptr;
    row_sums<<<NB, 256, 0, st>>>(D.x, d, D.xsum, D.hsum);
    gemv_big<NB, true, OUT_QKV><<<dim3(3 * d / 64, d / KS), 128, 0, st>>>(
        D.x, D.xsum, D.w[W_LN1_G], D.w[W_LN1_B], nh, D.wh[W_QKV], D.Y, D.cnt, d, 3 * d, D.w[W_BQKV], ACT_NONE, nf,
        D.qkvn, nullptr, D.Kc, D.Vc, D.dpos, d, H);
    attn_fused<<<dim3(H, NB, S), 128, 0, st>>>(D.qkvn, D.Kc, D.Vc, D.pm, D.pl, D.po, D.acnt, D.att, d, H, D.dpos, S);
    gemv_big<NB, false, OUT_FLOAT><<<dim3(d / 64, d / KS), 128, 0, st>>>(
        nf, nf, nf, nf, D.att, D.wh[W_O], D.Y, D.cnt, d, d, D.w[W_BO], ACT_NONE, D.x, D.h, D.hsum, nullptr, nullptr,
        D.dpos, d, H);
    gemv_big<NB, true, OUT_HALF><<<dim3(F / 64, d / KS), 128, 0, st>>>(
        D.h, D.hsum, D.w[W_LN2_G], D.w[W_LN2_B], nh, D.wh[W_1], D.Y, D.cnt, d, F, D.w[W_B1], ACT_GELU, nf, D.m,
        nullptr, nullptr, nullptr, D.dpos, d, H);
    gemv_big<NB, false, OUT_FLOAT><<<dim3(d / 64, F / KS), 128, 0, st>>>(
        nf, nf, nf, nf, D.m, D.wh[W_2], D.Y, D.cnt, F, d, D.w[W_B2], ACT_NONE, D.h, D.y, nullptr, nullptr, nullptr,
        D.dpos, d, H);
}

// big: the d4 path, used for batch 16 and 32 (for batch 1 and 4, d4 is d3).
static void step_fused(const Dev &D, int B, cudaStream_t st, bool big = false) {
    switch (B) {
    case 1: step_fused<1>(D, st); break;
    case 4: step_fused<4>(D, st); break;
    case 16: big ? step_big<16>(D, st) : step_fused<16>(D, st); break;
    case 32: big ? step_big<32>(D, st) : step_fused<32>(D, st); break;
    default: fprintf(stderr, "batch %d not compiled in\n", B); exit(1);
    }
}

// d3: the five kernels of d2, captured once per batch size as a CUDA graph and replayed every step: one launch from
// the CPU instead of five, and the GPU gets the whole step's work up front.
static cudaGraphExec_t graph_for(const Dev &D, int B, bool big) {
    static std::map<int, cudaGraphExec_t> graphs;
    int key = B * 2 + big;
    auto it = graphs.find(key);
    if (it != graphs.end()) return it->second;
    cudaStream_t cs;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    cudaGraph_t gr;
    CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal));
    step_fused(D, B, cs, big);
    CK(cudaStreamEndCapture(cs, &gr));
    cudaGraphExec_t ex;
    CK(cudaGraphInstantiate(&ex, gr, 0ULL));
    CK(cudaGraphDestroy(gr));
    CK(cudaStreamDestroy(cs));
    return graphs[key] = ex;
}

static void set_pos(const Dev &D, int pos) { CK(cudaMemcpy(D.dpos, &pos, sizeof pos, cudaMemcpyHostToDevice)); }

// One decode step. d2, d3 and d4 take the position from device memory: call set_pos first.
static void step(const Dev &D, int kind, int B, int pos) {
    if (kind == K_FUSED) return step_fused(D, B, 0);
    if (kind == K_GRAPH || kind == K_ADAPT) {
        CK(cudaGraphLaunch(graph_for(D, B, kind == K_ADAPT), 0));
        return;
    }
    for (int op = 0; op < NOP; op++) run_op(D, kind == K_SPLIT, op, B, pos);
}

// Max |gpu - golden| over B output rows, all of which should equal golden row `pos`.
static double check_rows(const Dev &D, const Golden &g, int B, int pos) {
    std::vector<float> y((size_t)B * D.d);
    CK(cudaMemcpy(y.data(), D.y, y.size() * 4, cudaMemcpyDeviceToHost));
    double e = 0;
    for (int b = 0; b < B; b++)
        for (int c = 0; c < D.d; c++)
            e = std::max(e, (double)std::fabs(y[(size_t)b * D.d + c] - g.y[(size_t)pos * D.d + c]));
    return e;
}

static void set_inputs(const Dev &D, const Golden &g, int B, int pos) {  // every sequence gets golden token `pos`
    for (int b = 0; b < B; b++)
        CK(cudaMemcpy(D.x + (size_t)b * D.d, g.x.data() + (size_t)pos * D.d, D.d * 4, cudaMemcpyHostToDevice));
}

#ifndef DECODE_LIBRARY  // gpt2.cu includes this file for its kernels
int main(int argc, char **argv) {
    const char *golden = argc > 1 ? argv[1] : "data/golden_T1024.bin";
    const char *out_json = argc > 2 ? argv[2] : nullptr;
    print_device();
    Golden g = load_golden(golden);
    int T = g.T, d = g.d, H = g.H, F = g.F;
    if (T > LMAX || d / H != DH || d % 128 || F % 128) {
        fprintf(stderr, "needs T <= %d, head dim 64, d and F multiples of 128\n", LMAX);
        return 1;
    }
    Dev D{};
    D.d = d, D.H = H, D.F = F;
    CK(cudaDeviceGetAttribute(&D.sms, cudaDevAttrMultiProcessorCount, 0));
    for (int i = 0; i < NW; i++) D.w[i] = upload(g.w[i]);
    for (int i : {W_QKV, W_O, W_1, W_2}) {
        size_t n = g.w[i].size();
        D.wh[i] = dalloc<half>(n);
        to_half<<<(unsigned)((n + 255) / 256), 256>>>(D.w[i], D.wh[i], n);
    }
    size_t cache = (size_t)BMAX * H * LMAX * DH;
    D.Kc = dalloc<half>(cache), D.Vc = dalloc<half>(cache);
    D.x = dalloc<float>(BMAX * d), D.h = dalloc<float>(BMAX * d), D.y = dalloc<float>(BMAX * d);
    D.Y = dalloc<float>((size_t)BMAX * F);
    D.a1 = dalloc<half>(BMAX * d), D.qkvn = dalloc<half>(BMAX * 3 * d), D.att = dalloc<half>(BMAX * d);
    D.a2 = dalloc<half>(BMAX * d), D.m = dalloc<half>((size_t)BMAX * F);
    size_t parts = (size_t)BMAX * H * (LMAX / 32);
    D.pm = dalloc<float>(parts), D.pl = dalloc<float>(parts), D.po = dalloc<float>(parts * DH);
    D.cnt = dalloc<int>(64), D.acnt = dalloc<int>(BMAX * H), D.dpos = dalloc<int>(1);
    D.xsum = dalloc<float>(2 * BMAX), D.hsum = dalloc<float>(2 * BMAX);
    CK(cudaDeviceSynchronize());

    const double wbytes = 2.0 * ((double)3 * d * d + (double)d * d + 2.0 * d * F);  // FP16 weights read per step
    printf("T=%d d=%d H=%d F=%d; %.1f MB of FP16 weights read every step; KV cache %.1f KB per token\n", T, d, H, F,
           wbytes / 1e6, 2.0 * 2 * d / 1e3);
    std::vector<Version> versions = {
        {"d0_simple", "one thread per output column; one attention block per (head, sequence)", K_SIMPLE},
        {"d1_split", "split-K matrix-vector products; flash-decoding attention", K_SPLIT},
        {"d2_fused", "d1 in 5 kernels: LayerNorm, epilogue, KV append and combine folded in", K_FUSED},
        {"d3_graph", "d2 captured once as a CUDA graph and replayed every step", K_GRAPH},
        {"d4_adaptive", "d3; at batch 16 and 32, LayerNorm statistics once per step and tensor-core matrix products",
         K_ADAPT},
    };

    // 1. Decode the golden sequence token by token from an empty cache; every position must match the full layer.
    bool all_ok = true;
    for (auto &v : versions) {
        double worst = 0;
        int worst_t = 0;
        for (int t = 0; t < T; t++) {
            set_inputs(D, g, 1, t);
            set_pos(D, t);
            step(D, v.kind, 1, t);
            double e = check_rows(D, g, 1, t);
            if (e > worst) worst = e, worst_t = t;
        }
        bool ok = worst < 5e-2;
        all_ok &= ok;
        printf("%-11s decode of all %d positions from an empty cache: max_err %.1e (at position %d) %s\n", v.name, T,
               worst, worst_t, ok ? "OK" : "WRONG");
    }
    // The cache of sequence 0 now holds positions 0 .. T-1; give every sequence of the batch the same history.
    for (int b = 1; b < BMAX; b++) {
        size_t per = (size_t)H * LMAX * DH, off = (size_t)b * per;
        CK(cudaMemcpy(D.Kc + off, D.Kc, per * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(D.Vc + off, D.Vc, per * 2, cudaMemcpyDeviceToDevice));
    }

    // 2. Time one decode step for each batch size and context length.
    std::vector<int> batches = {1, 4, 16, 32}, positions;
    for (int p : {127, 511, 1023})
        if (p < T) positions.push_back(p);
    std::string js = "{\n \"device\": \"T4\",\n \"weight_bytes\": " + std::to_string((long long)wbytes) +
                     ",\n \"points\": [\n";
    bool first = true;
    printf("%-11s %5s %6s %10s %12s %9s %12s  %s\n", "version", "batch", "ctx", "step_us", "tokens/s", "GB/s",
           "%DRAM roof", "check");
    for (auto &v : versions)
        for (int B : batches)
            for (int pos : positions) {
                set_inputs(D, g, B, pos);
                set_pos(D, pos);
                step(D, v.kind, B, pos);
                CK(cudaDeviceSynchronize());
                double err = check_rows(D, g, B, pos);
                bool ok = err < 5e-2;
                all_ok &= ok;
                double t = time_median([&] { step(D, v.kind, B, pos); }, 30, 5);
                double ops[NOP] = {};
                bool per_op = v.kind <= K_SPLIT;  // d2, d3 and d4 have no separate ops left to time
                for (int op = 0; per_op && op < NOP; op++)
                    ops[op] = time_median([&] { run_op(D, v.kind == K_SPLIT, op, B, pos); }, 30, 5);
                double bytes = wbytes + (double)B * (pos + 1) * 2 * d * 2;  // weights + every cached key and value
                printf("%-11s %5d %6d %10.1f %12.0f %9.1f %11.0f%%  %s (max_err %.1e)\n", v.name, B, pos + 1, t * 1e6,
                       B / t, bytes / t / 1e9, 100 * bytes / t / 232e9, ok ? "OK" : "WRONG", err);
                char buf[512];
                snprintf(buf, sizeof buf,
                         "%s  {\"version\": \"%s\", \"batch\": %d, \"context\": %d, \"seconds\": %.4g, \"bytes\": %.6g,"
                         " \"max_abs_err\": %.3g, \"correct\": %s, \"ops\": {",
                         first ? "" : ",\n", v.name, B, pos + 1, t, bytes, err, ok ? "true" : "false");
                js += buf;
                for (int op = 0; per_op && op < NOP; op++) {
                    snprintf(buf, sizeof buf, "%s\"%s\": %.4g", op ? ", " : "", OP_NAMES[op], ops[op]);
                    js += buf;
                }
                js += "}}";
                first = false;
            }
    js += "\n ],\n \"notes\": {";
    for (size_t i = 0; i < versions.size(); i++)
        js += std::string(i ? ", " : "") + "\"" + versions[i].name + "\": \"" + versions[i].note + "\"";
    js += "}\n}\n";
    // Per-op breakdown of the configuration a chatbot serving one user sees.
    printf("per op, batch 1, context %d (us):", positions.back() + 1);
    for (auto &v : versions) {
        if (v.kind > K_SPLIT) continue;
        set_inputs(D, g, 1, positions.back());
        printf("\n  %-10s", v.name);
        for (int op = 0; op < NOP; op++)
            printf(" %s %.1f", OP_NAMES[op],
                   1e6 * time_median([&] { run_op(D, v.kind == K_SPLIT, op, 1, positions.back()); }, 30, 5));
    }
    printf("\n%s\n", all_ok ? "ALL OK" : "SOMETHING IS WRONG (see above)");
    if (out_json) {
        FILE *f = fopen(out_json, "w");
        if (!f) { perror(out_json); return 1; }
        fputs(js.c_str(), f);
        fclose(f);
        printf("wrote %s\n", out_json);
    }
    return all_ok ? 0 : 1;
}
#endif
