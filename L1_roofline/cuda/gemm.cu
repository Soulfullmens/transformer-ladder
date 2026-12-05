// Layer 1 deliverable: a GEMM kernel ladder on the transformer layer's own matmul shapes, put on a roofline.
//
//   nvcc -O3 -arch=sm_75 gemm.cu -lcublas -o gemm && ./gemm ../../results/T4_gemm.json
//   python L1_roofline/roofline.py --points results/T4_gemm.json --hw results/T4_peak.json
//
// C[M,N] = A[M,K] @ B[K,N], all row-major (A = activations, B = weights), for the layer's three shapes at T = 1024:
//   qkv  1024 x  768 -> 2304      fc1  1024 x  768 -> 3072      fc2  1024 x 3072 -> 768
//
// The ladder (each step and the reason it helps are in L1_roofline/README.md):
//   k0_naive    one thread per output; every operand comes from DRAM/L2 each time
//   k1_smem     32x32 shared-memory tiles: each element loaded from DRAM once per tile, reused 32 times
//   k2_regtile  128x128 block tile, 8x8 outputs per thread in registers: each smem load feeds 8 FMAs
//   k3_wmma     FP16 tensor cores via WMMA (fp32 accumulate): the ceiling moves from 8 to 65 TFLOP/s
//   cuBLAS SGEMM and GemmEx (FP16 tensor core) as the "how far am I from the vendor" reference
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cmath>
#include <functional>
#include <vector>

#include "common.cuh"
using namespace nvcuda;

#define CKB(x)                                                                              \
    do {                                                                                    \
        cublasStatus_t s_ = (x);                                                            \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                  \
            fprintf(stderr, "%s:%d: cuBLAS error %d\n", __FILE__, __LINE__, (int)s_);       \
            exit(1);                                                                        \
        }                                                                                   \
    } while (0)

// ---------------------------------------------------------------- k0: naive
// threadIdx.x walks columns, so a warp reads 32 consecutive floats of B and writes 32 consecutive floats of C
// (coalesced); A[row, k] is the same address for the whole warp (a broadcast).
__global__ void k0_naive(const float *A, const float *B, float *C, int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float s = 0;
    for (int k = 0; k < K; k++) s += A[(size_t)row * K + k] * B[(size_t)k * N + col];
    C[(size_t)row * N + col] = s;
}

// ---------------------------------------------------------------- k1: shared-memory tiling
template <int TS>
__global__ void k1_smem(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[TS][TS], Bs[TS][TS + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TS + ty, col = blockIdx.x * TS + tx;
    float s = 0;
    for (int k0 = 0; k0 < K; k0 += TS) {
        As[ty][tx] = A[(size_t)row * K + k0 + tx];
        Bs[ty][tx] = B[(size_t)(k0 + ty) * N + col];
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TS; k++) s += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[(size_t)row * N + col] = s;
}

// ---------------------------------------------------------------- k2: register tiling
// 256 threads compute a 128x128 tile of C; thread (tr, tc) owns rows tr*8..+8 and cols tc*8..+8 in 64 registers.
// Per k step a thread loads 8 values of A and 8 of B from smem and does 64 FMAs: 8 FMAs per smem load, vs 1 in k1.
// A is stored transposed in smem (As[k][m]) so both inner reads are along a row.
constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
__global__ void __launch_bounds__(256) k2_regtile(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[BK][BM], Bs[BK][BN];
    int tid = threadIdx.x, tr = tid / 16, tc = tid % 16;
    int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    float acc[TM][TN] = {};
    float ra[TM], rb[TN];
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = 0; i < 4; i++) {  // 1024 elements of A and of B, 4 per thread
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
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j += 4)
            *(float4 *)&C[(size_t)(bm + tr * TM + i) * N + bn + tc * TN + j] =
                make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
}

// ---------------------------------------------------------------- k3: tensor cores (WMMA)
// 4 warps compute a 64x64 tile of C; each warp owns 32x32 = 2x2 WMMA 16x16 fragments. Tiles of A (64x32) and
// B (32x64) are staged in smem with 16-byte vector loads; rows are padded by 8 halves to spread smem banks.
constexpr int WM = 64, WN = 64, WK = 32, PAD = 8;
__global__ void __launch_bounds__(128) k3_wmma(const half *A, const half *B, float *C, int M, int N, int K) {
    __shared__ __align__(16) half As[WM][WK + PAD];
    __shared__ __align__(16) half Bs[WK][WN + PAD];
    int tid = threadIdx.x, warp = tid / 32, wy = warp / 2, wx = warp % 2;
    int bm = blockIdx.y * WM, bn = blockIdx.x * WN;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k0 = 0; k0 < K; k0 += WK) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int idx = tid + i * 128;
            int ar = idx / 4, ac = idx % 4 * 8;  // A tile: 64 rows x 4 int4
            *(int4 *)&As[ar][ac] = *(const int4 *)&A[(size_t)(bm + ar) * K + k0 + ac];
            int br = idx / 8, bc = idx % 8 * 8;  // B tile: 32 rows x 8 int4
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
            wmma::store_matrix_sync(&C[(size_t)(bm + wy * 32 + i * 16) * N + bn + wx * 32 + j * 16], acc[i][j], N,
                                    wmma::mem_row_major);
}

__global__ void to_half(const float *x, half *y, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// ---------------------------------------------------------------- driver
struct Shape { const char *name; int M, K, N; };

static double max_rel_err(const std::vector<float> &x, const std::vector<float> &ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < x.size(); i++) {
        double e = fabs((double)x[i] - ref[i]);
        if (!(e <= num)) num = e;  // NaN-propagating
        den = fmax(den, fabs((double)ref[i]));
    }
    return num / den;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "T4_gemm.json";
    print_device();
    cublasHandle_t h;
    CKB(cublasCreate(&h));
    Shape shapes[] = {{"qkv", 1024, 768, 2304}, {"fc1", 1024, 768, 3072}, {"fc2", 1024, 3072, 768}};

    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return 1; }
    fprintf(f, "{\n  \"device\": \"T4\",\n  \"points\": [\n");
    bool first = true;
    int failures = 0;

    for (auto &s : shapes) {
        int M = s.M, K = s.K, N = s.N;
        if (M % 128 || N % 128 || K % 32) { fprintf(stderr, "shape %s not tile-aligned\n", s.name); return 1; }
        size_t nA = (size_t)M * K, nB = (size_t)K * N, nC = (size_t)M * N;
        std::vector<float> hA(nA), hB(nB);
        srand(1);
        for (auto &v : hA) v = rand() / (float)RAND_MAX - 0.5f;
        for (auto &v : hB) v = (rand() / (float)RAND_MAX - 0.5f) * 0.1f;
        float *A, *B, *C, *Cref;
        half *Ah, *Bh;
        CK(cudaMalloc(&A, nA * 4)); CK(cudaMalloc(&B, nB * 4));
        CK(cudaMalloc(&C, nC * 4)); CK(cudaMalloc(&Cref, nC * 4));
        CK(cudaMalloc(&Ah, nA * 2)); CK(cudaMalloc(&Bh, nB * 2));
        CK(cudaMemcpy(A, hA.data(), nA * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(B, hB.data(), nB * 4, cudaMemcpyHostToDevice));
        to_half<<<(nA + 255) / 256, 256>>>(A, Ah, nA);
        to_half<<<(nB + 255) / 256, 256>>>(B, Bh, nB);
        const float one = 1, zero = 0;
        double flops = 2.0 * M * N * K;

        // Row-major C = A B is column-major C^T = B^T A^T, so cuBLAS gets (B, A) with dims (N, M, K).
        auto sgemm = [&] { CKB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &zero, Cref, N)); };
        auto hgemm = [&] {
            CKB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, Bh, CUDA_R_16F, N, Ah, CUDA_R_16F, K, &zero,
                             C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        };
        sgemm();
        CK(cudaDeviceSynchronize());
        std::vector<float> ref(nC), out(nC);
        CK(cudaMemcpy(ref.data(), Cref, nC * 4, cudaMemcpyDeviceToHost));

        struct Run { const char *name; int in_bytes; std::function<void()> f; };
        dim3 b16(16, 16), g16((N + 15) / 16, (M + 15) / 16), b32(32, 32), g32(N / 32, M / 32);
        std::vector<Run> runs = {
            {"k0_naive", 4, [&] { k0_naive<<<g16, b16>>>(A, B, C, M, N, K); }},
            {"k1_smem", 4, [&] { k1_smem<32><<<g32, b32>>>(A, B, C, M, N, K); }},
            {"k2_regtile", 4, [&] { k2_regtile<<<dim3(N / BN, M / BM), 256>>>(A, B, C, M, N, K); }},
            {"cublas_sgemm", 4, [&] { CKB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &zero,
                                                      C, N)); }},
            {"k3_wmma_fp16", 2, [&] { k3_wmma<<<dim3(N / WN, M / WM), 128>>>(Ah, Bh, C, M, N, K); }},
            {"cublas_fp16_tc", 2, hgemm},
        };
        for (auto &r : runs) {
            CK(cudaMemset(C, 0, nC * 4));
            r.f();
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(out.data(), C, nC * 4, cudaMemcpyDeviceToHost));
            double err = max_rel_err(out, ref);
            bool ok = err < (r.in_bytes == 2 ? 2e-2 : 1e-4);  // fp16 inputs carry ~1e-3 rounding each
            failures += !ok;
            double t = time_median(r.f);
            double bytes = (double)(nA + nB) * r.in_bytes + nC * 4.0;
            printf("%-4s %-15s %8.3f ms %8.0f GFLOP/s  rel_err %.1e %s\n", s.name, r.name, t * 1e3, flops / t / 1e9, err,
                   ok ? "OK" : "WRONG");
            fprintf(f, "%s    {\"label\": \"%s\", \"kernel\": \"%s\", \"shape\": \"%s\", \"flops\": %.6g, \"bytes\": %.6g, "
                       "\"seconds\": %.6g, \"dtype\": \"%s\", \"rel_err\": %.3g, \"correct\": %s}",
                    first ? "" : ",\n", r.name, r.name, s.name, flops, bytes, t, r.in_bytes == 2 ? "fp16" : "fp32", err,
                    ok ? "true" : "false");
            first = false;
        }
        cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(Cref); cudaFree(Ah); cudaFree(Bh);
    }
    fprintf(f, "\n  ]\n}\n");
    fclose(f);
    printf("wrote %s%s\n", path, failures ? " (SOME KERNELS WRONG)" : "");
    return failures ? 2 : 0;
}
