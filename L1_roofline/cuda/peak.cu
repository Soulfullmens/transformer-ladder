// Measure the roofs of the GPU you actually got: FP32 FMA throughput, FP16 tensor-core throughput (WMMA), and DRAM
// bandwidth. Spec-sheet numbers (T4: 8.1 TFLOP/s FP32, 65 TFLOP/s FP16 tensor, 320 GB/s) assume boost clocks that a
// 70 W T4 often cannot hold, so the roofline uses these measured values, with the spec sheet drawn for reference.
//
//   nvcc -O3 -arch=sm_75 peak.cu -o peak && ./peak ../../results/T4_peak.json
#include <mma.h>

#include "common.cuh"
using namespace nvcuda;

// Each thread runs 8 independent FMA chains (FMA latency ~4 cycles; 8 chains x enough warps keeps every lane busy).
__global__ void fma_peak(float *out, int iters) {
    float a[8];
    for (int i = 0; i < 8; i++) a[i] = threadIdx.x * 1e-3f + i;
    const float m = 0.999999f, c = 1e-6f;
    for (int it = 0; it < iters; it++) {
#pragma unroll
        for (int i = 0; i < 8; i++) a[i] = fmaf(a[i], m, c);
    }
    float s = 0;
    for (int i = 0; i < 8; i++) s += a[i];
    if (s == 12345.678f) out[0] = s;  // never true; keeps the loop alive
}

// Each warp runs 4 independent 16x16x16 MMA chains on register-resident fragments: no memory traffic at all.
__global__ void wmma_peak(float *out, int iters) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[4];
    wmma::fill_fragment(a, __float2half(0.001f));
    wmma::fill_fragment(b, __float2half(0.001f));
    for (int i = 0; i < 4; i++) wmma::fill_fragment(c[i], 0.0f);
    for (int it = 0; it < iters; it++) {
#pragma unroll
        for (int i = 0; i < 4; i++) wmma::mma_sync(c[i], a, b, c[i]);
    }
    float s = 0;
    for (int i = 0; i < 4; i++) s += c[i].x[0];
    if (s == 12345.678f) out[0] = s;
}

// Grid-stride float4 copy: reads N and writes N floats.
__global__ void copy_bw(const float4 *__restrict__ in, float4 *__restrict__ out, size_t n4) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x)
        out[i] = in[i];
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "T4_peak.json";
    print_device();
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    int sms = p.multiProcessorCount;
    float *dummy;
    CK(cudaMalloc(&dummy, 4));

    const int it_f = 1 << 16, thr = 256, blk_f = sms * 8;
    double tf = time_median([&] { fma_peak<<<blk_f, thr>>>(dummy, it_f); }, 10, 2);
    double fp32 = 2.0 * 8 * it_f * thr * (double)blk_f / tf;

    const int it_m = 1 << 14, warps = 8, blk_m = sms * 8;
    double tm = time_median([&] { wmma_peak<<<blk_m, warps * 32>>>(dummy, it_m); }, 10, 2);
    double tc = 2.0 * 16 * 16 * 16 * 4 * it_m * warps * (double)blk_m / tm;

    size_t n = (size_t)256 << 20;  // 256 M floats = 1 GiB each way
    float *a, *b;
    CK(cudaMalloc(&a, n * 4));
    CK(cudaMalloc(&b, n * 4));
    CK(cudaMemset(a, 0, n * 4));
    double tb = time_median([&] { copy_bw<<<sms * 16, 512>>>((float4 *)a, (float4 *)b, n / 4); }, 10, 2);
    double bw = 2.0 * n * 4 / tb;
    CK(cudaGetLastError());

    printf("fp32 FMA:        %8.2f TFLOP/s\n", fp32 / 1e12);
    printf("fp16 tensor core:%8.2f TFLOP/s (fp32 accumulate)\n", tc / 1e12);
    printf("DRAM copy:       %8.1f GB/s\n", bw / 1e9);
    printf("ridge points: fp32 %.1f FLOP/B, tensor %.1f FLOP/B\n", fp32 / bw, tc / bw);

    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return 1; }
    fprintf(f, "{\n  \"name\": \"%s (measured)\",\n  \"peak_flops\": %.4g,\n  \"peak_flops_fp32\": %.4g,\n", p.name, tc,
            fp32);
    fprintf(f, "  \"peak_flops_tensor_fp16\": %.4g,\n  \"dram_bw\": %.4g\n}\n", tc, bw);
    fclose(f);
    printf("wrote %s\n", path);
    return 0;
}
