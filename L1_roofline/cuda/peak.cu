// Measure the roofs of the GPU you actually got: FP32 FMA throughput, FP16 tensor-core throughput (WMMA), and DRAM
// bandwidth. Spec-sheet numbers (T4: 8.1 TFLOP/s FP32, 65 TFLOP/s FP16 tensor, 320 GB/s) assume boost clocks that a
// 70 W T4 often cannot hold, so the roofline uses these measured values, with the spec sheet drawn for reference.
//
//   nvcc -O3 -arch=sm_75 peak.cu -o peak && ./peak ../../results/T4_peak.json
#include <mma.h>

#include "common.cuh"
using namespace nvcuda;

// FP32 FMA throughput: each thread runs CH independent FMA chains (FMA latency ~4 cycles). Several shapes are tried
// (chains x blocks) and the fastest is the roof: the first version of this test (8 chains) measured 6.1 TFLOP/s on a
// T4, the next (16 chains, one wave) only 4.2, while cuBLAS SGEMM reached 6.2-6.7, so a single shape is not trusted.
// The SM clock during the test comes from nvidia-smi (make gpu samples it into results/T4_clocks.csv), not from
// clock64(): the compiler may move clock reads across arithmetic they do not depend on.
template <int CH>
__global__ void fma_peak(float *out, int iters) {
    float a[CH];
    for (int i = 0; i < CH; i++) a[i] = threadIdx.x * 1e-3f + i;
    const float m = 0.999999f, c = 1e-6f;
    for (int it = 0; it < iters; it++) {
#pragma unroll
        for (int i = 0; i < CH; i++) a[i] = fmaf(a[i], m, c);
    }
    float s = 0;
    for (int i = 0; i < CH; i++) s += a[i];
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
    // Use EVERY element. The first T4 run read only x[0] and reported 109 TFLOP/s, 1.7x the chip's 65 TFLOP/s
    // maximum: an impossible number means a broken benchmark. Likely cause: on sm_75 one 16x16x16 mma_sync is four
    // m16n8k8 HMMA instructions, and the compiler may delete the ones that x[0] does not depend on.
    float s = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < c[i].num_elements; j++) s += c[i].x[j];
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

    // Same total work for every shape: 2^16 x 8 x 256 x (8 x SMs) FMAs per launch (~20 ms on a T4).
    const double total_fma = 65536.0 * 8 * 256 * sms * 8;
    const int thr = 256, wave = sms * (p.maxThreadsPerMultiProcessor / thr);
    double fp32 = 0;
    printf("fp32 FMA shapes (chains, blocks):\n");
    for (int ch : {8, 16})
        for (int blk : {wave, 2 * wave, 8 * wave}) {
            int iters = (int)(total_fma / ((double)ch * thr * blk));
            double t = ch == 8 ? time_median([&] { fma_peak<8><<<blk, thr>>>(dummy, iters); }, 20, 3)
                               : time_median([&] { fma_peak<16><<<blk, thr>>>(dummy, iters); }, 20, 3);
            double f = 2.0 * ch * (double)iters * thr * blk / t;
            printf("  %2d chains, %4d blocks: %6.2f TFLOP/s\n", ch, blk, f / 1e12);
            fp32 = f > fp32 ? f : fp32;
        }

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

    printf("fp32 FMA:        %8.2f TFLOP/s (best shape)\n", fp32 / 1e12);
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
