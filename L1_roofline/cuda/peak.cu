// Measure the roofs of the GPU you actually got: FP32 FMA throughput, FP16 tensor-core throughput (WMMA), and DRAM
// bandwidth. Spec-sheet numbers (T4: 8.1 TFLOP/s FP32, 65 TFLOP/s FP16 tensor, 320 GB/s) assume boost clocks that a
// 70 W T4 often cannot hold, so the roofline uses these measured values, with the spec sheet drawn for reference.
//
//   nvcc -O3 -arch=sm_75 peak.cu -o peak && ./peak ../../results/T4_peak.json
#include <mma.h>

#include "common.cuh"
using namespace nvcuda;

// Each thread runs 16 independent FMA chains (FMA latency ~4 cycles), unrolled so loop overhead is negligible.
// Thread 0 of block 0 records how many SM clock cycles the kernel took: launched as ONE wave (every block resident at
// once), cycles / wall time is the clock the SMs actually ran at, which a 70 W T4 lowers when it gets hot.
__global__ void fma_peak(float *out, long long *cycles, int iters) {
    long long t0 = clock64();
    float a[16];
    for (int i = 0; i < 16; i++) a[i] = threadIdx.x * 1e-3f + i;
    const float m = 0.999999f, c = 1e-6f;
#pragma unroll 4
    for (int it = 0; it < iters; it++) {
#pragma unroll
        for (int i = 0; i < 16; i++) a[i] = fmaf(a[i], m, c);
    }
    float s = 0;
    for (int i = 0; i < 16; i++) s += a[i];
    if (s == 12345.678f) out[0] = s;  // never true; keeps the loop alive
    if (blockIdx.x == 0 && threadIdx.x == 0) *cycles = clock64() - t0;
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
    long long *cyc, cycles;
    CK(cudaMalloc(&dummy, 4));
    CK(cudaMalloc(&cyc, 8));

    const int it_f = 1 << 16, thr = 256, blk_f = sms * (p.maxThreadsPerMultiProcessor / thr);  // exactly one wave
    double tf = time_median([&] { fma_peak<<<blk_f, thr>>>(dummy, cyc, it_f); }, 10, 2);
    double fp32 = 2.0 * 16 * it_f * thr * (double)blk_f / tf;
    CK(cudaMemcpy(&cycles, cyc, 8, cudaMemcpyDeviceToHost));
    double mhz = cycles / tf / 1e6;
    int boost_khz;  // cudaDeviceProp::clockRate was removed in CUDA 13; the attribute works everywhere
    CK(cudaDeviceGetAttribute(&boost_khz, cudaDevAttrClockRate, 0));
    double boost_mhz = boost_khz / 1e3, fp32_at_boost = fp32 * boost_mhz / mhz;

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

    printf("fp32 FMA:        %8.2f TFLOP/s at a measured %.0f MHz (%.2f TFLOP/s at the %.0f MHz boost clock)\n",
           fp32 / 1e12, mhz, fp32_at_boost / 1e12, boost_mhz);
    printf("fp16 tensor core:%8.2f TFLOP/s (fp32 accumulate)\n", tc / 1e12);
    printf("DRAM copy:       %8.1f GB/s\n", bw / 1e9);
    printf("ridge points: fp32 %.1f FLOP/B, tensor %.1f FLOP/B\n", fp32 / bw, tc / bw);

    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return 1; }
    fprintf(f, "{\n  \"name\": \"%s (measured)\",\n  \"peak_flops\": %.4g,\n  \"peak_flops_fp32\": %.4g,\n", p.name, tc,
            fp32);
    fprintf(f, "  \"peak_flops_tensor_fp16\": %.4g,\n  \"dram_bw\": %.4g,\n", tc, bw);
    fprintf(f, "  \"sm_clock_mhz_during_fp32_test\": %.0f,\n  \"boost_clock_mhz\": %.0f\n}\n", mhz, boost_mhz);
    fclose(f);
    printf("wrote %s\n", path);
    return 0;
}
