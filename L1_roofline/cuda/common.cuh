// Small helpers shared by the CUDA benchmarks.
#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) {                                                                \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            exit(1);                                                                            \
        }                                                                                       \
    } while (0)

// Median of `reps` timed launches of f() (after `warm` untimed ones), in seconds, using CUDA events.
// Median rather than min: on a shared cloud GPU, the minimum is often a clock-boost outlier.
template <class F>
double time_median(F f, int reps = 20, int warm = 3) {
    for (int i = 0; i < warm; i++) f();
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    double ts[256];
    reps = reps > 256 ? 256 : reps;
    for (int i = 0; i < reps; i++) {
        CK(cudaEventRecord(a));
        f();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        ts[i] = ms * 1e-3;
    }
    for (int i = 1; i < reps; i++)  // insertion sort, reps is small
        for (int j = i; j > 0 && ts[j] < ts[j - 1]; j--) { double t = ts[j]; ts[j] = ts[j - 1]; ts[j - 1] = t; }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return ts[reps / 2];
}

static void print_device() {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    int clk_khz = 0, mem_khz = 0;
    cudaDeviceGetAttribute(&clk_khz, cudaDevAttrClockRate, 0);
    cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, 0);
    printf("device: %s, sm_%d%d, %d SMs, boost clock %.0f MHz, mem clock %.0f MHz, %d-bit bus\n", p.name, p.major,
           p.minor, p.multiProcessorCount, clk_khz / 1e3, mem_khz / 1e3, p.memoryBusWidth);
}
