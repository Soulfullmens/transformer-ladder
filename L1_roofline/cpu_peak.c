// Measure the two numbers a CPU roofline needs: peak FP32 FLOP/s and peak DRAM bandwidth.
// Also sweeps read bandwidth over working-set sizes, which shows the memory hierarchy (L1 -> L2 -> L3 -> DRAM).
//
//   make cpu-peak            (writes results/cpu_peak.json)
//
// Peak compute: each thread runs NCHAIN independent FMA chains on full-width vector registers.
// FMA latency is ~4 cycles and most cores issue 2 FMAs/cycle, so you need >= 8 independent chains in flight
// to hide latency (Little's law: concurrency = latency x throughput). Fewer chains -> you measure latency, not peak.
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

#define NCHAIN 12
#if defined(__AVX512F__)
typedef __m512 vf;
#define VW 16
#define VSET1 _mm512_set1_ps
#define VFMA _mm512_fmadd_ps
#define VADD _mm512_add_ps
#define VSTORE _mm512_storeu_ps
#define ISA "avx512"
#else
typedef __m256 vf;
#define VW 8
#define VSET1 _mm256_set1_ps
#define VFMA _mm256_fmadd_ps
#define VADD _mm256_add_ps
#define VSTORE _mm256_storeu_ps
#define ISA "avx2"
#endif

static float fma_kernel(long iters) {
    vf acc[NCHAIN];
    for (int i = 0; i < NCHAIN; i++) acc[i] = VSET1(1.0f + i * 1e-3f);
    vf a = VSET1(0.999999f), b = VSET1(1e-7f);
    for (long it = 0; it < iters; it++) {
#pragma GCC unroll 12
        for (int i = 0; i < NCHAIN; i++) acc[i] = VFMA(acc[i], a, b);
    }
    vf s = acc[0];
    for (int i = 1; i < NCHAIN; i++) s = VADD(s, acc[i]);
    float out[VW];
    VSTORE(out, s);
    return out[0];  // returned so the compiler cannot delete the loop
}

static double peak_flops(int threads, long iters) {
    volatile float sink = 0;
    double best = 0;
    for (int rep = 0; rep < 5; rep++) {
        double t0 = now();
#pragma omp parallel num_threads(threads)
        {
            float r = fma_kernel(iters);
#pragma omp atomic
            sink += r;
        }
        double t = now() - t0;
        double f = (double)threads * iters * NCHAIN * VW * 2 / t;
        if (f > best) best = f;
    }
    (void)sink;
    return best;
}

#if defined(__AMX_BF16__)
// AMX matrix-engine peak (BF16 inputs, FP32 accumulate): 4 independent accumulator tiles, operands never reloaded.
// One TDPBF16PS = 16 x 16 x 32 multiply-adds = 16,384 FLOP.
typedef struct {
    uint8_t palette, start_row, reserved[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} __attribute__((packed)) TileConfig;

static double amx_peak(int threads, long iters) {
    if (syscall(SYS_arch_prctl, 0x1023, 18)) return 0;  // ask Linux for AMX tile state; 0 = not available
    static uint16_t buf[16 * 32] __attribute__((aligned(64)));
    float out[16 * 16];
    double best = 0;
    for (int rep = 0; rep < 3; rep++) {
        double t0 = now();
#pragma omp parallel num_threads(threads)
        {
            TileConfig c;
            memset(&c, 0, sizeof c);
            c.palette = 1;
            for (int i = 0; i < 8; i++) { c.colsb[i] = 64; c.rows[i] = 16; }
            _tile_loadconfig(&c);
            _tile_loadd(4, buf, 64); _tile_loadd(5, buf, 64); _tile_loadd(6, buf, 64); _tile_loadd(7, buf, 64);
            _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
            for (long i = 0; i < iters; i++) {
                _tile_dpbf16ps(0, 4, 6);
                _tile_dpbf16ps(1, 4, 7);
                _tile_dpbf16ps(2, 5, 6);
                _tile_dpbf16ps(3, 5, 7);
            }
            _tile_stored(0, out, 64);
            _tile_release();
        }
        double f = (double)threads * iters * 4 * 16384 / (now() - t0);
        if (f > best) best = f;
    }
    return best;
}
#endif

// STREAM-style triad a[i] = b[i] + s*c[i]. Bytes counted as 3 arrays x 4 B (write-allocate traffic is not counted,
// matching STREAM's convention; real DRAM traffic is ~4/3 of this unless the compiler emits non-temporal stores).
static double triad_bw(int threads, size_t n) {
    float *a = aligned_alloc(64, n * 4), *b = aligned_alloc(64, n * 4), *c = aligned_alloc(64, n * 4);
#pragma omp parallel for num_threads(threads)
    for (size_t i = 0; i < n; i++) { a[i] = 0; b[i] = 1; c[i] = 2; }
    double best = 0;
    for (int rep = 0; rep < 6; rep++) {
        double t0 = now();
#pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = 0; i < n; i++) a[i] = b[i] + 3.0f * c[i];
        double t = now() - t0;
        if (rep && 3.0 * 4 * n / t > best) best = 3.0 * 4 * n / t;
    }
    if (a[n / 2] != 7.0f) fprintf(stderr, "triad check failed\n");
    free(a); free(b); free(c);
    return best;
}

// Single-thread read bandwidth at a given working-set size: the memory-hierarchy staircase.
static double read_bw(size_t bytes) {
    size_t n = bytes / 4;
    float *a = aligned_alloc(64, n * 4 + 64);
    for (size_t i = 0; i < n; i++) a[i] = 1.0f;
    long reps = (long)(2e9 / bytes) + 3;
    double best = 0;
    volatile float sink;
    for (int trial = 0; trial < 3; trial++) {
        vf s0 = VSET1(0), s1 = VSET1(0), s2 = VSET1(0), s3 = VSET1(0);
        double t0 = now();
        for (long r = 0; r < reps; r++) {
            for (size_t i = 0; i + 4 * VW <= n; i += 4 * VW) {
#if VW == 16
                s0 = VADD(s0, _mm512_load_ps(a + i));
                s1 = VADD(s1, _mm512_load_ps(a + i + 16));
                s2 = VADD(s2, _mm512_load_ps(a + i + 32));
                s3 = VADD(s3, _mm512_load_ps(a + i + 48));
#else
                s0 = VADD(s0, _mm256_load_ps(a + i));
                s1 = VADD(s1, _mm256_load_ps(a + i + 8));
                s2 = VADD(s2, _mm256_load_ps(a + i + 16));
                s3 = VADD(s3, _mm256_load_ps(a + i + 24));
#endif
            }
        }
        double t = now() - t0;
        float out[VW];
        VSTORE(out, VADD(VADD(s0, s1), VADD(s2, s3)));
        sink = out[0];
        if ((double)bytes * reps / t > best) best = (double)bytes * reps / t;
    }
    (void)sink;
    free(a);
    return best;
}

int main(int argc, char **argv) {
    const char *out = argc > 1 ? argv[1] : "results/cpu_peak.json";
    int nt = omp_get_max_threads();
    long iters = 50 * 1000 * 1000;

    double f1 = peak_flops(1, iters), fn = peak_flops(nt, iters);
    double bw1 = triad_bw(1, 1 << 26), bwn = triad_bw(nt, 1 << 26);  // 3 x 256 MiB
    printf("isa=%s threads=%d\n", ISA, nt);
    printf("peak fp32: 1 thread %.1f GFLOP/s, %d threads %.1f GFLOP/s\n", f1 / 1e9, nt, fn / 1e9);
    printf("triad bw:  1 thread %.1f GB/s,     %d threads %.1f GB/s\n", bw1 / 1e9, nt, bwn / 1e9);
    printf("ridge point (all threads): %.1f FLOP/byte\n", fn / bwn);
    double amx = 0;
#if defined(__AMX_BF16__)
    amx = amx_peak(nt, 2000000);
    if (amx > 0) printf("AMX bf16:  %d threads %.2f TFLOP/s (ridge %.0f FLOP/byte)\n", nt, amx / 1e12, amx / bwn);
#endif

    FILE *f = fopen(out, "w");
    if (!f) { perror(out); return 1; }
    fprintf(f, "{\n  \"name\": \"cpu (%s, %d threads)\",\n  \"isa\": \"%s\",\n  \"threads\": %d,\n", ISA, nt, ISA, nt);
    fprintf(f, "  \"peak_flops\": %.4g,\n  \"peak_flops_1t\": %.4g,\n  \"dram_bw\": %.4g,\n  \"dram_bw_1t\": %.4g,\n",
            fn, f1, bwn, bw1);
    if (amx > 0) fprintf(f, "  \"peak_flops_amx_bf16\": %.4g,\n", amx);
    fprintf(f, "  \"hierarchy_read_bw_1t\": [\n");
    size_t sizes[] = {16 << 10, 32 << 10, 128 << 10, 512 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 512 << 20};
    int ns = sizeof sizes / sizeof sizes[0];
    for (int i = 0; i < ns; i++) {
        double bw = read_bw(sizes[i]);
        printf("read bw @ %8zu KiB: %7.1f GB/s\n", sizes[i] >> 10, bw / 1e9);
        fprintf(f, "    {\"bytes\": %zu, \"bw\": %.4g}%s\n", sizes[i], bw, i + 1 < ns ? "," : "");
    }
    fprintf(f, "  ]\n}\n");
    fclose(f);
    printf("wrote %s\n", out);
    return 0;
}
