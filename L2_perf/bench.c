// Times one version of the layer and checks it against the golden output.
//
//   bin/v3 data/golden_T1024.bin results/L2_v3.json
//
// Reports the best of several runs (minimum time is the least noisy estimator for a CPU-bound kernel on a
// shared machine), per-op times from that run, GFLOP/s, and the max error against the float64 reference.
#include "common.h"

// A version may define its own error tolerance (v7 runs the matmuls in BF16). It is a weak reference: versions that
// don't define it leave its address NULL and get the FP32 default.
extern const double VERSION_TOL __attribute__((weak));
extern const char *const VERSION_PRECISION __attribute__((weak));  // "bf16" for the AMX versions; default "fp32"

static float *take(float **cur, size_t n) {
    float *p = *cur;
    *cur += n;
    return p;
}

static Layer load_golden(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    char magic[4];
    int dims[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "LDR1", 4) || fread(dims, 4, 4, f) != 4) {
        fprintf(stderr, "%s: not a golden file (run: python spec/layer.py --golden)\n", path);
        exit(1);
    }
    Layer L = {.T = dims[0], .d = dims[1], .H = dims[2], .F = dims[3]};
    size_t T = L.T, d = L.d, F = L.F;
    size_t n = T * d + (2 * d) + (d * 3 * d + 3 * d) + (d * d + d) + (2 * d) + (d * F + F) + (F * d + d) + T * d;
    float *buf = xalloc(n * 4), *c = buf;
    if (fread(buf, 4, n, f) != n) { fprintf(stderr, "%s: truncated\n", path); exit(1); }
    fclose(f);
    L.x = take(&c, T * d);
    L.ln1_g = take(&c, d); L.ln1_b = take(&c, d);
    L.w_qkv = take(&c, d * 3 * d); L.b_qkv = take(&c, 3 * d);
    L.w_o = take(&c, d * d); L.b_o = take(&c, d);
    L.ln2_g = take(&c, d); L.ln2_b = take(&c, d);
    L.w_1 = take(&c, d * F); L.b_1 = take(&c, F);
    L.w_2 = take(&c, F * d); L.b_2 = take(&c, d);
    L.y_ref = take(&c, T * d);
    return L;
}

static double total_flops(const Layer *L) {  // must match op_inventory() in spec/layer.py
    double T = L->T, d = L->d, F = L->F, H = L->H, dh = d / H, tri = T * (T + 1) / 2;
    return 8 * T * d * 2 + (2 * T * d * 3 * d + T * 3 * d) + H * (4 * tri * dh + 5 * tri) +
           (2 * T * d * d + 2 * T * d) + (2 * T * d * F + 10 * T * F) + (2 * T * F * d + 2 * T * d);
}

int main(int argc, char **argv) {
    const char *golden = argc > 1 ? argv[1] : "data/golden_T1024.bin";
    const char *out_json = argc > 2 && argv[2][0] ? argv[2] : NULL;
    double budget = argc > 3 ? atof(argv[3]) : 3.0;  // seconds of timed runs

    Layer L = load_golden(golden);
    float *out = xalloc((size_t)L.T * L.d * 4);
    layer_init(&L);

    // One run first. If it already used the time budget (the slow early versions), that run is the result;
    // otherwise it was a warm-up and we keep the best of the following runs.
    double t[NOPS] = {0}, best_t[NOPS];
    double t0 = now_s();
    layer_forward(&L, L.x, out, t);
    double best = now_s() - t0, spent = best;
    memcpy(best_t, t, sizeof t);
    int runs = 1;
    if (best < budget) {
        best = 1e30;
        while (spent < budget && runs < 50) {
            memset(t, 0, sizeof t);
            t0 = now_s();
            layer_forward(&L, L.x, out, t);
            double dt = now_s() - t0;
            spent += dt;
            runs++;
            if (dt < best) { best = dt; memcpy(best_t, t, sizeof t); }
        }
    }

    double max_err = 0, ref_max = 0;
    for (size_t i = 0; i < (size_t)L.T * L.d; i++) {
        double e = fabs((double)out[i] - L.y_ref[i]);
        if (!(e <= max_err)) max_err = e;  // NaN-propagating max
        if (fabs(L.y_ref[i]) > ref_max) ref_max = fabs(L.y_ref[i]);
    }
    double tol = &VERSION_TOL ? VERSION_TOL : 1e-3;
    int ok = max_err < tol;
    double fl = total_flops(&L);

    printf("%-14s %9.2f ms  %7.1f GFLOP/s  max_err %.1e %s  (%d runs)\n", VERSION, best * 1e3, fl / best / 1e9,
           max_err, ok ? "OK" : "WRONG", runs);
    for (int i = 0; i < NOPS; i++) printf("    %-14s %9.2f ms\n", OP_NAMES[i], best_t[i] * 1e3);

    if (out_json) {
        FILE *f = fopen(out_json, "w");
        if (!f) { perror(out_json); return 1; }
        fprintf(f, "{\n  \"version\": \"%s\",\n  \"note\": \"%s\",\n  \"T\": %d, \"d\": %d, \"H\": %d, \"F\": %d,\n",
                VERSION, VERSION_NOTE, L.T, L.d, L.H, L.F);
        fprintf(f, "  \"precision\": \"%s\",\n", &VERSION_PRECISION ? VERSION_PRECISION : "fp32");
        fprintf(f, "  \"seconds\": %.6g,\n  \"flops\": %.6g,\n  \"max_abs_err\": %.3g,\n  \"correct\": %s,\n",
                best, fl, max_err, ok ? "true" : "false");
        fprintf(f, "  \"runs\": %d,\n  \"ops\": {", runs);
        for (int i = 0; i < NOPS; i++) fprintf(f, "%s\"%s\": %.6g", i ? ", " : "", OP_NAMES[i], best_t[i]);
        fprintf(f, "}\n}\n");
        fclose(f);
    }
    return ok ? 0 : 2;
}
