// Check the C forward + backward (layer_train.h) against spec/layer.py's float64 backward, and time them.
//
//   python spec/layer.py --golden-grad --T 256
//   gcc -O3 -march=native gradcheck.c -o gradcheck -lm && ./gradcheck ../data/golden_grad_T256.bin
//
// For every tensor it prints max|C - ref| / max|ref|; all must be below 1e-3 (float32 vs float64).
#include "layer_train.h"

static float *readn(FILE *f, size_t n) {
    float *p = falloc(n);
    if (fread(p, 4, n, f) != n) { fprintf(stderr, "short read\n"); exit(1); }
    return p;
}

static double rel_err(const float *a, const float *ref, size_t n) {
    double e = 0, m = 0;
    for (size_t i = 0; i < n; i++) {
        e = fmax(e, fabs((double)a[i] - ref[i]));
        m = fmax(m, fabs((double)ref[i]));
    }
    return m > 0 ? e / m : e;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "../data/golden_grad_T256.bin";
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 1; }
    char magic[4];
    int dims[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "LDG1", 4) || fread(dims, 4, 4, f) != 4) {
        fprintf(stderr, "%s: not a golden gradient file\n", path);
        return 1;
    }
    Cfg c = {dims[0], dims[1], dims[2], dims[3]};
    size_t off[NPARAM + 1], Td = (size_t)c.T * c.d;
    param_offsets(c, off);
    float *x = readn(f, Td), *W = readn(f, off[NPARAM]), *dy = readn(f, Td), *y_ref = readn(f, Td);
    float *dx_ref = readn(f, Td), *G_ref = readn(f, off[NPARAM]);
    fclose(f);

    Acts A = acts_alloc(c);
    float *G = falloc(off[NPARAM]), *dx = falloc(Td);
    double tf = 1e30, tb = 1e30;
    for (int rep = 0; rep < 5; rep++) {  // best of 5
        memset(G, 0, off[NPARAM] * sizeof(float));
        double t0 = now_s();
        forward(&A, W, off, x);
        double t1 = now_s();
        backward(&A, W, G, off, dy, dx, NULL, NULL);
        double t2 = now_s();
        tf = fmin(tf, t1 - t0);
        tb = fmin(tb, t2 - t1);
    }

    int ok = 1;
    double e;
    printf("T=%d d=%d H=%d F=%d   max|C - ref| / max|ref|  (limit 1e-3)\n", c.T, c.d, c.H, c.F);
    e = rel_err(A.y, y_ref, Td), ok &= e < 1e-3;
    printf("  %-6s %.2e\n", "y", e);
    e = rel_err(dx, dx_ref, Td), ok &= e < 1e-3;
    printf("  %-6s %.2e\n", "dx", e);
    for (int i = 0; i < NPARAM; i++) {
        e = rel_err(G + off[i], G_ref + off[i], off[i + 1] - off[i]);
        ok &= e < 1e-3;
        printf("  d%-5s %.2e\n", PARAM_NAMES[i], e);
    }
    double ff = forward_flops(c);
    printf("forward  %7.2f ms  %6.1f GFLOP/s\n", tf * 1e3, ff / tf / 1e9);
    printf("backward %7.2f ms  %6.1f GFLOP/s  (2x the forward FLOPs)\n", tb * 1e3, 2 * ff / tb / 1e9);
    printf("%s\n", ok ? "GRADIENTS OK" : "GRADIENTS WRONG");
    return ok ? 0 : 2;
}
