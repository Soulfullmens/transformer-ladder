// Plain C++ reference of the layer for the GPU code's per-stage check (L2_gpu/layer.cu). It keeps every
// intermediate (one per op), so when a GPU version is wrong the check can say WHICH op is wrong. Double-precision
// accumulation; only used on small T (it is O(T * d * F) scalar work).
//
// Tested on its own against the NumPy golden output: tests/test_layer.py::test_gpu_reference_matches_golden.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// The golden file of spec/layer.py: "LDR1", int32 T d H F, float32 x, weights (WEIGHT_ORDER), y.
enum { W_LN1_G, W_LN1_B, W_QKV, W_BQKV, W_O, W_BO, W_LN2_G, W_LN2_B, W_1, W_B1, W_2, W_B2, NW };

struct Golden {
    int T = 0, d = 0, H = 0, F = 0;
    std::vector<float> x, w[NW], y;
};

static Golden load_golden(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    char magic[4];
    int dims[4];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "LDR1", 4) || fread(dims, 4, 4, f) != 4) {
        fprintf(stderr, "%s: not a golden file (python spec/layer.py --golden)\n", path);
        exit(1);
    }
    Golden g;
    g.T = dims[0], g.d = dims[1], g.H = dims[2], g.F = dims[3];
    size_t T = g.T, d = g.d, F = g.F;
    size_t n[NW] = {d, d, d * 3 * d, 3 * d, d * d, d, d, d, d * F, F, F * d, d};
    auto rd = [&](std::vector<float> &v, size_t cnt) {
        v.resize(cnt);
        if (fread(v.data(), 4, cnt, f) != cnt) { fprintf(stderr, "%s: truncated\n", path); exit(1); }
    };
    rd(g.x, T * d);
    for (int i = 0; i < NW; i++) rd(g.w[i], n[i]);
    rd(g.y, T * d);
    fclose(f);
    return g;
}

// One output per op, in op order: ln1, qkv, attention, attn_out+res, ln2, fc1+gelu, fc2+res.
enum { S_A1, S_QKV, S_ATT, S_H, S_A2, S_M, S_Y, NSTAGE };
__attribute__((unused)) static const char *STAGE_NAMES[NSTAGE] = {"ln1", "qkv", "attention", "attn_out+res", "ln2", "fc1+gelu", "fc2+res"};

struct RefStages {
    std::vector<float> s[NSTAGE];
};

static void ref_layernorm(const float *x, const float *g, const float *b, float *y, int T, int d) {
    for (int i = 0; i < T; i++) {
        double mu = 0, var = 0;
        for (int j = 0; j < d; j++) mu += x[(size_t)i * d + j];
        mu /= d;
        for (int j = 0; j < d; j++) var += (x[(size_t)i * d + j] - mu) * (x[(size_t)i * d + j] - mu);
        double r = 1.0 / sqrt(var / d + 1e-5);
        for (int j = 0; j < d; j++) y[(size_t)i * d + j] = (float)((x[(size_t)i * d + j] - mu) * r * g[j] + b[j]);
    }
}

// Y[M,N] = A[M,K] W[K,N] + bias (+ res), optional tanh-GELU before the residual.
static void ref_linear(const float *A, const float *W, const float *bias, const float *res, bool gelu, float *Y, int M,
                       int K, int N) {
    std::vector<double> acc(N);
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) acc[j] = bias[j];
        for (int k = 0; k < K; k++) {
            double a = A[(size_t)i * K + k];
            const float *w = W + (size_t)k * N;
            for (int j = 0; j < N; j++) acc[j] += a * w[j];
        }
        for (int j = 0; j < N; j++) {
            double v = acc[j];
            if (gelu) v = 0.5 * v * (1 + tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
            if (res) v += res[(size_t)i * N + j];
            Y[(size_t)i * N + j] = (float)v;
        }
    }
}

static RefStages ref_forward(const Golden &g) {
    int T = g.T, d = g.d, H = g.H, F = g.F, dh = d / H, ld = 3 * d;
    RefStages r;
    size_t sz[NSTAGE] = {(size_t)T * d, (size_t)T * ld, (size_t)T * d, (size_t)T * d, (size_t)T * d, (size_t)T * F,
                         (size_t)T * d};
    for (int i = 0; i < NSTAGE; i++) r.s[i].resize(sz[i]);
    ref_layernorm(g.x.data(), g.w[W_LN1_G].data(), g.w[W_LN1_B].data(), r.s[S_A1].data(), T, d);
    ref_linear(r.s[S_A1].data(), g.w[W_QKV].data(), g.w[W_BQKV].data(), nullptr, false, r.s[S_QKV].data(), T, d, ld);
    const float *qkv = r.s[S_QKV].data();
    std::vector<double> p(T);
    for (int h = 0; h < H; h++)
        for (int i = 0; i < T; i++) {
            double mx = -1e300, sum = 0;
            for (int j = 0; j <= i; j++) {
                double s = 0;
                for (int c = 0; c < dh; c++) s += (double)qkv[(size_t)i * ld + h * dh + c] * qkv[(size_t)j * ld + d + h * dh + c];
                p[j] = s / sqrt((double)dh);
                mx = fmax(mx, p[j]);
            }
            for (int j = 0; j <= i; j++) sum += p[j] = exp(p[j] - mx);
            for (int c = 0; c < dh; c++) {
                double o = 0;
                for (int j = 0; j <= i; j++) o += p[j] * qkv[(size_t)j * ld + 2 * d + h * dh + c];
                r.s[S_ATT][(size_t)i * d + h * dh + c] = (float)(o / sum);
            }
        }
    ref_linear(r.s[S_ATT].data(), g.w[W_O].data(), g.w[W_BO].data(), g.x.data(), false, r.s[S_H].data(), T, d, d);
    ref_layernorm(r.s[S_H].data(), g.w[W_LN2_G].data(), g.w[W_LN2_B].data(), r.s[S_A2].data(), T, d);
    ref_linear(r.s[S_A2].data(), g.w[W_1].data(), g.w[W_B1].data(), nullptr, true, r.s[S_M].data(), T, d, F);
    ref_linear(r.s[S_M].data(), g.w[W_2].data(), g.w[W_B2].data(), r.s[S_H].data(), false, r.s[S_Y].data(), T, F, d);
    return r;
}

// max |a - ref| / max |ref|  (NaN-propagating)
static double rel_err(const std::vector<float> &a, const std::vector<float> &ref) {
    double e = 0, m = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        double t = fabs((double)a[i] - ref[i]);
        if (!(t <= e)) e = t;
        m = fmax(m, fabs((double)ref[i]));
    }
    return m > 0 ? e / m : e;
}
