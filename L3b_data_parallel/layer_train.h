// Forward pass that keeps its activations, and the backward pass, of the ladder's transformer layer in C (float32).
// Shared by gradcheck.c (checked against spec/layer.py's float64 backward) and dp_train.c (data-parallel training).
//
// All parameters live in ONE contiguous buffer in WEIGHT_ORDER, and so do their gradients. The backward pass
// finishes the gradients in reverse order (w_2/b_2 first, ln1 last), so at every moment the finished gradients form
// a suffix of the buffer. backward() reports each new suffix through a callback: that is what lets dp_train.c start
// all-reducing the late layers' gradients while the early layers' gradients are still being computed.
//
// The math is spec/layer.py's backward(), op by op:
//   out = h + GELU(u) W2 + b2,  u = LN2(h) W1 + b1,  h = x + Attn(LN1(x) Wqkv + bqkv) Wo + bo
// Attention keeps P = softmax(QK^T/sqrt(dh)) per head (T x T): at T = 256 that is 3 MB per sample, cheaper than
// recomputing it as FlashAttention's backward does.
#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int T, d, H, F; } Cfg;

enum { P_LN1_G, P_LN1_B, P_WQKV, P_BQKV, P_WO, P_BO, P_LN2_G, P_LN2_B, P_W1, P_B1, P_W2, P_B2, NPARAM };
__attribute__((unused)) static const char *PARAM_NAMES[NPARAM] = {
    "ln1_g", "ln1_b", "w_qkv", "b_qkv", "w_o", "b_o", "ln2_g", "ln2_b", "w_1", "b_1", "w_2", "b_2"};

// off[i] = start of parameter i in the flat buffer; off[NPARAM] = total count.
static void param_offsets(Cfg c, size_t off[NPARAM + 1]) {
    size_t d = c.d, F = c.F;
    size_t n[NPARAM] = {d, d, d * 3 * d, 3 * d, d * d, d, d, d, d * F, F, F * d, d};
    off[0] = 0;
    for (int i = 0; i < NPARAM; i++) off[i + 1] = off[i] + n[i];
}

static inline double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static inline void *xalloc(size_t bytes) {
    void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", bytes); exit(1); }
    return p;
}
static inline float *falloc(size_t n) { return (float *)xalloc(n * sizeof(float)); }

// ---------------------------------------------------------------------------------------------------------------
// Matmul with arbitrary strides: C[i][j] (+)= sum_k A(i,k) B(k,j), A(i,k) = A[i*ars + k*acs], B(k,j) = B[k*brs + j*bcs].
// Transposes are just swapped strides: X^T has (rs, cs) = (1, ld). Same BLIS structure as L2_perf/v5_fused.c
// (12 x 32 register tile, packed A in L2, packed B in L1/L3); the kernel uses GCC vector types, which compile to
// AVX-512 FMAs on this CPU and to whatever the target has elsewhere.
typedef float v16 __attribute__((vector_size(64)));
typedef float v16u __attribute__((vector_size(64), aligned(4)));
enum { MR = 12, NR = 32, KC = 256, MC = 144, NC = 3072 };
static float *Apack, *Bpack;

static inline int imin(int a, int b) { return a < b ? a : b; }

static void pack_A(const float *A, long rs, long cs, int mc, int kc, float *Ap) {
    for (int ir = 0; ir < mc; ir += MR)
        for (int k = 0; k < kc; k++)
            for (int r = 0; r < MR; r++) *Ap++ = ir + r < mc ? A[(ir + r) * rs + k * cs] : 0.0f;
}

static void pack_B(const float *B, long rs, long cs, int kc, int nc, float *Bp) {
    for (int jr = 0; jr < nc; jr += NR, Bp += (size_t)kc * NR) {
        int nr = imin(NR, nc - jr);
        if (cs == 1) {  // rows of B are contiguous: copy row segments
            for (int k = 0; k < kc; k++)
                for (int c = 0; c < NR; c++) Bp[k * NR + c] = c < nr ? B[k * rs + jr + c] : 0.0f;
        } else {        // B is a transposed view (rs == 1): walk each column contiguously
            for (int c = 0; c < NR; c++)
                for (int k = 0; k < kc; k++) Bp[k * NR + c] = c < nr ? B[k * rs + (jr + c) * cs] : 0.0f;
        }
    }
}

static void kernel(int kc, const float *Ap, const float *Bp, float *C, long ldc, int mr, int nr, int add) {
    v16 c0[MR], c1[MR];
    for (int r = 0; r < MR; r++) c0[r] = c1[r] = (v16){0};
    for (int k = 0; k < kc; k++) {
        v16 b0 = *(const v16 *)Bp, b1 = *(const v16 *)(Bp + 16);
#pragma GCC unroll 12
        for (int r = 0; r < MR; r++) {
            c0[r] += Ap[r] * b0;
            c1[r] += Ap[r] * b1;
        }
        Ap += MR;
        Bp += NR;
    }
    if (mr == MR && nr == NR) {
        for (int r = 0; r < MR; r++) {
            v16u *p = (v16u *)(C + r * ldc), *q = (v16u *)(C + r * ldc + 16);
            *p = add ? *p + c0[r] : c0[r];
            *q = add ? *q + c1[r] : c1[r];
        }
    } else {
        for (int r = 0; r < mr; r++)
            for (int j = 0; j < nr; j++) {
                float v = j < 16 ? c0[r][j] : c1[r][j - 16];
                C[r * ldc + j] = add ? C[r * ldc + j] + v : v;
            }
    }
}

static void gemm(int M, int N, int K, const float *A, long ars, long acs, const float *B, long brs, long bcs, float *C,
                 long ldc, int accumulate) {
    if (!Apack) {
        Apack = falloc((size_t)(MC + MR) * KC);
        Bpack = falloc((size_t)(NC + NR) * KC);
    }
    for (int jc = 0; jc < N; jc += NC) {
        int nc = imin(NC, N - jc);
        for (int pc = 0; pc < K; pc += KC) {
            int kc = imin(KC, K - pc);
            pack_B(B + pc * brs + jc * bcs, brs, bcs, kc, nc, Bpack);
            for (int ic = 0; ic < M; ic += MC) {
                int mc = imin(MC, M - ic);
                pack_A(A + ic * ars + pc * acs, ars, acs, mc, kc, Apack);
                for (int jr = 0; jr < nc; jr += NR)
                    for (int ir = 0; ir < mc; ir += MR)
                        kernel(kc, Apack + (size_t)ir * kc, Bpack + (size_t)jr * kc, C + (ic + ir) * ldc + jc + jr,
                               ldc, imin(MR, mc - ir), imin(NR, nc - jr), accumulate || pc > 0);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
static void add_rows(float *Y, const float *b, int T, int n) {  // Y[i][:] = b
    for (int i = 0; i < T; i++) memcpy(Y + (size_t)i * n, b, n * sizeof(float));
}
static void colsum_add(const float *Y, int T, int n, long ld, float *g) {  // g += sum_i Y[i][:]
    for (int i = 0; i < T; i++)
        for (int j = 0; j < n; j++) g[j] += Y[(size_t)i * ld + j];
}

static void ln_fwd(const float *x, const float *g, const float *b, float *y, float *mean, float *rstd, int T, int d) {
    for (int i = 0; i < T; i++) {
        const float *xi = x + (size_t)i * d;
        float mu = 0, var = 0;
        for (int j = 0; j < d; j++) mu += xi[j];
        mu /= d;
        for (int j = 0; j < d; j++) var += (xi[j] - mu) * (xi[j] - mu);
        float r = 1.0f / sqrtf(var / d + 1e-5f);
        mean[i] = mu;
        rstd[i] = r;
        for (int j = 0; j < d; j++) y[(size_t)i * d + j] = (xi[j] - mu) * r * g[j] + b[j];
    }
}

// dx += LN'(x)^T dy;  dg += sum dy*xhat;  db += sum dy.   dx = rstd (dxhat - mean(dxhat) - xhat mean(dxhat xhat))
static void ln_bwd(const float *x, const float *mean, const float *rstd, const float *g, const float *dy, float *dx,
                   float *dg, float *db, int T, int d) {
    for (int i = 0; i < T; i++) {
        const float *xi = x + (size_t)i * d, *dyi = dy + (size_t)i * d;
        float m1 = 0, m2 = 0;
        for (int j = 0; j < d; j++) {
            float xh = (xi[j] - mean[i]) * rstd[i], dxh = dyi[j] * g[j];
            m1 += dxh;
            m2 += dxh * xh;
            dg[j] += dyi[j] * xh;
            db[j] += dyi[j];
        }
        m1 /= d;
        m2 /= d;
        for (int j = 0; j < d; j++) {
            float xh = (xi[j] - mean[i]) * rstd[i];
            dx[(size_t)i * d + j] += rstd[i] * (dyi[j] * g[j] - m1 - xh * m2);
        }
    }
}

// Everything the forward pass saves for the backward pass, plus backward scratch. One sample (T tokens).
typedef struct {
    Cfg c;
    const float *x;
    float *a1, *mean1, *rstd1, *qkv, *p, *att, *h, *a2, *mean2, *rstd2, *u, *th, *gl, *y;
    float *dh, *du, *da, *datt, *dp, *dqkv;
} Acts;

static Acts acts_alloc(Cfg c) {
    size_t T = c.T, d = c.d, F = c.F, H = c.H;
    Acts A = {.c = c};
    A.a1 = falloc(T * d), A.mean1 = falloc(T), A.rstd1 = falloc(T), A.qkv = falloc(T * 3 * d);
    A.p = falloc(H * T * T), A.att = falloc(T * d), A.h = falloc(T * d), A.a2 = falloc(T * d);
    A.mean2 = falloc(T), A.rstd2 = falloc(T), A.u = falloc(T * F), A.th = falloc(T * F), A.gl = falloc(T * F);
    A.y = falloc(T * d);
    A.dh = falloc(T * d), A.du = falloc(T * F), A.da = falloc(T * d), A.datt = falloc(T * d), A.dp = falloc(T * T);
    A.dqkv = falloc(T * 3 * d);
    return A;
}

#define PRM(i) (W + off[i])

// y = layer(x). W is the flat parameter buffer. The result is in A->y.
static void forward(Acts *A, const float *W, const size_t *off, const float *x) {
    int T = A->c.T, d = A->c.d, H = A->c.H, F = A->c.F, dh = d / H, ld = 3 * d;
    const float c = 0.7978845608f, scale = 1.0f / sqrtf((float)dh);
    A->x = x;
    ln_fwd(x, PRM(P_LN1_G), PRM(P_LN1_B), A->a1, A->mean1, A->rstd1, T, d);
    add_rows(A->qkv, PRM(P_BQKV), T, ld);
    gemm(T, ld, d, A->a1, d, 1, PRM(P_WQKV), ld, 1, A->qkv, ld, 1);
    for (int hd = 0; hd < H; hd++) {
        const float *q = A->qkv + hd * dh, *k = q + d, *v = q + 2 * d;
        float *P = A->p + (size_t)hd * T * T;
        gemm(T, T, dh, q, ld, 1, k, 1, ld, P, T, 0);  // S = Q K^T (full square; the causal half is discarded below)
        for (int i = 0; i < T; i++) {
            float *r = P + (size_t)i * T, mx = -INFINITY, s = 0;
            for (int j = 0; j <= i; j++) mx = fmaxf(mx, r[j] * scale);
            for (int j = 0; j <= i; j++) s += r[j] = expf(r[j] * scale - mx);
            for (int j = 0; j <= i; j++) r[j] /= s;
            for (int j = i + 1; j < T; j++) r[j] = 0;
        }
        gemm(T, dh, T, P, T, 1, v, ld, 1, A->att + hd * dh, d, 0);  // O = P V
    }
    for (int i = 0; i < T * d; i++) A->h[i] = x[i] + PRM(P_BO)[i % d];
    gemm(T, d, d, A->att, d, 1, PRM(P_WO), d, 1, A->h, d, 1);
    ln_fwd(A->h, PRM(P_LN2_G), PRM(P_LN2_B), A->a2, A->mean2, A->rstd2, T, d);
    add_rows(A->u, PRM(P_B1), T, F);
    gemm(T, F, d, A->a2, d, 1, PRM(P_W1), F, 1, A->u, F, 1);
    for (size_t i = 0; i < (size_t)T * F; i++) {
        float u = A->u[i], t = tanhf(c * (u + 0.044715f * u * u * u));
        A->th[i] = t;
        A->gl[i] = 0.5f * u * (1 + t);
    }
    for (int i = 0; i < T * d; i++) A->y[i] = A->h[i] + PRM(P_B2)[i % d];
    gemm(T, d, F, A->gl, F, 1, PRM(P_W2), d, 1, A->y, d, 1);
}

// Called with i when the gradients of parameters i..NPARAM-1 are final for this sample.
typedef void (*ReadyFn)(int first_param, void *ctx);

// G += dL/dW, dx = dL/dx (dx may be NULL), for the sample of the last forward(). dy = dL/dy.
static void backward(Acts *A, const float *W, float *G, const size_t *off, const float *dy, float *dx, ReadyFn ready,
                     void *ctx) {
    int T = A->c.T, d = A->c.d, H = A->c.H, F = A->c.F, dh = d / H, ld = 3 * d;
    const float c = 0.7978845608f, scale = 1.0f / sqrtf((float)dh);
#define GRD(i) (G + off[i])
#define READY(i) do { if (ready) ready(i, ctx); } while (0)
    // out = h + gl W2 + b2
    colsum_add(dy, T, d, d, GRD(P_B2));
    gemm(F, d, T, A->gl, 1, F, dy, d, 1, GRD(P_W2), d, 1);  // dW2 += gl^T dy
    READY(P_W2);
    gemm(T, F, d, dy, d, 1, PRM(P_W2), 1, d, A->du, F, 0);  // dgl = dy W2^T
    for (size_t i = 0; i < (size_t)T * F; i++) {
        float u = A->u[i], t = A->th[i];
        A->du[i] *= 0.5f * (1 + t) + 0.5f * u * (1 - t * t) * c * (1 + 3 * 0.044715f * u * u);
    }
    colsum_add(A->du, T, F, F, GRD(P_B1));
    gemm(d, F, T, A->a2, 1, d, A->du, F, 1, GRD(P_W1), F, 1);  // dW1 += a2^T du
    READY(P_W1);
    gemm(T, d, F, A->du, F, 1, PRM(P_W1), 1, F, A->da, d, 0);  // da = du W1^T
    memcpy(A->dh, dy, (size_t)T * d * sizeof(float));          // the residual path
    ln_bwd(A->h, A->mean2, A->rstd2, PRM(P_LN2_G), A->da, A->dh, GRD(P_LN2_G), GRD(P_LN2_B), T, d);
    READY(P_LN2_G);
    // h = x + att Wo + bo
    colsum_add(A->dh, T, d, d, GRD(P_BO));
    gemm(d, d, T, A->att, 1, d, A->dh, d, 1, GRD(P_WO), d, 1);
    READY(P_WO);
    gemm(T, d, d, A->dh, d, 1, PRM(P_WO), 1, d, A->datt, d, 0);
    for (int hd = 0; hd < H; hd++) {
        const float *q = A->qkv + hd * dh, *k = q + d, *v = q + 2 * d, *P = A->p + (size_t)hd * T * T;
        const float *dO = A->datt + hd * dh;
        float *dq = A->dqkv + hd * dh, *dk = dq + d, *dv = dq + 2 * d, *dP = A->dp;
        gemm(T, T, dh, dO, d, 1, v, 1, ld, dP, T, 0);    // dP = dO V^T
        gemm(T, dh, T, P, 1, T, dO, d, 1, dv, ld, 0);    // dV = P^T dO
        for (int i = 0; i < T; i++) {                    // dS = P (dP - rowsum(dP P)) / sqrt(dh)
            const float *pr = P + (size_t)i * T;
            float *r = dP + (size_t)i * T, s = 0;
            for (int j = 0; j <= i; j++) s += r[j] * pr[j];
            for (int j = 0; j <= i; j++) r[j] = pr[j] * (r[j] - s) * scale;
            for (int j = i + 1; j < T; j++) r[j] = 0;
        }
        gemm(T, dh, T, dP, T, 1, k, ld, 1, dq, ld, 0);  // dQ = dS K
        gemm(T, dh, T, dP, 1, T, q, ld, 1, dk, ld, 0);  // dK = dS^T Q
    }
    colsum_add(A->dqkv, T, ld, ld, GRD(P_BQKV));
    gemm(d, ld, T, A->a1, 1, d, A->dqkv, ld, 1, GRD(P_WQKV), ld, 1);
    READY(P_WQKV);
    float *dxx = dx ? dx : A->datt;  // datt is free now
    gemm(T, d, ld, A->dqkv, ld, 1, PRM(P_WQKV), 1, ld, A->da, d, 0);
    memcpy(dxx, A->dh, (size_t)T * d * sizeof(float));
    ln_bwd(A->x, A->mean1, A->rstd1, PRM(P_LN1_G), A->da, dxx, GRD(P_LN1_G), GRD(P_LN1_B), T, d);
    READY(P_LN1_G);
#undef GRD
#undef READY
}

// Matmul FLOPs of one forward pass (the attention matmuls counted over the full T x T square, as computed).
__attribute__((unused)) static double forward_flops(Cfg c) {
    double T = c.T, d = c.d, F = c.F;
    return 2 * T * (3 * d * d + d * d + 2 * d * F) + 2 * 2 * T * T * d;
}
