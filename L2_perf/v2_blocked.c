// v2: cache blocking. v1's inner loop streams a whole row of C (up to 12 KB) and a whole row of W per k, so for
// the big matmuls the working set of one i-iteration is far larger than L1, and W (2.4-9.4 MB) is re-read from
// L3/DRAM once per row of A. Here the loops are tiled: a MB x NB tile of C stays in L1 while a KB x NB tile of W
// stays in L2 and is reused by MB rows of A before moving on.
#include "common.h"

const char *VERSION = "v2_blocked";
const char *VERSION_NOTE = "cache-blocked matmul: C tile in L1, W tile in L2";

static float *a, *qkv, *scores, *att, *h, *m;

void layer_init(const Layer *L) {
    size_t T = L->T, d = L->d, F = L->F, H = L->H;
    a = xalloc(T * d * 4);
    qkv = xalloc(T * 3 * d * 4);
    scores = xalloc(H * T * T * 4);
    att = xalloc(T * d * 4);
    h = xalloc(T * d * 4);
    m = xalloc(T * F * 4);
}

// C[M,N] = A[M,K] @ B[K,N] + bias[N]
// Tile sizes: C tile MB x NB = 32 x 256 floats = 32 KB (fits the 48 KB L1d), W tile KB x NB = 128 x 256 floats =
// 128 KB (fits the 2 MB L2 with room for A). Tuned by hand on this machine; see LOG.md.
enum { MB = 32, NB = 256, KB = 128 };
static inline int imin(int a, int b) { return a < b ? a : b; }
static void matmul(const float *A, const float *B, const float *bias, float *C, int M, int K, int N) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) C[(size_t)i * N + j] = bias[j];
    for (int j0 = 0; j0 < N; j0 += NB)
        for (int k0 = 0; k0 < K; k0 += KB)
            for (int i0 = 0; i0 < M; i0 += MB)
                for (int i = i0; i < imin(i0 + MB, M); i++) {
                    float *c = C + (size_t)i * N;
                    for (int k = k0; k < imin(k0 + KB, K); k++) {
                        float aik = A[(size_t)i * K + k];
                        const float *b = B + (size_t)k * N;
                        for (int j = j0; j < imin(j0 + NB, N); j++) c[j] += aik * b[j];
                    }
                }
}

static void layernorm(const float *x, const float *g, const float *b, float *y, int T, int d) {
    for (int i = 0; i < T; i++) {
        float mu = 0, var = 0;
        for (int j = 0; j < d; j++) mu += x[i * d + j];
        mu /= d;
        for (int j = 0; j < d; j++) var += (x[i * d + j] - mu) * (x[i * d + j] - mu);
        var /= d;
        float r = 1.0f / sqrtf(var + 1e-5f);
        for (int j = 0; j < d; j++) y[i * d + j] = (x[i * d + j] - mu) * r * g[j] + b[j];
    }
}

static void attention(const float *qkv, float *out, int T, int d, int H) {
    int dh = d / H, ld = 3 * d;
    float scale = 1.0f / sqrtf((float)dh);
    for (int hd = 0; hd < H; hd++) {
        float *S = scores + (size_t)hd * T * T;
        for (int i = 0; i < T; i++)
            for (int j = 0; j < T; j++) {
                float s = 0;
                for (int k = 0; k < dh; k++) s += qkv[i * ld + hd * dh + k] * qkv[j * ld + d + hd * dh + k];
                S[i * T + j] = j <= i ? s * scale : -INFINITY;
            }
        for (int i = 0; i < T; i++) {
            float mx = -INFINITY, sum = 0;
            for (int j = 0; j < T; j++) mx = fmaxf(mx, S[i * T + j]);
            for (int j = 0; j < T; j++) { S[i * T + j] = expf(S[i * T + j] - mx); sum += S[i * T + j]; }
            for (int j = 0; j < T; j++) S[i * T + j] /= sum;
        }
        for (int i = 0; i < T; i++) {
            float *o = out + i * d + hd * dh;
            for (int k = 0; k < dh; k++) o[k] = 0;
            for (int j = 0; j < T; j++) {
                float p = S[i * T + j];
                const float *v = qkv + j * ld + 2 * d + hd * dh;
                for (int k = 0; k < dh; k++) o[k] += p * v[k];
            }
        }
    }
}

static float gelu(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }

void layer_forward(const Layer *L, const float *x, float *out, double t[NOPS]) {
    int T = L->T, d = L->d, F = L->F, H = L->H;
    TIMED(t, OP_LN1, layernorm(x, L->ln1_g, L->ln1_b, a, T, d));
    TIMED(t, OP_QKV, matmul(a, L->w_qkv, L->b_qkv, qkv, T, d, 3 * d));
    TIMED(t, OP_ATTN, attention(qkv, att, T, d, H));
    TIMED(t, OP_ATTN_OUT, {
        matmul(att, L->w_o, L->b_o, h, T, d, d);
        for (int i = 0; i < T * d; i++) h[i] += x[i];
    });
    TIMED(t, OP_LN2, layernorm(h, L->ln2_g, L->ln2_b, a, T, d));
    TIMED(t, OP_FC1, {
        matmul(a, L->w_1, L->b_1, m, T, d, F);
        for (int i = 0; i < T * F; i++) m[i] = gelu(m[i]);
    });
    TIMED(t, OP_FC2, {
        matmul(m, L->w_2, L->b_2, out, T, F, d);
        for (int i = 0; i < T * d; i++) out[i] += h[i];
    });
}
