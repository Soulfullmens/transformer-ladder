// v0: the textbook version. Written the way the math reads, one op at a time, single thread.
//  - matmul is the i-j-k triple loop: the inner loop walks down a column of W (stride N floats).
//  - attention materializes the full [H, T, T] score matrix, including the masked upper triangle.
//  - every op is its own pass over memory.
// Compiled with the same -O3 -march=native as every other version: the baseline is not handicapped.
#include "common.h"

const char *VERSION = "v0_naive";
const char *VERSION_NOTE = "textbook i-j-k matmul, full TxT scores, one pass per op";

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
static void matmul(const float *A, const float *B, const float *bias, float *C, int M, int K, int N) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float s = 0;
            for (int k = 0; k < K; k++) s += A[i * K + k] * B[k * N + j];
            C[i * N + j] = s + bias[j];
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
        for (int i = 0; i < T; i++)
            for (int k = 0; k < dh; k++) {
                float s = 0;
                for (int j = 0; j < T; j++) s += S[i * T + j] * qkv[j * ld + 2 * d + hd * dh + k];
                out[i * d + hd * dh + k] = s;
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
