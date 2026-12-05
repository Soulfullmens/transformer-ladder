// v3: register blocking + packing (the BLIS / GotoBLAS structure). v2 is still bound by loads and stores, not
// FMAs: its inner loop does one load of W, one load and one store of C per FMA. Here a 12 x 32 tile of C lives in
// 24 AVX-512 registers for the whole K loop, so each step does 2 vector loads of W + 12 broadcasts of A for
// 24 FMAs. Packing copies a block of A and a block of W into the exact order the microkernel reads them, so the
// microkernel streams contiguous memory, and the packed blocks are sized to sit in L1 (W micro-panel), L2 (A block)
// and L3 (W block).
#include <immintrin.h>

#include "common.h"

const char *VERSION = "v3_microkernel";
const char *VERSION_NOTE = "packed A/W + 12x32 AVX-512 register-blocked microkernel";

// Matmul blocking (see matmul() below):
//   MR x NR = 12 x 32: 24 zmm accumulators + 2 for W + 1 broadcast fits the 32 AVX-512 registers.
//   KC = 256: one W micro-panel (KC x NR floats = 32 KB) stays in the 48 KB L1 across all MR-row strips.
//   MC = 144: the packed A block (MC x KC = 144 KB) stays in L2.
//   NC = 3072: the packed W block (KC x NC = 3 MB) stays in L3.
enum { MR = 12, NR = 32, KC = 256, MC = 144, NC = 3072 };
static float *Apack, *Bpack;

static float *a, *qkv, *scores, *att, *h, *m;

void layer_init(const Layer *L) {
    size_t T = L->T, d = L->d, F = L->F, H = L->H;
    a = xalloc(T * d * 4);
    qkv = xalloc(T * 3 * d * 4);
    scores = xalloc(H * T * T * 4);
    att = xalloc(T * d * 4);
    h = xalloc(T * d * 4);
    m = xalloc(T * F * 4);
    Apack = xalloc((size_t)(MC + MR) * KC * 4);
    Bpack = xalloc((size_t)(NC + NR) * KC * 4);
}

// C[M,N] = A[M,K] @ B[K,N] + bias[N]
static inline int imin(int a, int b) { return a < b ? a : b; }

// A[mc, kc] (row stride lda) -> strips of MR rows, each stored k-major: Ap[strip][k][r]. Rows past mc are zero.
static void pack_A(const float *A, int lda, int mc, int kc, float *Ap) {
    for (int ir = 0; ir < mc; ir += MR)
        for (int k = 0; k < kc; k++)
            for (int r = 0; r < MR; r++) *Ap++ = ir + r < mc ? A[(size_t)(ir + r) * lda + k] : 0.0f;
}

// B[kc, nc] (row stride ldb) -> strips of NR columns, each stored k-major: Bp[strip][k][c]. Columns past nc are zero.
static void pack_B(const float *B, int ldb, int kc, int nc, float *Bp) {
    for (int jr = 0; jr < nc; jr += NR)
        for (int k = 0; k < kc; k++)
            for (int c = 0; c < NR; c++) *Bp++ = jr + c < nc ? B[(size_t)k * ldb + jr + c] : 0.0f;
}

// C[0:mr, 0:nr] += Ap-strip @ Bp-strip
static void kernel(int kc, const float *Ap, const float *Bp, float *C, int ldc, int mr, int nr) {
    __m512 c0[MR], c1[MR];
#pragma GCC unroll 12
    for (int r = 0; r < MR; r++) c0[r] = c1[r] = _mm512_setzero_ps();
    for (int k = 0; k < kc; k++) {
        __m512 b0 = _mm512_load_ps(Bp), b1 = _mm512_load_ps(Bp + 16);
#pragma GCC unroll 12
        for (int r = 0; r < MR; r++) {
            __m512 a = _mm512_set1_ps(Ap[r]);
            c0[r] = _mm512_fmadd_ps(a, b0, c0[r]);
            c1[r] = _mm512_fmadd_ps(a, b1, c1[r]);
        }
        Ap += MR;
        Bp += NR;
    }
    if (mr == MR && nr == NR) {
#pragma GCC unroll 12
        for (int r = 0; r < MR; r++) {
            float *cr = C + (size_t)r * ldc;
            _mm512_storeu_ps(cr, _mm512_add_ps(_mm512_loadu_ps(cr), c0[r]));
            _mm512_storeu_ps(cr + 16, _mm512_add_ps(_mm512_loadu_ps(cr + 16), c1[r]));
        }
    } else {  // edge tile: spill to a buffer, add only the valid part
        float tmp[MR * NR] __attribute__((aligned(64)));
        for (int r = 0; r < MR; r++) {
            _mm512_store_ps(tmp + r * NR, c0[r]);
            _mm512_store_ps(tmp + r * NR + 16, c1[r]);
        }
        for (int r = 0; r < mr; r++)
            for (int j = 0; j < nr; j++) C[(size_t)r * ldc + j] += tmp[r * NR + j];
    }
}

static void matmul(const float *A, const float *B, const float *bias, float *C, int M, int K, int N) {
    for (int i = 0; i < M; i++) memcpy(C + (size_t)i * N, bias, N * sizeof(float));
    for (int jc = 0; jc < N; jc += NC) {
        int nc = imin(NC, N - jc);
        for (int pc = 0; pc < K; pc += KC) {
            int kc = imin(KC, K - pc);
            pack_B(B + (size_t)pc * N + jc, N, kc, nc, Bpack);
            for (int ic = 0; ic < M; ic += MC) {
                int mc = imin(MC, M - ic);
                pack_A(A + (size_t)ic * K + pc, K, mc, kc, Apack);
                for (int jr = 0; jr < nc; jr += NR)
                    for (int ir = 0; ir < mc; ir += MR)
                        kernel(kc, Apack + (size_t)ir * kc, Bpack + (size_t)jr * kc, C + (size_t)(ic + ir) * N + jc + jr,
                               N, imin(MR, mc - ir), imin(NR, nc - jr));
            }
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
