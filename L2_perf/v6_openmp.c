// v6: multicore (OpenMP). v0-v5 used one core. Here:
//  - matmul: the threads first pack the shared W block together (one NR-column strip each), then split the C block
//    into MC-row x column-group tiles, scheduled dynamically. Each thread packs its own A block.
//  - attention: K^T for all heads is built in parallel, then (head, 4-row block) pairs are scheduled dynamically,
//    because with a causal mask the last row block visits T/BK = 16 key blocks and the first visits one.
//  - layernorm: rows in parallel.
#include <immintrin.h>
#include <omp.h>

#include "common.h"

const char *VERSION = "v6_openmp";
const char *VERSION_NOTE = "OpenMP across all cores: matmul tiles, attention (head,row-block) pairs, layernorm rows";

// Matmul blocking (see matmul() below):
//   MR x NR = 12 x 32: 24 zmm accumulators + 2 for W + 1 broadcast fits the 32 AVX-512 registers.
//   KC = 256: one W micro-panel (KC x NR floats = 32 KB) stays in the 48 KB L1 across all MR-row strips.
//   MC = 144: the packed A block (MC x KC = 144 KB) stays in L2.
//   NC = 3072: the packed W block (KC x NC = 3 MB) stays in L3.
enum { MR = 12, NR = 32, KC = 256, MC = 144, NC = 3072 };
static float *Apack[64], *Bpack;  // one A buffer per thread

static float *a, *qkv, *kt, *att, *h, *m;

void layer_init(const Layer *L) {
    size_t T = L->T, d = L->d, F = L->F, H = L->H;
    a = xalloc(T * d * 4);
    qkv = xalloc(T * 3 * d * 4);
    kt = xalloc((size_t)H * (d / H) * (T + 64) * 4);  // K^T for every head, each padded by a key block
    if (T % 4) { fprintf(stderr, "v4 needs T %% 4 == 0\n"); exit(1); }
    att = xalloc(T * d * 4);
    h = xalloc(T * d * 4);
    m = xalloc(T * F * 4);
    for (int i = 0; i < omp_get_max_threads() && i < 64; i++) Apack[i] = xalloc((size_t)(MC + MR) * KC * 4);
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

// exp(x), ~1e-7 relative error (+inf for large x). exp(x) = 2^n * 2^f with n = round(x log2 e), |f| <= 0.5;
// 2^f by a degree-6 polynomial, the 2^n scaling by vscalefps. Inputs are clamped so -inf gives 0, not NaN.
static inline __m512 exp512(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    __m512 t = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504f));
    __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 f = _mm512_sub_ps(t, n);
    __m512 p = _mm512_set1_ps(1.5403530e-4f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.3333558e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.6181291e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.5504109e-2f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.4022651e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.9314718e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

// GELU(x) = 0.5 x (1 + tanh(u)) = x / (1 + exp(-2u)),  u = sqrt(2/pi) (x + 0.044715 x^3)
static inline __m512 gelu512(__m512 x) {
    __m512 u = _mm512_mul_ps(x, _mm512_fmadd_ps(_mm512_mul_ps(x, x), _mm512_set1_ps(0.044715f), _mm512_set1_ps(1.0f)));
    __m512 e = exp512(_mm512_mul_ps(u, _mm512_set1_ps(-2.0f * 0.7978845608f)));
    return _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
}
static float gelu(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }

enum { EPI_NONE, EPI_GELU, EPI_RESIDUAL };
typedef struct {
    const float *bias;      // [N]
    int type;
    const float *res;       // residual, same shape and stride as C (EPI_RESIDUAL)
} Epi;

static inline __m512 finish(__m512 acc, const float *c, const float *bias, const float *res, int first, int last,
                            int type) {
    acc = _mm512_add_ps(acc, first ? _mm512_loadu_ps(bias) : _mm512_loadu_ps(c));
    if (last && type == EPI_GELU) acc = gelu512(acc);
    if (last && type == EPI_RESIDUAL) acc = _mm512_add_ps(acc, _mm512_loadu_ps(res));
    return acc;
}

// C[0:mr, 0:nr] (+)= Ap-strip @ Bp-strip, with the epilogue described above. col = column of C[0] in the full
// matrix (for the bias); off = offset of C[0] from the start of C (for the residual).
static void kernel(int kc, const float *Ap, const float *Bp, float *C, int ldc, int mr, int nr, const Epi *ep,
                   int col, size_t off, int first, int last) {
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
    const float *bias = ep->bias + col;
    if (mr == MR && nr == NR) {
#pragma GCC unroll 12
        for (int r = 0; r < MR; r++) {
            float *cr = C + (size_t)r * ldc;
            const float *rr = ep->res ? ep->res + off + (size_t)r * ldc : NULL;
            _mm512_storeu_ps(cr, finish(c0[r], cr, bias, rr, first, last, ep->type));
            _mm512_storeu_ps(cr + 16, finish(c1[r], cr + 16, bias + 16, rr ? rr + 16 : NULL, first, last, ep->type));
        }
    } else {  // edge tile: scalar epilogue on the valid part
        float tmp[MR * NR] __attribute__((aligned(64)));
        for (int r = 0; r < MR; r++) {
            _mm512_store_ps(tmp + r * NR, c0[r]);
            _mm512_store_ps(tmp + r * NR + 16, c1[r]);
        }
        for (int r = 0; r < mr; r++)
            for (int j = 0; j < nr; j++) {
                float *c = C + (size_t)r * ldc + j;
                float v = tmp[r * NR + j] + (first ? bias[j] : *c);
                if (last && ep->type == EPI_GELU) v = gelu(v);
                if (last && ep->type == EPI_RESIDUAL) v += ep->res[off + (size_t)r * ldc + j];
                *c = v;
            }
    }
}

static void matmul(const float *A, const float *B, float *C, int M, int K, int N, Epi ep) {
    enum { JGROUPS = 4 };  // column groups per MC row block: 8 row blocks x 4 groups = 32 tasks for 4 threads
#pragma omp parallel
    {
        float *Ap = Apack[omp_get_thread_num()];
        for (int jc = 0; jc < N; jc += NC) {
            int nc = imin(NC, N - jc);
            int gw = ((nc + NR - 1) / NR + JGROUPS - 1) / JGROUPS * NR;  // group width, a multiple of NR
            for (int pc = 0; pc < K; pc += KC) {
                int kc = imin(KC, K - pc);
#pragma omp for schedule(static)
                for (int jr = 0; jr < nc; jr += NR)
                    pack_B(B + (size_t)pc * N + jc + jr, N, kc, imin(NR, nc - jr), Bpack + (size_t)jr * kc);
                // implicit barrier: Bpack is complete
                int nblk = (M + MC - 1) / MC;
#pragma omp for schedule(dynamic, 1)
                for (int task = 0; task < nblk * JGROUPS; task++) {
                    int ic = task / JGROUPS * MC, g = task % JGROUPS, mc = imin(MC, M - ic);
                    int j_lo = g * gw, j_hi = imin(nc, j_lo + gw);
                    if (j_lo >= j_hi) continue;
                    pack_A(A + (size_t)ic * K + pc, K, mc, kc, Ap);  // redone per group: ~1% of the FLOPs
                    for (int jr = j_lo; jr < j_hi; jr += NR)
                        for (int ir = 0; ir < mc; ir += MR) {
                            size_t off = (size_t)(ic + ir) * N + jc + jr;
                            kernel(kc, Ap + (size_t)ir * kc, Bpack + (size_t)jr * kc, C + off, N, imin(MR, mc - ir),
                                   imin(NR, nc - jr), &ep, jc + jr, off, pc == 0, pc + kc >= K);
                        }
                }
                // implicit barrier: nobody repacks Bpack while it is in use
            }
        }
    }
}

static void layernorm(const float *x, const float *g, const float *b, float *y, int T, int d) {
#pragma omp parallel for schedule(static)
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

enum { RB = 4, BK = 64 };  // query rows per step, keys per block. Requires head dim 64.

// One head, query rows i0..i0+RB-1. q rows have stride ld; kt is K^T for this head ([64][Tpad]); v rows stride ld.
static void attn_rows(const float *q, const float *kt, const float *v, float *o, int i0, int T, int ld, int ldo,
                      float scale) {
    __m512 acc[RB][4];
    float mrow[RB], lrow[RB];
    float p[RB][BK] __attribute__((aligned(64)));
    for (int r = 0; r < RB; r++) {
        mrow[r] = -INFINITY;
        lrow[r] = 0;
        for (int c = 0; c < 4; c++) acc[r][c] = _mm512_setzero_ps();
    }
    const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    int jend = i0 + RB;  // causal: the last row sees keys 0..i0+RB-1
    for (int j0 = 0; j0 < jend; j0 += BK) {
        __m512 s[RB][4];
        for (int r = 0; r < RB; r++)
            for (int c = 0; c < 4; c++) s[r][c] = _mm512_setzero_ps();
        for (int k = 0; k < 64; k++) {
            const float *kr = kt + (size_t)k * (T + 64) + j0;
            __m512 k0 = _mm512_loadu_ps(kr), k1 = _mm512_loadu_ps(kr + 16);
            __m512 k2 = _mm512_loadu_ps(kr + 32), k3 = _mm512_loadu_ps(kr + 48);
#pragma GCC unroll 4
            for (int r = 0; r < RB; r++) {
                __m512 qb = _mm512_set1_ps(q[(size_t)r * ld + k]);
                s[r][0] = _mm512_fmadd_ps(qb, k0, s[r][0]);
                s[r][1] = _mm512_fmadd_ps(qb, k1, s[r][1]);
                s[r][2] = _mm512_fmadd_ps(qb, k2, s[r][2]);
                s[r][3] = _mm512_fmadd_ps(qb, k3, s[r][3]);
            }
        }
        int jn = jend - j0 < BK ? jend - j0 : BK;  // keys in this block that any of the RB rows can see
        for (int r = 0; r < RB; r++) {
            int lim = i0 + r - j0;  // this row sees block columns 0..lim
            __m512 sc = _mm512_set1_ps(scale), mx = _mm512_set1_ps(-INFINITY);
            for (int c = 0; c < 4; c++) {
                __mmask16 ok = _mm512_cmple_epi32_mask(_mm512_add_epi32(lane, _mm512_set1_epi32(16 * c)),
                                                       _mm512_set1_epi32(lim));
                s[r][c] = _mm512_mask_mul_ps(_mm512_set1_ps(-INFINITY), ok, s[r][c], sc);
                mx = _mm512_max_ps(mx, s[r][c]);
            }
            float mnew = fmaxf(mrow[r], _mm512_reduce_max_ps(mx));
            float alpha = expf(mrow[r] - mnew);  // 0 on the first block (mrow = -inf)
            __m512 mb = _mm512_set1_ps(mnew), sum = _mm512_setzero_ps();
            for (int c = 0; c < 4; c++) {
                __m512 e = exp512(_mm512_sub_ps(s[r][c], mb));
                sum = _mm512_add_ps(sum, e);
                _mm512_store_ps(p[r] + 16 * c, e);
            }
            lrow[r] = lrow[r] * alpha + _mm512_reduce_add_ps(sum);
            mrow[r] = mnew;
            __m512 ab = _mm512_set1_ps(alpha);
            for (int c = 0; c < 4; c++) acc[r][c] = _mm512_mul_ps(acc[r][c], ab);
        }
        for (int j = 0; j < jn; j++) {
            const float *vr = v + (size_t)(j0 + j) * ld;
            __m512 v0 = _mm512_loadu_ps(vr), v1 = _mm512_loadu_ps(vr + 16);
            __m512 v2 = _mm512_loadu_ps(vr + 32), v3 = _mm512_loadu_ps(vr + 48);
#pragma GCC unroll 4
            for (int r = 0; r < RB; r++) {
                __m512 pb = _mm512_set1_ps(p[r][j]);
                acc[r][0] = _mm512_fmadd_ps(pb, v0, acc[r][0]);
                acc[r][1] = _mm512_fmadd_ps(pb, v1, acc[r][1]);
                acc[r][2] = _mm512_fmadd_ps(pb, v2, acc[r][2]);
                acc[r][3] = _mm512_fmadd_ps(pb, v3, acc[r][3]);
            }
        }
    }
    for (int r = 0; r < RB; r++) {
        __m512 inv = _mm512_set1_ps(1.0f / lrow[r]);
        for (int c = 0; c < 4; c++) _mm512_storeu_ps(o + (size_t)r * ldo + 16 * c, _mm512_mul_ps(acc[r][c], inv));
    }
}

// K^T for one head, zero-padded to T + 64 columns so the last key block can be loaded whole.
static void transpose_k(const float *k, float *kt, int T, int ld) {
    for (int j = 0; j < T; j++)
        for (int c = 0; c < 64; c++) kt[(size_t)c * (T + 64) + j] = k[(size_t)j * ld + c];
    for (int c = 0; c < 64; c++) memset(kt + (size_t)c * (T + 64) + T, 0, 64 * sizeof(float));
}

static void attention(const float *qkv, float *out, int T, int d, int H) {
    int dh = d / H, ld = 3 * d;
    if (dh != 64) { fprintf(stderr, "v6 attention needs head dim 64\n"); exit(1); }
    float scale = 1.0f / sqrtf((float)dh);
    size_t kts = (size_t)dh * (T + 64);
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int hd = 0; hd < H; hd++) transpose_k(qkv + d + hd * dh, kt + hd * kts, T, ld);
#pragma omp for collapse(2) schedule(dynamic, 4)
        for (int hd = 0; hd < H; hd++)
            for (int i0 = 0; i0 < T; i0 += RB)
                attn_rows(qkv + (size_t)i0 * ld + hd * dh, kt + hd * kts, qkv + 2 * d + hd * dh,
                          out + (size_t)i0 * d + hd * dh, i0, T, ld, d, scale);
    }
}

void layer_forward(const Layer *L, const float *x, float *out, double t[NOPS]) {
    int T = L->T, d = L->d, F = L->F, H = L->H;
    TIMED(t, OP_LN1, layernorm(x, L->ln1_g, L->ln1_b, a, T, d));
    TIMED(t, OP_QKV, matmul(a, L->w_qkv, qkv, T, d, 3 * d, (Epi){L->b_qkv, EPI_NONE, NULL}));
    TIMED(t, OP_ATTN, attention(qkv, att, T, d, H));
    TIMED(t, OP_ATTN_OUT, matmul(att, L->w_o, h, T, d, d, (Epi){L->b_o, EPI_RESIDUAL, x}));
    TIMED(t, OP_LN2, layernorm(h, L->ln2_g, L->ln2_b, a, T, d));
    TIMED(t, OP_FC1, matmul(a, L->w_1, m, T, d, F, (Epi){L->b_1, EPI_GELU, NULL}));
    TIMED(t, OP_FC2, matmul(m, L->w_2, out, T, F, d, (Epi){L->b_2, EPI_RESIDUAL, h}));
}
