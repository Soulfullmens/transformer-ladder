// v7: matrix engine (Intel AMX, BF16). v6 runs the matmuls on the AVX-512 FMA units, whose measured roof is
// 683 GFLOP/s on 4 cores. This CPU also has AMX: per core, 8 tile registers of 16 rows x 64 bytes and a unit that
// multiplies a 16x32 BF16 tile by a 32x16 BF16 tile into a 16x16 FP32 tile in one instruction (TDPBF16PS).
// Measured roof: 12.1 TFLOP/s on 4 cores, 18x the FMA roof. It is the CPU's version of a GPU tensor core.
//  - Weights are converted to BF16 and pre-packed ONCE, at load time, into AMX's "VNNI" layout (pairs of rows
//    interleaved), so a weight tile is a plain strided tile load. Activations need no packing at all: a row-major BF16
//    matrix is already a valid A operand.
//  - Each 32x32 block of C is 4 accumulator tiles (2x2); per 32-wide K step: 2 A tiles + 2 B tiles, 4 TDPBF16PS.
//  - The producers write BF16 directly: LayerNorm emits BF16, the fc1 epilogue emits GELU output in BF16, so the
//    matmul inputs never exist in FP32. Accumulation stays FP32. Attention and softmax stay FP32 (v6 code).
// The price is precision: BF16 keeps 8 bits of mantissa (~3 significant digits), so the error vs the float64
// reference grows from ~1e-6 to ~1e-2. The same trade every GPU makes with FP16/BF16 tensor cores.
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "common.h"

const char *VERSION = "v7_amx";
const char *VERSION_NOTE = "matmuls on the AMX matrix engine in BF16 (FP32 accumulate), weights pre-packed once";
const double VERSION_TOL = 5e-2;  // BF16 inputs; see the header comment
const char *const VERSION_PRECISION = "bf16";

typedef struct {
    __bf16 *v;  // VNNI layout: v[(k / 2) * 2N + 2n + k % 2] = W[k][n]
    int K, N;
} PackedW;

static PackedW pw_qkv, pw_o, pw_1, pw_2;
static __bf16 *a_b, *att_b, *m_b;
static float *qkv, *kt, *att, *h;

static PackedW pack_vnni(const float *W, int K, int N) {
    PackedW p = {xalloc((size_t)K * N * 2), K, N};
#pragma omp parallel for
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) p.v[(size_t)(k / 2) * 2 * N + 2 * n + k % 2] = (__bf16)W[(size_t)k * N + n];
    return p;
}

void layer_init(const Layer *L) {
    size_t T = L->T, d = L->d, F = L->F, H = L->H;
    if (T % 32 || d % 32 || F % 32 || d / H != 64) {
        fprintf(stderr, "v7 needs T, d, F multiples of 32 and head dim 64\n");
        exit(1);
    }
    // Linux keeps AMX tile state off until a process asks for it (ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA).
    if (syscall(SYS_arch_prctl, 0x1023, 18)) {
        perror("AMX not available (arch_prctl)");
        exit(1);
    }
    pw_qkv = pack_vnni(L->w_qkv, d, 3 * d);
    pw_o = pack_vnni(L->w_o, d, d);
    pw_1 = pack_vnni(L->w_1, d, F);
    pw_2 = pack_vnni(L->w_2, F, d);
    a_b = xalloc(T * d * 2);
    att_b = xalloc(T * d * 2);
    m_b = xalloc(T * F * 2);
    qkv = xalloc(T * 3 * d * 4);
    kt = xalloc(H * (d / H) * (T + 64) * 4);
    att = xalloc(T * d * 4);
    h = xalloc(T * d * 4);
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
enum { EPI_NONE, EPI_GELU, EPI_RESIDUAL };
typedef struct {
    const float *bias;  // [N]
    int type;
    const float *res;   // residual [M][N] (EPI_RESIDUAL)
} Epi;

typedef struct {
    uint8_t palette, start_row, reserved[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} __attribute__((packed)) TileConfig;

// Tile configuration is per-thread state: every tile is 16 rows x 64 bytes (16 FP32 or 32 BF16 per row).
static void amx_configure_thread(void) {
    static __thread int done;
    if (done) return;
    TileConfig c;
    memset(&c, 0, sizeof c);
    c.palette = 1;
    for (int i = 0; i < 8; i++) {
        c.colsb[i] = 64;
        c.rows[i] = 16;
    }
    _tile_loadconfig(&c);
    done = 1;
}

static inline void store_bf16(__bf16 *p, __m512 v) { _mm256_storeu_si256((__m256i *)p, (__m256i)_mm512_cvtneps_pbh(v)); }

// C[M,N] = epilogue(A[M,K] @ W + bias). A is row-major BF16; W is pre-packed. Output goes to Cf (FP32) or Cb (BF16).
// Work is split into MB x NB tasks; NB is chosen so a task's weight columns (K x NB BF16) stay in the 2 MB L2 while
// the task walks its rows.
static void matmul(const __bf16 *A, const PackedW *W, int M, Epi ep, float *Cf, __bf16 *Cb) {
    const int K = W->K, N = W->N, MB = 128;
    int NB = (1 << 20) / (2 * K) / 32 * 32;
    NB = NB < 32 ? 32 : NB > 256 ? 256 : NB;
    int tm = (M + MB - 1) / MB, tn = (N + NB - 1) / NB;
#pragma omp parallel
    {
        amx_configure_thread();
        float tmp[32 * 32] __attribute__((aligned(64)));
#pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < tm * tn; task++) {
            int i0 = task / tn * MB, j0 = task % tn * NB;
            int i1 = i0 + MB < M ? i0 + MB : M, j1 = j0 + NB < N ? j0 + NB : N;
            for (int i = i0; i < i1; i += 32)
                for (int j = j0; j < j1; j += 32) {
                    _tile_zero(0);
                    _tile_zero(1);
                    _tile_zero(2);
                    _tile_zero(3);
                    for (int k = 0; k < K; k += 32) {
                        _tile_loadd(4, A + (size_t)i * K + k, K * 2);
                        _tile_loadd(5, A + (size_t)(i + 16) * K + k, K * 2);
                        _tile_loadd(6, W->v + (size_t)(k / 2) * 2 * N + 2 * j, N * 4);
                        _tile_loadd(7, W->v + (size_t)(k / 2) * 2 * N + 2 * (j + 16), N * 4);
                        _tile_dpbf16ps(0, 4, 6);
                        _tile_dpbf16ps(1, 4, 7);
                        _tile_dpbf16ps(2, 5, 6);
                        _tile_dpbf16ps(3, 5, 7);
                    }
                    _tile_stored(0, tmp, 128);
                    _tile_stored(1, tmp + 16, 128);
                    _tile_stored(2, tmp + 16 * 32, 128);
                    _tile_stored(3, tmp + 16 * 32 + 16, 128);
                    for (int r = 0; r < 32; r++)
                        for (int c = 0; c < 32; c += 16) {
                            size_t o = (size_t)(i + r) * N + j + c;
                            __m512 v = _mm512_add_ps(_mm512_load_ps(tmp + r * 32 + c), _mm512_loadu_ps(ep.bias + j + c));
                            if (ep.type == EPI_GELU) v = gelu512(v);
                            if (ep.type == EPI_RESIDUAL) v = _mm512_add_ps(v, _mm512_loadu_ps(ep.res + o));
                            if (Cf) _mm512_storeu_ps(Cf + o, v);
                            else store_bf16(Cb + o, v);
                        }
                }
        }
    }
}

// LayerNorm with BF16 output (the next matmul's A operand). Statistics in FP32.
static void layernorm_bf16(const float *x, const float *g, const float *b, __bf16 *y, int T, int d) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < T; i++) {
        const float *xr = x + (size_t)i * d;
        float mu = 0, var = 0;
#pragma omp simd reduction(+ : mu)
        for (int j = 0; j < d; j++) mu += xr[j];
        mu /= d;
#pragma omp simd reduction(+ : var)
        for (int j = 0; j < d; j++) var += (xr[j] - mu) * (xr[j] - mu);
        var /= d;
        __m512 r = _mm512_set1_ps(1.0f / sqrtf(var + 1e-5f)), mv = _mm512_set1_ps(mu);
        for (int j = 0; j < d; j += 16) {
            __m512 v = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xr + j), mv), r);
            store_bf16(y + (size_t)i * d + j, _mm512_fmadd_ps(v, _mm512_loadu_ps(g + j), _mm512_loadu_ps(b + j)));
        }
    }
}

static void to_bf16(const float *x, __bf16 *y, size_t n) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i += 16) store_bf16(y + i, _mm512_loadu_ps(x + i));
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
    if (dh != 64) { fprintf(stderr, "v7 attention needs head dim 64\n"); exit(1); }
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
    int T = L->T, d = L->d, H = L->H;
    TIMED(t, OP_LN1, layernorm_bf16(x, L->ln1_g, L->ln1_b, a_b, T, d));
    TIMED(t, OP_QKV, matmul(a_b, &pw_qkv, T, (Epi){L->b_qkv, EPI_NONE, NULL}, qkv, NULL));
    TIMED(t, OP_ATTN, {
        attention(qkv, att, T, d, H);
        to_bf16(att, att_b, (size_t)T * d);
    });
    TIMED(t, OP_ATTN_OUT, matmul(att_b, &pw_o, T, (Epi){L->b_o, EPI_RESIDUAL, x}, h, NULL));
    TIMED(t, OP_LN2, layernorm_bf16(h, L->ln2_g, L->ln2_b, a_b, T, d));
    TIMED(t, OP_FC1, matmul(a_b, &pw_1, T, (Epi){L->b_1, EPI_GELU, NULL}, NULL, m_b));
    TIMED(t, OP_FC2, matmul(m_b, &pw_2, T, (Epi){L->b_2, EPI_RESIDUAL, h}, out, NULL));
}
