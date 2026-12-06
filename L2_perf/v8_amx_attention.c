// v8: attention on the matrix engine too. After v7 the matmuls run on AMX and attention (still FP32 AVX-512 from v4)
// is ~45% of the time. Here FlashAttention runs on AMX: per (head, 32-query block), walk 32-key blocks up to the
// diagonal; S = Q K^T is a 2x2 grid of tile products (head dim 64 = 2 K-steps), the online softmax runs on S in FP32
// with AVX-512, and P V goes back through AMX. Q, K and V are repacked per head once: Q in BF16 with the 1/sqrt(64)
// scale folded in (exact: a power of two), K and V in the VNNI layouts AMX needs for its B operand.
// Q, K and V are written in those layouts directly by the QKV matmul's epilogue (EPI_QKV): repacking them in a
// separate pass cost 4 ms, 4x more than the attention arithmetic itself.
// The output accumulator O must be rescaled whenever the running max changes, and tiles can't be scaled in place,
// so each block's P V lands in fresh tiles and is added into O (FP32, in L1) with AVX-512.
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "common.h"

const char *VERSION = "v8_amx_attention";
const char *VERSION_NOTE = "FlashAttention on AMX too: QK^T and PV as BF16 tile products, softmax in FP32";
const double VERSION_TOL = 5e-2;  // BF16 inputs; see the header comment
const char *const VERSION_PRECISION = "bf16";

typedef struct {
    __bf16 *v;  // VNNI layout: v[(k / 2) * 2N + 2n + k % 2] = W[k][n]
    int K, N;
} PackedW;

static PackedW pw_qkv, pw_o, pw_1, pw_2;
static __bf16 *a_b, *att_b, *m_b;
static float *h;
static int g_T, g_d;
static __bf16 *qb, *kv, *vv;  // per-head Q (scaled), K and V in AMX layouts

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
        fprintf(stderr, "v8 needs T, d, F multiples of 32 and head dim 64\n");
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
    g_T = T;
    g_d = d;
    qb = xalloc(T * d * 2);
    kv = xalloc(T * d * 2);
    vv = xalloc(T * d * 2);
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
enum { EPI_NONE, EPI_GELU, EPI_RESIDUAL, EPI_QKV };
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

// EPI_QKV: 16 consecutive columns (col..col+15) of one row of the QKV matmul output, written straight into the
// per-head AMX layouts attention reads (see pack layouts above attn_block).
static void qkv_scatter(int row, int col, __m512 v) {
    int sec = col / g_d, hd = col % g_d / 64, c = col % 64, T = g_T;
    size_t hs = (size_t)T * 64;
    if (sec == 0) {
        store_bf16(qb + hd * hs + (size_t)row * 64 + c, _mm512_mul_ps(v, _mm512_set1_ps(0.125f)));
        return;
    }
    __bf16 b[16];
    store_bf16(b, v);
    if (sec == 1)
        for (int e = 0; e < 16; e++) kv[hd * hs + (size_t)((c + e) / 2) * 2 * T + 2 * row + (c + e) % 2] = b[e];
    else
        for (int e = 0; e < 16; e++) vv[hd * hs + (size_t)(row / 2) * 128 + 2 * (c + e) + row % 2] = b[e];
}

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
                            if (ep.type == EPI_QKV) {
                                qkv_scatter(i + r, j + c, v);
                                continue;
                            }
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

// Per-head layouts (dh = 64), written by the QKV matmul epilogue:
//   q[i][c]                       = Q[i][c] / 8          (A operand: row-major, 128-byte rows)
//   k[p][2j + t]                  = K[j][2p + t]         (B operand for S = Q K^T: VNNI over the head dim)
//   v[(j / 2) * 128 + 2c + j % 2] = V[j][c]              (B operand for O = P V: VNNI over keys)
// One head, query rows i0..i0+31. Writes O (BF16) for these rows into out (row stride ldo).
static void attn_block(const __bf16 *q, const __bf16 *k, const __bf16 *v, int T, int i0, __bf16 *out, int ldo) {
    float s[32 * 32] __attribute__((aligned(64)));
    float pv[32 * 64] __attribute__((aligned(64)));
    float o[32 * 64] __attribute__((aligned(64)));
    __bf16 p[32 * 32] __attribute__((aligned(64)));
    float mrow[32], lrow[32];
    for (int r = 0; r < 32; r++) {
        mrow[r] = -INFINITY;
        lrow[r] = 0;
    }
    memset(o, 0, sizeof o);
    const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (int j0 = 0; j0 <= i0; j0 += 32) {
        // S = Q K^T for 32 queries x 32 keys: tiles 0..3, K-dim 64 = two steps of 32.
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
        for (int c0 = 0; c0 < 64; c0 += 32) {
            _tile_loadd(4, q + (size_t)i0 * 64 + c0, 128);
            _tile_loadd(5, q + (size_t)(i0 + 16) * 64 + c0, 128);
            _tile_loadd(6, k + (size_t)(c0 / 2) * 2 * T + 2 * j0, T * 4);
            _tile_loadd(7, k + (size_t)(c0 / 2) * 2 * T + 2 * (j0 + 16), T * 4);
            _tile_dpbf16ps(0, 4, 6);
            _tile_dpbf16ps(1, 4, 7);
            _tile_dpbf16ps(2, 5, 6);
            _tile_dpbf16ps(3, 5, 7);
        }
        _tile_stored(0, s, 128);
        _tile_stored(1, s + 16, 128);
        _tile_stored(2, s + 16 * 32, 128);
        _tile_stored(3, s + 16 * 32 + 16, 128);
        // Online softmax per row, P in BF16, rescale O.
        for (int r = 0; r < 32; r++) {
            int lim = i0 + r - j0;  // this row sees block columns 0..lim
            __m512 x[2], mx = _mm512_set1_ps(-INFINITY);
            for (int c = 0; c < 2; c++) {
                __mmask16 ok = _mm512_cmple_epi32_mask(_mm512_add_epi32(lane, _mm512_set1_epi32(16 * c)),
                                                       _mm512_set1_epi32(lim));
                x[c] = _mm512_mask_mov_ps(_mm512_set1_ps(-INFINITY), ok, _mm512_load_ps(s + r * 32 + 16 * c));
                mx = _mm512_max_ps(mx, x[c]);
            }
            float mnew = fmaxf(mrow[r], _mm512_reduce_max_ps(mx));
            float alpha = expf(mrow[r] - mnew);
            __m512 e0 = exp512(_mm512_sub_ps(x[0], _mm512_set1_ps(mnew)));
            __m512 e1 = exp512(_mm512_sub_ps(x[1], _mm512_set1_ps(mnew)));
            lrow[r] = lrow[r] * alpha + _mm512_reduce_add_ps(_mm512_add_ps(e0, e1));
            mrow[r] = mnew;
            store_bf16(p + r * 32, e0);
            store_bf16(p + r * 32 + 16, e1);
            __m512 ab = _mm512_set1_ps(alpha);
            for (int c = 0; c < 64; c += 16) _mm512_store_ps(o + r * 64 + c, _mm512_mul_ps(_mm512_load_ps(o + r * 64 + c), ab));
        }
        // PV = P (32 x 32 keys) V (32 keys x 64), in two 32-column halves; then O += PV.
        _tile_loadd(4, p, 64);
        _tile_loadd(5, p + 16 * 32, 64);
        for (int c0 = 0; c0 < 64; c0 += 32) {
            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);
            _tile_loadd(6, v + (size_t)(j0 / 2) * 128 + 2 * c0, 256);
            _tile_loadd(7, v + (size_t)(j0 / 2) * 128 + 2 * (c0 + 16), 256);
            _tile_dpbf16ps(0, 4, 6);
            _tile_dpbf16ps(1, 4, 7);
            _tile_dpbf16ps(2, 5, 6);
            _tile_dpbf16ps(3, 5, 7);
            _tile_stored(0, pv + c0, 256);
            _tile_stored(1, pv + c0 + 16, 256);
            _tile_stored(2, pv + 16 * 64 + c0, 256);
            _tile_stored(3, pv + 16 * 64 + c0 + 16, 256);
        }
        for (int i = 0; i < 32 * 64; i += 16)
            _mm512_store_ps(o + i, _mm512_add_ps(_mm512_load_ps(o + i), _mm512_load_ps(pv + i)));
    }
    for (int r = 0; r < 32; r++) {
        __m512 inv = _mm512_set1_ps(1.0f / lrow[r]);
        for (int c = 0; c < 64; c += 16)
            store_bf16(out + (size_t)(i0 + r) * ldo + c, _mm512_mul_ps(_mm512_load_ps(o + r * 64 + c), inv));
    }
}

static void attention(__bf16 *out, int T, int d, int H) {
    size_t hs = (size_t)T * 64;
#pragma omp parallel
    {
        amx_configure_thread();
        // Reverse row order so the long (late, causal) blocks start first: better dynamic load balance.
#pragma omp for collapse(2) schedule(dynamic, 1)
        for (int ib = T / 32 - 1; ib >= 0; ib--)
            for (int hd = 0; hd < H; hd++)
                attn_block(qb + hd * hs, kv + hd * hs, vv + hd * hs, T, ib * 32, out + hd * 64, d);
    }
}

void layer_forward(const Layer *L, const float *x, float *out, double t[NOPS]) {
    int T = L->T, d = L->d, H = L->H;
    TIMED(t, OP_LN1, layernorm_bf16(x, L->ln1_g, L->ln1_b, a_b, T, d));
    TIMED(t, OP_QKV, matmul(a_b, &pw_qkv, T, (Epi){L->b_qkv, EPI_QKV, NULL}, NULL, NULL));
    TIMED(t, OP_ATTN, attention(att_b, T, d, H));
    TIMED(t, OP_ATTN_OUT, matmul(att_b, &pw_o, T, (Epi){L->b_o, EPI_RESIDUAL, x}, h, NULL));
    TIMED(t, OP_LN2, layernorm_bf16(h, L->ln2_g, L->ln2_b, a_b, T, d));
    TIMED(t, OP_FC1, matmul(a_b, &pw_1, T, (Epi){L->b_1, EPI_GELU, NULL}, NULL, m_b));
    TIMED(t, OP_FC2, matmul(m_b, &pw_2, T, (Epi){L->b_2, EPI_RESIDUAL, h}, out, NULL));
}
