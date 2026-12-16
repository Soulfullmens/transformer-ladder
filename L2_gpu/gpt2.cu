// Real GPT-2 small (124M parameters, OpenAI's trained weights) generating text with this repo's own decode kernels.
//
//   python L2_gpu/gpt2_hf.py export data/gpt2.bin && python L2_gpu/gpt2_hf.py reference data/gpt2_prompt.bin
//   bin/gpt2 data/gpt2.bin data/gpt2_prompt.bin results/T4_gpt2_ours.json [fp16|int8] [data/gpt2_teacher.bin]
//
// One step, all on the GPU and captured once as a CUDA graph:
//   embed      x = wte[token] + wpe[pos], the token and the position read from GPU memory
//   12 layers  decode.cu's d2/d3 batch-1 block: 5 kernels each (LayerNorm folded in, split-K, flash-decoding)
//   head       final LayerNorm + logits = x @ wte^T, the same fused split-K kernel over 50,304 columns (vocab padded)
//   next       argmax over the vocabulary, written as the next token, and the position advanced by one
// So the CPU only replays the graph: no copy, no synchronisation between tokens. The prompt goes through the same step
// (one token at a time, its own tokens kept instead of the argmax), which also fills the KV cache.
//
// int8: every weight matrix, the LM head included, stored as INT8 with one FP32 scale per output column
// (symmetric, absmax / 127), quantized on the GPU at load time. Decode reads every weight once per token, so half
// the bytes should be close to half the time. Activations, LayerNorm, softmax and all sums stay FP32.
//
// Checks (gpt2_hf.py compare): the logits at the last prompt position against Hugging Face FP32; the generated
// tokens against Hugging Face's greedy output; and, with a teacher file (the prompt followed by Hugging Face FP32's
// 200 tokens), how often our argmax picks Hugging Face's next token and the perplexity of that text under our model.
#define DECODE_LIBRARY
#include "decode.cu"

#include <cstdint>

constexpr int KQ = 32;  // rows of K per block in the INT8 kernel: 128 columns x 32 rows = 4 KB of weights per block

// x = wte[tokens[pos]] + wpe[pos]
__global__ void embed(const float *wte, const float *wpe, const int *tokens, const int *dpos, float *x, int d) {
    int pos = *dpos, t = tokens[pos];
    for (int c = threadIdx.x; c < d; c += blockDim.x) x[c] = wte[(size_t)t * d + c] + wpe[(size_t)pos * d + c];
}

// The next token: the given one while inside the prompt (or teacher text), else the argmax (lowest index on a tie,
// as torch). Records the argmax in pred[pos]; inside the given text also the negative log-likelihood of the given next
// token in nll[pos]. Then the position moves on. One block of 1024 threads.
__global__ void __launch_bounds__(1024) next_token(const float *logits, int V, int *tokens, int *dpos, const int *dplen,
                                                   int *pred, float *nll) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ float bmax;
    int tid = threadIdx.x, lane = tid % 32, w = tid / 32, pos = *dpos, plen = *dplen;
    float v = -INFINITY;
    int i = 0x7fffffff;
    for (int j = tid; j < V; j += 1024)
        if (logits[j] > v) v = logits[j], i = j;
    for (int o = 16; o; o >>= 1) {
        float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        int i2 = __shfl_xor_sync(0xffffffffu, i, o);
        if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
    }
    if (lane == 0) bv[w] = v, bi[w] = i;
    __syncthreads();
    if (tid == 0) {
        for (int k = 1; k < 32; k++)
            if (bv[k] > v || (bv[k] == v && bi[k] < i)) v = bv[k], i = bi[k];
        bmax = v, bi[0] = i;
    }
    __syncthreads();
    bool given = pos + 1 < plen;  // the same for the whole block
    if (given) {                  // log-sum-exp, for the likelihood of the given next token
        float sum = 0;
        for (int j = tid; j < V; j += 1024) sum += __expf(logits[j] - bmax);
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        __syncthreads();
        if (lane == 0) bv[w] = sum;
        __syncthreads();
        if (tid == 0) {
            for (int k = 1; k < 32; k++) sum += bv[k];
            nll[pos] = bmax + logf(sum) - logits[tokens[pos + 1]];
        }
    }
    if (tid == 0) {
        pred[pos] = bi[0];
        if (!given) tokens[pos + 1] = bi[0];
        *dpos = pos + 1;
    }
}

// INT8 weights, batch 1: like gemv_fused, but each lane reads 4 INT8 columns per row (one 32-bit load), so a block
// covers 128 columns x KQ rows. The per-column scale is applied once to the finished sum, in the tail.
template <bool LN, int OUT>
__global__ void __launch_bounds__(128) gemv_q8(const float *xf, const float *lng, const float *lnb, const half *xh,
                                               const int8_t *W, const float *scale, float *Y, int *cnt, int K, int N,
                                               const float *bias, int act, const float *res, void *out, half *Kc,
                                               half *Vc, const int *dpos, int d, int H) {
    __shared__ __align__(16) float xs[KQ];
    __shared__ float red[4][128];
    __shared__ float st[2];
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int n0 = blockIdx.x * 128, k0 = blockIdx.y * KQ;
    if (LN) {
        if (warp == 0) {
            float s = 0;
            for (int j = lane; j < K; j += 32) s += xf[j];
            float mu = warp_sum(s) / K, v = 0;
            for (int j = lane; j < K; j += 32) v += (xf[j] - mu) * (xf[j] - mu);
            float rs = rsqrtf(warp_sum(v) / K + 1e-5f);
            if (lane == 0) st[0] = mu, st[1] = rs;
        }
        __syncthreads();
        if (tid < KQ) xs[tid] = (xf[k0 + tid] - st[0]) * st[1] * lng[k0 + tid] + lnb[k0 + tid];
    } else if (tid < KQ) {
        xs[tid] = __half2float(xh[k0 + tid]);
    }
    __syncthreads();
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    const unsigned *Wp = reinterpret_cast<const unsigned *>(W + (size_t)k0 * N + n0) + lane;
    int ld = N / 4;
#pragma unroll
    for (int r = 0; r < KQ / 4; r++) {
        int k = warp * (KQ / 4) + r;
        unsigned u = __ldg(Wp + (size_t)k * ld);
        float x = xs[k];
        a0 += x * (float)(int8_t)(u & 0xff);
        a1 += x * (float)(int8_t)((u >> 8) & 0xff);
        a2 += x * (float)(int8_t)((u >> 16) & 0xff);
        a3 += x * (float)(int8_t)(u >> 24);
    }
    red[warp][4 * lane] = a0, red[warp][4 * lane + 1] = a1, red[warp][4 * lane + 2] = a2, red[warp][4 * lane + 3] = a3;
    __syncthreads();
    atomicAdd(&Y[n0 + tid], red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid]);
    fused_tail<1, OUT, 128>(Y, cnt, N, bias, act, res, out, nullptr, Kc, Vc, dpos, d, H, n0, scale);
}

// Per-column symmetric INT8: s[n] = max_k |W[k][n]| / 127, q = round(W / s).
__global__ void q8_scales(const float *W, int K, int N, float *s) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float m = 0;
    for (int k = 0; k < K; k++) m = fmaxf(m, fabsf(W[(size_t)k * N + n]));
    s[n] = m > 0 ? m / 127.0f : 1.0f;
}
__global__ void q8_quant(const float *W, const float *s, int8_t *q, int N, size_t total) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < total) q[i] = (int8_t)fmaxf(-127.0f, fminf(127.0f, rintf(W[i] / s[i % N])));
}

struct Q8 {
    int8_t *w;
    float *s;
};
static Q8 quantize(const float *W, int K, int N) {
    Q8 q{dalloc<int8_t>((size_t)K * N), dalloc<float>(N)};
    q8_scales<<<(N + 255) / 256, 256>>>(W, K, N, q.s);
    size_t tot = (size_t)K * N;
    q8_quant<<<(unsigned)((tot + 255) / 256), 256>>>(W, q.s, q.w, N, tot);
    return q;
}

struct Model {
    int L, d, H, F, V, Vpad, C;
    bool int8;
    std::vector<Dev> layer;  // weights and KV cache per layer; activations shared
    std::vector<Q8> q[NW];   // int8: per layer, for W_QKV, W_O, W_1, W_2
    float *wte, *wpe, *lnf_g, *lnf_b, *zero_bias, *logits, *xa, *xb, *nll;
    half *wteT;  // [d, Vpad]: the LM head, x @ wte^T, as FP16 in the layout the split-K kernel reads
    Q8 headq;    // the same in INT8
    int *tokens, *head_cnt, *pred, *dplen;
};

// The LM head as the split-K kernel reads it: b[k][n] = wte[n][k], K = d rows of Vpad columns, zero past the vocab.
__global__ void head_weights(const float *wte, float *b, int V, int d, int Vpad) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)d * Vpad) return;
    int k = i / Vpad, n = i % Vpad;
    b[i] = n < V ? wte[(size_t)n * d + k] : 0.0f;
}

static Model load_model(const char *path, Dev &shared, bool int8) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    char magic[4];
    int h[7];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GPT2", 4) || fread(h, 4, 7, f) != 7) {
        fprintf(stderr, "%s: not a gpt2_hf.py export\n", path);
        exit(1);
    }
    Model m{};
    m.L = h[0], m.d = h[1], m.H = h[2], m.F = h[3], m.V = h[4], m.Vpad = h[5], m.C = h[6], m.int8 = int8;
    size_t d = m.d, F = m.F;
    if (d / m.H != DH || d % 128 || F % 128 || m.Vpad % 128 || m.Vpad / 64 > 4096 || m.C > LMAX) {
        fprintf(stderr, "unsupported shape\n");
        exit(1);
    }
    auto rd = [&](size_t n) {
        std::vector<float> v(n);
        if (fread(v.data(), 4, n, f) != n) { fprintf(stderr, "%s: truncated\n", path); exit(1); }
        return v;
    };
    size_t n[NW] = {d, d, d * 3 * d, 3 * d, d * d, d, d, d, d * F, F, F * d, d};
    int kn[NW][2] = {};
    kn[W_QKV][0] = d, kn[W_QKV][1] = 3 * d, kn[W_O][0] = d, kn[W_O][1] = d;
    kn[W_1][0] = d, kn[W_1][1] = F, kn[W_2][0] = F, kn[W_2][1] = d;
    size_t cache = (size_t)m.H * LMAX * DH;  // batch 1
    for (int l = 0; l < m.L; l++) {
        Dev D = shared;
        for (int i = 0; i < NW; i++) D.w[i] = upload(rd(n[i]));
        for (int i : {W_QKV, W_O, W_1, W_2}) {
            D.wh[i] = dalloc<half>(n[i]);
            to_half<<<(unsigned)((n[i] + 255) / 256), 256>>>(D.w[i], D.wh[i], n[i]);
            if (int8) m.q[i].push_back(quantize(D.w[i], kn[i][0], kn[i][1]));
        }
        D.Kc = dalloc<half>(cache), D.Vc = dalloc<half>(cache);
        D.x = l % 2 ? shared.y : shared.x, D.y = l % 2 ? shared.x : shared.y;  // ping-pong between layers
        m.layer.push_back(D);
    }
    m.xa = shared.x, m.xb = m.L % 2 ? shared.y : shared.x;  // input of layer 0, output of the last layer
    m.wte = upload(rd((size_t)m.V * d)), m.wpe = upload(rd((size_t)m.C * d));
    m.lnf_g = upload(rd(d)), m.lnf_b = upload(rd(d));
    size_t tot = (size_t)m.Vpad * d;
    float *headf = dalloc<float>(tot);
    head_weights<<<(unsigned)((tot + 255) / 256), 256>>>(m.wte, headf, m.V, (int)d, m.Vpad);
    m.wteT = dalloc<half>(tot);
    to_half<<<(unsigned)((tot + 255) / 256), 256>>>(headf, m.wteT, tot);
    if (int8) m.headq = quantize(headf, (int)d, m.Vpad);
    m.zero_bias = dalloc<float>(m.Vpad), m.logits = dalloc<float>(m.Vpad), m.nll = dalloc<float>(LMAX);
    m.tokens = dalloc<int>(LMAX + 1), m.head_cnt = dalloc<int>(4096), m.pred = dalloc<int>(LMAX);
    m.dplen = dalloc<int>(1);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(headf));
    fclose(f);
    return m;
}

// One INT8 layer: the five kernels of step_fused<1>, with gemv_q8 for the four matrix products.
static void layer_q8(const Model &m, int l, cudaStream_t st) {
    const Dev &D = m.layer[l];
    int d = D.d, H = D.H, F = D.F, S = splits_for(D, true, 1, LMAX);
    const Q8 &qkv = m.q[W_QKV][l], &o = m.q[W_O][l], &f1 = m.q[W_1][l], &f2 = m.q[W_2][l];
    const float *nf = nullptr;
    gemv_q8<true, OUT_QKV><<<dim3(3 * d / 128, d / KQ), 128, 0, st>>>(
        D.x, D.w[W_LN1_G], D.w[W_LN1_B], nullptr, qkv.w, qkv.s, D.Y, D.cnt, d, 3 * d, D.w[W_BQKV], ACT_NONE, nf, D.qkvn,
        D.Kc, D.Vc, D.dpos, d, H);
    attn_fused<<<dim3(H, 1, S), 128, 0, st>>>(D.qkvn, D.Kc, D.Vc, D.pm, D.pl, D.po, D.acnt, D.att, d, H, D.dpos, S);
    gemv_q8<false, OUT_FLOAT><<<dim3(d / 128, d / KQ), 128, 0, st>>>(nf, nf, nf, D.att, o.w, o.s, D.Y, D.cnt, d, d,
                                                                      D.w[W_BO], ACT_NONE, D.x, D.h, nullptr, nullptr,
                                                                      D.dpos, d, H);
    gemv_q8<true, OUT_HALF><<<dim3(F / 128, d / KQ), 128, 0, st>>>(D.h, D.w[W_LN2_G], D.w[W_LN2_B], nullptr, f1.w,
                                                                    f1.s, D.Y, D.cnt, d, F, D.w[W_B1], ACT_GELU, nf,
                                                                    D.m, nullptr, nullptr, D.dpos, d, H);
    gemv_q8<false, OUT_FLOAT><<<dim3(d / 128, F / KQ), 128, 0, st>>>(nf, nf, nf, D.m, f2.w, f2.s, D.Y, D.cnt, F, d,
                                                                      D.w[W_B2], ACT_NONE, D.h, D.y, nullptr, nullptr,
                                                                      D.dpos, d, H);
}

// One token through the whole model, on stream st (captured into a graph by the caller).
static void model_step(const Model &m, const Dev &s, cudaStream_t st) {
    embed<<<1, 256, 0, st>>>(m.wte, m.wpe, m.tokens, s.dpos, m.xa, m.d);
    const float *nf = nullptr;
    if (m.int8) {
        for (int l = 0; l < m.L; l++) layer_q8(m, l, st);
        gemv_q8<true, OUT_FLOAT><<<dim3(m.Vpad / 128, m.d / KQ), 128, 0, st>>>(
            m.xb, m.lnf_g, m.lnf_b, nullptr, m.headq.w, m.headq.s, s.Y, m.head_cnt, m.d, m.Vpad, m.zero_bias, ACT_NONE,
            nf, m.logits, nullptr, nullptr, s.dpos, m.d, m.H);
    } else {
        for (const Dev &D : m.layer) step_fused<1>(D, st);
        // The transposed matrix is [d, Vpad] read as K = d rows of N = Vpad columns: x @ wte^T.
        gemv_fused<1, true, OUT_FLOAT><<<dim3(m.Vpad / 64, m.d / KS), 128, 0, st>>>(
            m.xb, m.lnf_g, m.lnf_b, nullptr, m.wteT, s.Y, m.head_cnt, m.d, m.Vpad, m.zero_bias, ACT_NONE, nf,
            m.logits, nullptr, nullptr, s.dpos, m.d, m.H);
    }
    next_token<<<1, 1024, 0, st>>>(m.logits, m.V, m.tokens, s.dpos, m.dplen, m.pred, m.nll);
}

static std::vector<int> read_ids(const char *path, int &a, int &b) {  // int32 a, b, then a token ids
    FILE *pf = fopen(path, "rb");
    if (!pf) { perror(path); exit(1); }
    int ph[2];
    if (fread(ph, 4, 2, pf) != 2) exit(1);
    a = ph[0], b = ph[1];
    std::vector<int> t(a > 0 ? a : 0);
    if (a < 1 || fread(t.data(), 4, a, pf) != (size_t)a) { fprintf(stderr, "%s: truncated\n", path); exit(1); }
    fclose(pf);
    return t;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s data/gpt2.bin data/gpt2_prompt.bin out.json [fp16|int8] [teacher.bin]\n", argv[0]);
        return 1;
    }
    bool int8 = argc > 4 && !strcmp(argv[4], "int8");
    const char *teacher = argc > 5 ? argv[5] : nullptr;
    print_device();
    Dev s{};  // activations and scratch shared by all layers
    {         // read the header first for the sizes of the shared buffers
        FILE *f = fopen(argv[1], "rb");
        if (!f) { perror(argv[1]); return 1; }
        int h[8];
        if (fread(h, 4, 8, f) != 8) { fprintf(stderr, "%s: truncated\n", argv[1]); return 1; }
        fclose(f);
        s.d = h[2], s.H = h[3], s.F = h[4];
    }
    int d = s.d, H = s.H, F = s.F;
    CK(cudaDeviceGetAttribute(&s.sms, cudaDevAttrMultiProcessorCount, 0));
    s.x = dalloc<float>(d), s.h = dalloc<float>(d), s.y = dalloc<float>(d);
    s.Y = dalloc<float>(std::max<size_t>(F, 51200));  // the LM head's 50,304 columns accumulate here too
    s.qkvn = dalloc<half>(3 * d), s.att = dalloc<half>(d), s.m = dalloc<half>(F);
    size_t parts = (size_t)H * (LMAX / 32);
    s.pm = dalloc<float>(parts), s.pl = dalloc<float>(parts), s.po = dalloc<float>(parts * DH);
    s.cnt = dalloc<int>(64), s.acnt = dalloc<int>(H), s.dpos = dalloc<int>(1);
    Model m = load_model(argv[1], s, int8);

    int plen, n_new;
    std::vector<int> toks = read_ids(argv[2], plen, n_new);
    if (n_new < 2 || plen + n_new > std::min(LMAX, m.C)) {
        fprintf(stderr, "prompt + new tokens must fit in %d positions\n", std::min(LMAX, m.C));
        return 1;
    }
    double wb = int8 ? 1.0 : 2.0;  // bytes per weight
    double wbytes = m.L * (wb * ((double)3 * d * d + (double)d * d + 2.0 * d * F) + 4.0 * (3 * d + d + F + d) * int8) +
                    wb * d * m.Vpad + 4.0 * m.Vpad * int8;
    printf("GPT-2 %s: %d layers, d=%d, %d heads, vocab %d; %.0f MB of weights read per token; prompt %d tokens, "
           "%d new\n", int8 ? "INT8 weights" : "FP16 weights", m.L, d, H, m.V, wbytes / 1e6, plen, n_new);

    // the whole step as one CUDA graph
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t gr;
    cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    model_step(m, s, st);
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&ex, gr, 0ULL));
    size_t nodes = 0;
    CK(cudaGraphGetNodes(gr, nullptr, &nodes));
    printf("one step = one CUDA graph of %zu kernels\n", nodes);

    auto start = [&](const std::vector<int> &t, int given) {  // position 0, these tokens, the first `given` kept
        CK(cudaMemcpy(m.tokens, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
        int zero = 0;
        CK(cudaMemcpy(s.dpos, &zero, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(m.dplen, &given, 4, cudaMemcpyHostToDevice));
    };
    // 1. Through the prompt and the first new token; keep its logits for the check.
    start(toks, plen);
    for (int i = 0; i < plen; i++) CK(cudaGraphLaunch(ex, st));
    CK(cudaStreamSynchronize(st));
    std::vector<float> first(m.Vpad);
    CK(cudaMemcpy(first.data(), m.logits, m.Vpad * 4, cudaMemcpyDeviceToHost));
    std::string lpath = std::string("data/gpt2_our_logits") + (int8 ? "_int8" : "") + ".bin";
    FILE *lf = fopen(lpath.c_str(), "wb");
    if (lf) fwrite(first.data(), 4, m.V, lf), fclose(lf);

    // 2. Timed: the prompt, then n_new - 1 more tokens; generation time only.
    cudaEvent_t e1, e2;
    CK(cudaEventCreate(&e1));
    CK(cudaEventCreate(&e2));
    std::vector<double> per_tok;
    for (int rep = 0; rep < 5; rep++) {
        start(toks, plen);
        for (int i = 0; i < plen; i++) CK(cudaGraphLaunch(ex, st));
        CK(cudaEventRecord(e1, st));
        for (int i = 0; i < n_new - 1; i++) CK(cudaGraphLaunch(ex, st));
        CK(cudaEventRecord(e2, st));
        CK(cudaEventSynchronize(e2));
        float ms;
        CK(cudaEventElapsedTime(&ms, e1, e2));
        per_tok.push_back(ms / 1e3 / (n_new - 1));
    }
    std::sort(per_tok.begin(), per_tok.end());
    double sec = per_tok[per_tok.size() / 2];
    std::vector<int> out(plen + n_new);
    CK(cudaMemcpy(out.data(), m.tokens, out.size() * 4, cudaMemcpyDeviceToHost));
    printf("generation: %.3f ms per token = %.0f tokens/s, %.0f GB/s of weights (%.0f%% of the T4's measured 232)\n",
           sec * 1e3, 1 / sec, wbytes / sec / 1e9, 100 * wbytes / sec / 232e9);

    // 3. Teacher forcing: the prompt and Hugging Face FP32's tokens given; our argmax and likelihood at each step.
    double agree = -1, ppl = -1;
    if (teacher) {
        int tlen, tplen;
        std::vector<int> t = read_ids(teacher, tlen, tplen);  // total length, prompt length, ids
        if (tlen > std::min(LMAX, m.C)) { fprintf(stderr, "teacher text too long\n"); return 1; }
        start(t, tlen);
        for (int i = 0; i < tlen - 1; i++) CK(cudaGraphLaunch(ex, st));
        CK(cudaStreamSynchronize(st));
        std::vector<int> pred(tlen);
        std::vector<float> nll(tlen);
        CK(cudaMemcpy(pred.data(), m.pred, tlen * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(nll.data(), m.nll, tlen * 4, cudaMemcpyDeviceToHost));
        int hit = 0, cnt = 0;
        double sum = 0;
        for (int p = tplen - 1; p < tlen - 1; p++, cnt++) hit += pred[p] == t[p + 1], sum += nll[p];
        agree = (double)hit / cnt, ppl = exp(sum / cnt);
        printf("teacher forcing over Hugging Face FP32's %d tokens: our argmax = its token %.1f%% of the time, "
               "perplexity %.3f\n", cnt, 100 * agree, ppl);
    }

    FILE *jf = fopen(argv[3], "w");
    if (!jf) { perror(argv[3]); return 1; }
    fprintf(jf, "{\n \"weights\": \"%s\",\n \"seconds_per_token\": %.6g,\n \"bytes_per_token\": %.6g,\n"
                " \"graph_kernels\": %zu,\n \"teacher_top1_agreement\": %.6g,\n \"teacher_perplexity\": %.6g,\n"
                " \"ids\": [", int8 ? "int8" : "fp16", sec, wbytes, nodes, agree, ppl);
    for (int i = plen; i < plen + n_new; i++) fprintf(jf, "%s%d", i > plen ? ", " : "", out[i]);
    fprintf(jf, "]\n}\n");
    fclose(jf);
    printf("wrote %s and %s\n", argv[3], lpath.c_str());
    return 0;
}
