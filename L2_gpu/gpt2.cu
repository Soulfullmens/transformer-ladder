// Real GPT-2 small (124M parameters, OpenAI's trained weights) generating text with this repo's own decode kernels.
//
//   python L2_gpu/gpt2_hf.py export data/gpt2.bin && python L2_gpu/gpt2_hf.py reference data/gpt2_prompt.bin
//   bin/gpt2 data/gpt2.bin data/gpt2_prompt.bin results/T4_gpt2_ours.json
//
// One step, all on the GPU and captured once as a CUDA graph:
//   embed      x = wte[token] + wpe[pos], the token and the position read from GPU memory
//   12 layers  decode.cu's d2/d3 batch-1 block: 5 kernels each (LayerNorm folded in, split-K, flash-decoding)
//   head       final LayerNorm + logits = x @ wte^T, the same fused split-K kernel over 50,304 columns (vocab padded)
//   next       argmax over the vocabulary, written as the next token, and the position advanced by one
// So the CPU only replays the graph: no copy, no synchronisation between tokens. The prompt goes through the same step
// (one token at a time, its own tokens kept instead of the argmax), which also fills the KV cache.
//
// Check: the logits at the last prompt position against Hugging Face in FP32, and the generated tokens against
// Hugging Face's greedy generation (gpt2_hf.py compare). FP16 weights mean the two can differ after many tokens.
#define DECODE_LIBRARY
#include "decode.cu"

// x = wte[tokens[pos]] + wpe[pos]
__global__ void embed(const float *wte, const float *wpe, const int *tokens, const int *dpos, float *x, int d) {
    int pos = *dpos, t = tokens[pos];
    for (int c = threadIdx.x; c < d; c += blockDim.x) x[c] = wte[(size_t)t * d + c] + wpe[(size_t)pos * d + c];
}

// The next token: the prompt's own while still inside the prompt, else the argmax (lowest index on a tie, as torch).
// Then the position moves on. One block of 1024 threads.
__global__ void __launch_bounds__(1024) next_token(const float *logits, int V, int *tokens, int *dpos, int plen) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    int tid = threadIdx.x, lane = tid % 32, w = tid / 32, pos = *dpos;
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
        if (pos + 1 >= plen) tokens[pos + 1] = i;
        *dpos = pos + 1;
    }
}

struct Model {
    int L, d, H, F, V, Vpad, C;
    std::vector<Dev> layer;  // weights and KV cache per layer; activations shared
    float *wte, *wpe, *lnf_g, *lnf_b, *zero_bias, *logits, *xa, *xb;
    half *wteT;  // [d, Vpad]: the LM head, x @ wte^T, as FP16 in the layout the split-K kernel reads
    int *tokens, *head_cnt;
};

// The LM head as the split-K kernel reads it: b[k][n] = wte[n][k], K = d rows of Vpad columns, zero past the vocab.
__global__ void head_weights(const float *wte, half *b, int V, int d, int Vpad) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)d * Vpad) return;
    int k = i / Vpad, n = i % Vpad;
    b[i] = n < V ? __float2half(wte[(size_t)n * d + k]) : __float2half(0.0f);
}

static Model load_model(const char *path, Dev &shared) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    char magic[4];
    int h[7];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GPT2", 4) || fread(h, 4, 7, f) != 7) {
        fprintf(stderr, "%s: not a gpt2_hf.py export\n", path);
        exit(1);
    }
    Model m{};
    m.L = h[0], m.d = h[1], m.H = h[2], m.F = h[3], m.V = h[4], m.Vpad = h[5], m.C = h[6];
    size_t d = m.d, F = m.F;
    if (d / m.H != DH || d % 128 || F % 128 || m.Vpad % 64 || m.Vpad / 64 > 4096 || m.C > LMAX) {
        fprintf(stderr, "unsupported shape\n");
        exit(1);
    }
    auto rd = [&](size_t n) {
        std::vector<float> v(n);
        if (fread(v.data(), 4, n, f) != n) { fprintf(stderr, "%s: truncated\n", path); exit(1); }
        return v;
    };
    size_t n[NW] = {d, d, d * 3 * d, 3 * d, d * d, d, d, d, d * F, F, F * d, d};
    size_t cache = (size_t)m.H * LMAX * DH;  // batch 1
    for (int l = 0; l < m.L; l++) {
        Dev D = shared;
        for (int i = 0; i < NW; i++) D.w[i] = upload(rd(n[i]));
        for (int i : {W_QKV, W_O, W_1, W_2}) {
            D.wh[i] = dalloc<half>(n[i]);
            to_half<<<(unsigned)((n[i] + 255) / 256), 256>>>(D.w[i], D.wh[i], n[i]);
        }
        D.Kc = dalloc<half>(cache), D.Vc = dalloc<half>(cache);
        D.x = l % 2 ? shared.y : shared.x, D.y = l % 2 ? shared.x : shared.y;  // ping-pong between layers
        m.layer.push_back(D);
    }
    m.xa = shared.x, m.xb = m.L % 2 ? shared.y : shared.x;  // input of layer 0, output of the last layer
    m.wte = upload(rd((size_t)m.V * d)), m.wpe = upload(rd((size_t)m.C * d));
    m.lnf_g = upload(rd(d)), m.lnf_b = upload(rd(d));
    m.wteT = dalloc<half>((size_t)m.Vpad * d);
    size_t tot = (size_t)m.Vpad * d;
    head_weights<<<(unsigned)((tot + 255) / 256), 256>>>(m.wte, m.wteT, m.V, (int)d, m.Vpad);
    m.zero_bias = dalloc<float>(m.Vpad), m.logits = dalloc<float>(m.Vpad);
    m.tokens = dalloc<int>(LMAX + 1), m.head_cnt = dalloc<int>(4096);
    CK(cudaDeviceSynchronize());
    fclose(f);
    return m;
}

// One token through the whole model, on stream st (captured into a graph by the caller).
static void model_step(const Model &m, const Dev &s, int plen, cudaStream_t st) {
    embed<<<1, 256, 0, st>>>(m.wte, m.wpe, m.tokens, s.dpos, m.xa, m.d);
    for (const Dev &D : m.layer) step_fused<1>(D, st);
    const float *nf = nullptr;
    // The transposed matrix is [d, Vpad] read as K = d rows of N = Vpad columns: x @ wte^T.
    gemv_fused<1, true, OUT_FLOAT><<<dim3(m.Vpad / 64, m.d / KS), 128, 0, st>>>(
        m.xb, m.lnf_g, m.lnf_b, nullptr, m.wteT, s.Y, m.head_cnt, m.d, m.Vpad, m.zero_bias, ACT_NONE, nf, m.logits,
        nullptr, nullptr, s.dpos, m.d, m.H);
    next_token<<<1, 1024, 0, st>>>(m.logits, m.V, m.tokens, s.dpos, plen);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s data/gpt2.bin data/gpt2_prompt.bin results/T4_gpt2_ours.json\n", argv[0]);
        return 1;
    }
    print_device();
    Dev s{};  // activations and scratch shared by all layers
    s.d = 768;
    // read the header first for the sizes of the shared buffers
    {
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
    Model m = load_model(argv[1], s);

    // the prompt
    FILE *pf = fopen(argv[2], "rb");
    if (!pf) { perror(argv[2]); return 1; }
    int ph[2];
    if (fread(ph, 4, 2, pf) != 2) return 1;
    int plen = ph[0], n_new = ph[1];
    std::vector<int> toks(plen);
    if (fread(toks.data(), 4, plen, pf) != (size_t)plen) return 1;
    fclose(pf);
    if (plen < 1 || n_new < 2 || plen + n_new > std::min(LMAX, m.C)) {
        fprintf(stderr, "prompt + new tokens must fit in %d positions\n", std::min(LMAX, m.C));
        return 1;
    }
    double wbytes = 2.0 * m.L * ((double)3 * d * d + (double)d * d + 2.0 * d * F) + 2.0 * d * m.Vpad;
    printf("GPT-2: %d layers, d=%d, %d heads, vocab %d; %.0f MB of FP16 weights read per token; prompt %d tokens, "
           "%d new\n", m.L, d, H, m.V, wbytes / 1e6, plen, n_new);

    // the whole step as one CUDA graph
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t gr;
    cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    model_step(m, s, plen, st);
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&ex, gr, 0ULL));
    size_t nodes = 0;
    CK(cudaGraphGetNodes(gr, nullptr, &nodes));
    printf("one step = one CUDA graph of %zu kernels\n", nodes);

    auto run = [&](int steps) {  // from position 0: the prompt, then generation
        CK(cudaMemcpy(m.tokens, toks.data(), plen * 4, cudaMemcpyHostToDevice));
        int zero = 0;
        CK(cudaMemcpy(s.dpos, &zero, 4, cudaMemcpyHostToDevice));
        for (int i = 0; i < steps; i++) CK(cudaGraphLaunch(ex, st));
        CK(cudaStreamSynchronize(st));
    };
    // 1. Through the prompt and the first new token; keep its logits for the check.
    run(plen);
    std::vector<float> first(m.Vpad);
    CK(cudaMemcpy(first.data(), m.logits, m.Vpad * 4, cudaMemcpyDeviceToHost));
    FILE *lf = fopen("data/gpt2_our_logits.bin", "wb");
    if (lf) fwrite(first.data(), 4, m.V, lf), fclose(lf);

    // 2. Timed: the prompt, then n_new - 1 more tokens. Generation time = total - prompt time.
    cudaEvent_t e0, e1, e2;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventCreate(&e2));
    std::vector<double> per_tok;
    for (int rep = 0; rep < 5; rep++) {
        CK(cudaMemcpy(m.tokens, toks.data(), plen * 4, cudaMemcpyHostToDevice));
        int zero = 0;
        CK(cudaMemcpy(s.dpos, &zero, 4, cudaMemcpyHostToDevice));
        CK(cudaEventRecord(e0, st));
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

    FILE *jf = fopen(argv[3], "w");
    if (!jf) { perror(argv[3]); return 1; }
    fprintf(jf, "{\n \"seconds_per_token\": %.6g,\n \"bytes_per_token\": %.6g,\n \"graph_kernels\": %zu,\n \"ids\": [",
            sec, wbytes, nodes);
    for (int i = plen; i < plen + n_new; i++) fprintf(jf, "%s%d", i > plen ? ", " : "", out[i]);
    fprintf(jf, "]\n}\n");
    fclose(jf);
    printf("wrote %s and data/gpt2_our_logits.bin\n", argv[3]);
    return 0;
}
