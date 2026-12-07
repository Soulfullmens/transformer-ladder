// Data-parallel training of the ladder's transformer layer: P processes, each with a full copy of the weights and
// its own slice of the batch, averaging gradients with OUR ring all-reduce (L3_allreduce/ring.h) every step.
// This is what PyTorch DDP does, written out.
//
//   mpicc -O3 -march=native -pthread dp_train.c -o dp_train -lm
//   mpirun -np 2 ./dp_train --batch 4 --steps 30 --overlap 1 --out ../results/L3b_P2.json
//
// The task: distillation. A fixed random "teacher" layer defines target = teacher(x) for random inputs x; the
// "student" (a different random init) learns to match it: loss = 0.5 mean((student(x) - target)^2). Inputs come
// from a counter-based RNG keyed by (step, global sample index), so the global batch is the same whatever P is:
// P = 1, 2, 4 must give the same loss curve (up to float summation order). That is the correctness test.
//
// Overlap (--overlap 1): the backward pass finishes gradients from the last layer to the first (layer_train.h).
// Each time a bucket of finished gradients (>= --bucket-mb) is ready, it goes to a communication thread that runs
// the ring all-reduce on it while the main thread keeps computing the earlier layers' gradients. Without overlap
// the whole gradient is all-reduced after the backward pass. Only the last sample of the local batch overlaps:
// before it, the gradients are not final.
//
// ZeRO-1 (--zero 1): an all-reduce is a reduce-scatter followed by an all-gather. After the reduce-scatter each rank
// already holds the finished gradient sum for 1/P of the weights, so it runs AdamW on just that 1/P and the
// all-gather then shares updated WEIGHTS instead of gradients. Same bytes on the wire; optimizer work (and, in a
// full implementation, the Adam moment memory) divided by P. This is stage 1 of DeepSpeed ZeRO / PyTorch FSDP.
#include <mpi.h>
#include <pthread.h>
#include <stdint.h>

#include "../L3_allreduce/ring.h"
#include "layer_train.h"

// ---------------------------------------------------------------------------------------------------------------
// Deterministic random numbers (identical on every rank)
static uint64_t splitmix(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static float gauss(uint64_t *s) {
    double u1 = ((splitmix(s) >> 11) + 1) * 0x1p-53, u2 = (splitmix(s) >> 11) * 0x1p-53;
    return (float)(sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2));
}
static void init_params(float *W, const size_t *off, uint64_t seed, float wscale) {
    for (int i = 0; i < NPARAM; i++) {
        uint64_t s = seed * 1000 + i;
        int gamma = i == P_LN1_G || i == P_LN2_G;
        for (size_t j = off[i]; j < off[i + 1]; j++) W[j] = gamma ? 1 + 0.1f * gauss(&s) : wscale * gauss(&s);
    }
}
static void make_input(float *x, size_t n, int step, int g) {
    uint64_t s = ((uint64_t)step << 32) ^ (uint64_t)g ^ 0xDA7Aull;
    for (size_t i = 0; i < n; i++) x[i] = gauss(&s);
}

// ---------------------------------------------------------------------------------------------------------------
// Communication thread: a FIFO of gradient buckets [start, end), each all-reduced in place with the ring.
// MPI_THREAD_SERIALIZED is enough: while the comm thread has work the main thread makes no MPI calls.
typedef struct {
    float *G, *tmp;
    const size_t *off;
    size_t bucket, pending_end;  // floats; gradients [pending_end, n) are already queued
    size_t qs[NPARAM + 1], qe[NPARAM + 1];
    int pushed, done, quit, zero;
    double busy;                 // seconds spent inside the ring
    pthread_mutex_t mu;
    pthread_cond_t cv;
} Comm;

static void *comm_main(void *arg) {
    Comm *c = arg;
    pthread_mutex_lock(&c->mu);
    for (;;) {
        while (c->done == c->pushed && !c->quit) pthread_cond_wait(&c->cv, &c->mu);
        if (c->done == c->pushed) break;
        size_t s = c->qs[c->done], e = c->qe[c->done];
        pthread_mutex_unlock(&c->mu);
        double t0 = now_s();
        if (c->zero) ring_reduce_scatter(c->G + s, e - s, c->tmp, MPI_COMM_WORLD);  // ZeRO-1: first half only
        else ring_allreduce(c->G + s, e - s, c->tmp, MPI_COMM_WORLD);
        double t = now_s() - t0;
        pthread_mutex_lock(&c->mu);
        c->busy += t;
        c->done++;
        pthread_cond_broadcast(&c->cv);
    }
    pthread_mutex_unlock(&c->mu);
    return NULL;
}

// backward() callback: gradients of parameters i.. are final. Queue them once there is a bucket's worth.
static void on_ready(int i, void *ctx) {
    Comm *c = ctx;
    size_t start = c->off[i];
    if (c->pending_end - start < c->bucket && start != 0) return;
    pthread_mutex_lock(&c->mu);
    c->qs[c->pushed] = start;
    c->qe[c->pushed] = c->pending_end;
    c->pushed++;
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
    c->pending_end = start;
}

static void comm_wait(Comm *c) {
    pthread_mutex_lock(&c->mu);
    while (c->done < c->pushed) pthread_cond_wait(&c->cv, &c->mu);
    pthread_mutex_unlock(&c->mu);
}

// ---------------------------------------------------------------------------------------------------------------
// AdamW on the flat range [lo, hi) (bias-corrected; decoupled weight decay on the four matrices only).
static void adamw(float *W, const float *G, float *m1, float *m2, const size_t *off, size_t lo, size_t hi, int step,
                  double lr, double wd) {
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float c1 = 1 - powf(b1, step + 1), c2 = 1 - powf(b2, step + 1);
    for (int i = 0; i < NPARAM; i++) {
        size_t a = lo > off[i] ? lo : off[i], b = hi < off[i + 1] ? hi : off[i + 1];
        float decay = (i == P_WQKV || i == P_WO || i == P_W1 || i == P_W2) ? (float)(lr * wd) : 0;
        for (size_t j = a; j < b; j++) {
            float g = G[j];
            m1[j] = b1 * m1[j] + (1 - b1) * g;
            m2[j] = b2 * m2[j] + (1 - b2) * g * g;
            W[j] -= (float)lr * (m1[j] / c1) / (sqrtf(m2[j] / c2) + eps) + decay * W[j];
        }
    }
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(const double *v, int n) {
    double *s = malloc(n * sizeof(double));
    memcpy(s, v, n * sizeof(double));
    qsort(s, n, sizeof(double), cmp_d);
    double m = n % 2 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
    free(s);
    return m;
}

// comm_exposed: time from the end of the backward pass until the gradients are reduced (what overlap tries to hide).
// Without overlap it splits into imbalance (waiting at a barrier for the slowest rank) + the ring itself (comm_busy).
// With overlap, comm_busy is the comm thread's time inside the ring, waits for slower ranks included.
// gather (ZeRO-1 only): the all-gather of the updated weights after the optimizer.
enum { S_DATA, S_FWD, S_BWD, S_WAIT, S_IMBAL, S_BUSY, S_OPT, S_GATHER, S_STEP, NSTAT };
static const char *STAT_NAMES[NSTAT] = {"data", "forward", "backward", "comm_exposed", "imbalance", "comm_busy",
                                        "optimizer", "weight_gather", "step"};

int main(int argc, char **argv) {
    int provided, rank, P;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    Cfg c = {256, 768, 12, 3072};
    int steps = 30, batch = 4, overlap = 1, warmup = 3, zero = 0;
    double lr = 1e-3, bucket_mb = 4, wd = 0.01, teacher_scale = 0.05;
    const char *out = NULL;
    for (int i = 1; i + 1 < argc; i += 2) {
        const char *k = argv[i], *v = argv[i + 1];
        if (!strcmp(k, "--steps")) steps = atoi(v);
        else if (!strcmp(k, "--batch")) batch = atoi(v);
        else if (!strcmp(k, "--T")) c.T = atoi(v);
        else if (!strcmp(k, "--overlap")) overlap = atoi(v);
        else if (!strcmp(k, "--zero")) zero = atoi(v);
        else if (!strcmp(k, "--bucket-mb")) bucket_mb = atof(v);
        else if (!strcmp(k, "--lr")) lr = atof(v);
        else if (!strcmp(k, "--warmup")) warmup = atoi(v);
        else if (!strcmp(k, "--out")) out = v;
        else { if (!rank) fprintf(stderr, "unknown option %s\n", k); MPI_Abort(MPI_COMM_WORLD, 1); }
    }
    if (batch % P) { if (!rank) fprintf(stderr, "--batch must be a multiple of the number of ranks\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    if (overlap && provided < MPI_THREAD_SERIALIZED) { if (!rank) fprintf(stderr, "MPI lacks MPI_THREAD_SERIALIZED\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    int local = batch / P;
    size_t off[NPARAM + 1], Td = (size_t)c.T * c.d;
    param_offsets(c, off);
    size_t n = off[NPARAM];

    float *W = falloc(n), *Wt = falloc(n), *G = falloc(n), *m1 = falloc(n), *m2 = falloc(n), *tmp = falloc(n);
    init_params(W, off, 2, 0.02f);              // student
    init_params(Wt, off, 1, teacher_scale);     // teacher
    memset(m1, 0, n * 4);
    memset(m2, 0, n * 4);
    float *xs = falloc(local * Td), *tg = falloc(local * Td), *dy = falloc(Td);
    Acts A = acts_alloc(c);

    Comm cm = {.G = G, .tmp = tmp, .off = off, .bucket = (size_t)(bucket_mb * (1 << 20) / 4),
               .zero = zero};
    pthread_t th;
    pthread_mutex_init(&cm.mu, NULL);
    pthread_cond_init(&cm.cv, NULL);
    if (overlap) pthread_create(&th, NULL, comm_main, &cm);

    if (!rank)
        printf("%d ranks x %d samples (global batch %d, T=%d) | %.1f M params | overlap %s, buckets %.1f MB, %s\n",
               P, local, batch, c.T, n / 1e6, overlap ? "on" : "off", bucket_mb,
               zero ? "ZeRO-1 (sharded optimizer)" : "all-reduce + full optimizer on every rank");
    double *loss = calloc(steps, sizeof(double)), *st = calloc((size_t)steps * NSTAT, sizeof(double));
    const double inv = 1.0 / ((double)batch * Td);
    for (int s = 0; s < steps; s++) {
        double *T_ = st + (size_t)s * NSTAT, t0 = now_s(), t1;
        // data: this rank's samples are global indices rank*local .. rank*local + local-1
        for (int b = 0; b < local; b++) {
            make_input(xs + b * Td, Td, s, rank * local + b);
            forward(&A, Wt, off, xs + b * Td);
            memcpy(tg + b * Td, A.y, Td * 4);
        }
        T_[S_DATA] = now_s() - t0;
        MPI_Barrier(MPI_COMM_WORLD);  // start every step together, so one rank's slow data does not count as comm

        double tstep = now_s(), lsum = 0;
        memset(G, 0, n * 4);
        cm.pending_end = n;
        cm.pushed = cm.done = 0;
        cm.busy = 0;
        for (int b = 0; b < local; b++) {
            t0 = now_s();
            forward(&A, W, off, xs + b * Td);
            for (size_t i = 0; i < Td; i++) {
                float e = A.y[i] - tg[b * Td + i];
                lsum += 0.5 * e * e * inv;
                dy[i] = (float)(e * inv);
            }
            t1 = now_s();
            T_[S_FWD] += t1 - t0;
            int last = b == local - 1;
            backward(&A, W, G, off, dy, NULL, overlap && last ? on_ready : NULL, &cm);
            T_[S_BWD] += now_s() - t1;
        }
        t0 = now_s();
        if (overlap) {
            comm_wait(&cm);
            T_[S_BUSY] = cm.busy;
        } else {
            MPI_Barrier(MPI_COMM_WORLD);
            t1 = now_s();
            T_[S_IMBAL] = t1 - t0;
            cm.qs[0] = 0, cm.qe[0] = n, cm.pushed = cm.done = 1;  // one bucket: everything
            if (zero) ring_reduce_scatter(G, n, tmp, MPI_COMM_WORLD);
            else ring_allreduce(G, n, tmp, MPI_COMM_WORLD);
            T_[S_BUSY] = now_s() - t1;
        }
        T_[S_WAIT] = now_s() - t0;

        t0 = now_s();
        if (!zero) {
            adamw(W, G, m1, m2, off, 0, n, s, lr, wd);
            T_[S_OPT] = now_s() - t0;
        } else {  // each rank updates only the chunk of each bucket it owns, then the weights are all-gathered
            for (int k = 0; k < cm.pushed; k++) {
                size_t o, cnt;
                ring_owned_chunk(cm.qe[k] - cm.qs[k], MPI_COMM_WORLD, &o, &cnt);
                adamw(W, G, m1, m2, off, cm.qs[k] + o, cm.qs[k] + o + cnt, s, lr, wd);
            }
            t1 = now_s();
            T_[S_OPT] = t1 - t0;
            for (int k = 0; k < cm.pushed; k++) ring_all_gather(W + cm.qs[k], cm.qe[k] - cm.qs[k], MPI_COMM_WORLD);
            T_[S_GATHER] = now_s() - t1;
        }

        T_[S_STEP] = now_s() - tstep;
        MPI_Allreduce(&lsum, &loss[s], 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double mx;  // a step ends when the slowest rank finishes it
        MPI_Allreduce(&T_[S_STEP], &mx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        T_[S_STEP] = mx;
        if (!rank && (s < 3 || s % 10 == 9 || s == steps - 1))
            printf("step %3d  loss %.6f  step %.0f ms (fwd %.0f, bwd %.0f, comm exposed %.1f / imbalance %.1f / ring %.1f, opt %.1f, gather %.1f)\n",
                   s, loss[s], T_[S_STEP] * 1e3, T_[S_FWD] * 1e3, T_[S_BWD] * 1e3, T_[S_WAIT] * 1e3, T_[S_IMBAL] * 1e3,
                   T_[S_BUSY] * 1e3, T_[S_OPT] * 1e3, T_[S_GATHER] * 1e3);
    }
    if (overlap) {
        pthread_mutex_lock(&cm.mu);
        cm.quit = 1;
        pthread_cond_broadcast(&cm.cv);
        pthread_mutex_unlock(&cm.mu);
        pthread_join(th, NULL);
    }

    // Every rank must end with identical weights; the checksum is also compared across P.
    double cs = 0, cmin, cmax;
    for (size_t j = 0; j < n; j++) cs += fabs((double)W[j]);
    MPI_Allreduce(&cs, &cmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&cs, &cmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (!rank) {
        int k = steps - warmup > 0 ? steps - warmup : steps, s0 = steps - k;
        double med[NSTAT], col[4096];
        for (int j = 0; j < NSTAT; j++) {
            for (int s = 0; s < k; s++) col[s] = st[(size_t)(s0 + s) * NSTAT + j];
            med[j] = median(col, k);
        }
        double tps = batch * (double)c.T / med[S_STEP];
        printf("median step %.1f ms -> %.0f tokens/s | weights identical on all ranks: %s | checksum %.9g\n",
               med[S_STEP] * 1e3, tps, cmin == cmax ? "yes" : "NO", cs);
        FILE *f = out ? fopen(out, "w") : NULL;
        if (f) {
            fprintf(f, "{\n  \"ranks\": %d, \"global_batch\": %d, \"local_batch\": %d, \"T\": %d, \"d\": %d,\n", P,
                    batch, local, c.T, c.d);
            fprintf(f, "  \"params\": %zu, \"steps\": %d, \"warmup\": %d, \"overlap\": %s, \"bucket_mb\": %g, "
                       "\"lr\": %g, \"zero\": %s,\n", n, steps, warmup, overlap ? "true" : "false", bucket_mb, lr,
                    zero ? "true" : "false");
            fprintf(f, "  \"tokens_per_s\": %.6g, \"weights_identical\": %s, \"param_checksum\": %.12g,\n", tps,
                    cmin == cmax ? "true" : "false", cs);
            fprintf(f, "  \"median_seconds\": {");
            for (int j = 0; j < NSTAT; j++) fprintf(f, "%s\"%s\": %.6g", j ? ", " : "", STAT_NAMES[j], med[j]);
            fprintf(f, "},\n  \"loss\": [");
            for (int s = 0; s < steps; s++) fprintf(f, "%s%.9g", s ? ", " : "", loss[s]);
            fprintf(f, "]\n}\n");
            fclose(f);
            printf("wrote %s\n", out);
        }
    }
    MPI_Finalize();
    return cmin == cmax ? 0 : 2;
}
