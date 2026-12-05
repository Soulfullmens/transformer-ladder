// Shared harness for the C versions of the transformer layer (Layer 2 of the ladder).
// Every version vN_*.c implements layer_init() and layer_forward(); bench.c times it and checks it against
// the golden output written by spec/layer.py.
#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int T, d, H, F;
    float *x, *y_ref;
    float *ln1_g, *ln1_b, *w_qkv, *b_qkv, *w_o, *b_o, *ln2_g, *ln2_b, *w_1, *b_1, *w_2, *b_2;
} Layer;

// Op sections, in the same order as op_inventory() in spec/layer.py, so per-op times can be put on
// the roofline next to their FLOP and byte counts.
enum { OP_LN1, OP_QKV, OP_ATTN, OP_ATTN_OUT, OP_LN2, OP_FC1, OP_FC2, NOPS };
__attribute__((unused)) static const char *OP_NAMES[NOPS] = {"ln1", "qkv", "attention", "attn_out+res", "ln2", "fc1+gelu", "fc2+res"};

// Implemented by each version.
extern const char *VERSION;
extern const char *VERSION_NOTE;
void layer_init(const Layer *L);
void layer_forward(const Layer *L, const float *x, float *out, double t[NOPS]);

static inline double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

// Time a section and add it to t[op]. Usage: TIMED(t, OP_QKV, { matmul(...); });
#define TIMED(t, op, body)              \
    do {                                \
        double _t0 = now_s();           \
        body;                           \
        (t)[op] += now_s() - _t0;       \
    } while (0)

static inline void *xalloc(size_t bytes) {
    void *p = aligned_alloc(64, (bytes + 63) / 64 * 64);
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", bytes); exit(1); }
    return p;
}
