// The ring all-reduce (reduce-scatter, then all-gather) from MPI point-to-point messages. Explained in ring_mpi.c;
// shared with L3b_data_parallel/dp_train.c, which uses it to average gradients, and uses the two halves separately
// for ZeRO-1 (each rank updates only the chunk it owns after the reduce-scatter, then the all-gather shares weights).
#pragma once
#include <mpi.h>
#include <stddef.h>

static void chunking(size_t n, int P, size_t *off, size_t *cnt) {
    for (int i = 0; i < P; i++) {
        off[i] = n * i / P;
        cnt[i] = n * (i + 1) / P - off[i];
    }
}

// After ring_reduce_scatter, rank r holds the full sum of chunk (r + 1) % P: [*o, *o + *c).
__attribute__((unused)) static void ring_owned_chunk(size_t n, MPI_Comm comm, size_t *o, size_t *c) {
    int r, P;
    MPI_Comm_rank(comm, &r);
    MPI_Comm_size(comm, &P);
    int i = (r + 1) % P;
    *o = n * i / P;
    *c = n * (i + 1) / P - *o;
}

// P-1 steps: in step s, rank r sends chunk (r - s) right and adds chunk (r - s - 1), received from the left.
static void ring_reduce_scatter(float *buf, size_t n, float *tmp, MPI_Comm comm) {
    int r, P;
    MPI_Comm_rank(comm, &r);
    MPI_Comm_size(comm, &P);
    if (P == 1) return;
    size_t off[256], cnt[256];
    chunking(n, P, off, cnt);
    int right = (r + 1) % P, left = (r - 1 + P) % P;
    for (int s = 0; s < P - 1; s++) {
        int si = ((r - s) % P + P) % P, ri = ((r - s - 1) % P + P) % P;
        MPI_Sendrecv(buf + off[si], (int)cnt[si], MPI_FLOAT, right, s, tmp, (int)cnt[ri], MPI_FLOAT, left, s, comm,
                     MPI_STATUS_IGNORE);
        float *dst = buf + off[ri];
        for (size_t i = 0; i < cnt[ri]; i++) dst[i] += tmp[i];
    }
}

// P-1 steps: the finished chunks travel once more around the ring, each rank overwriting its copy.
static void ring_all_gather(float *buf, size_t n, MPI_Comm comm) {
    int r, P;
    MPI_Comm_rank(comm, &r);
    MPI_Comm_size(comm, &P);
    if (P == 1) return;
    size_t off[256], cnt[256];
    chunking(n, P, off, cnt);
    int right = (r + 1) % P, left = (r - 1 + P) % P;
    for (int s = 0; s < P - 1; s++) {
        int si = ((r + 1 - s) % P + P) % P, ri = ((r - s) % P + P) % P;
        MPI_Sendrecv(buf + off[si], (int)cnt[si], MPI_FLOAT, right, 100 + s, buf + off[ri], (int)cnt[ri], MPI_FLOAT,
                     left, 100 + s, comm, MPI_STATUS_IGNORE);
    }
}

static void ring_allreduce(float *buf, size_t n, float *tmp, MPI_Comm comm) {
    ring_reduce_scatter(buf, n, tmp, comm);
    ring_all_gather(buf, n, comm);
}
