// Ring all-reduce written from MPI point-to-point messages, benchmarked against a naive reduce-to-root and against
// the MPI library's own MPI_Allreduce.
//
//   mpicc -O3 -march=native ring_mpi.c -o ring_mpi && mpirun -np 4 ./ring_mpi ../results/L3_mpi.json
//
// The algorithm (the same one NCCL uses inside a node):
//   Split the buffer into P chunks. Ranks form a ring r -> r+1.
//   1. Reduce-scatter, P-1 steps: in step s, rank r sends chunk (r - s) to its right neighbour and receives chunk
//      (r - s - 1) from its left neighbour, adding it into its own copy. After P-1 steps rank r owns the full sum
//      of chunk (r + 1).
//   2. All-gather, P-1 steps: the finished chunks travel once more around the ring, each rank overwriting its copy.
// Every rank sends 2 (P-1)/P x N bytes in total, independent of P: that is the bandwidth-optimal lower bound, which is
// why "bus bandwidth" (busbw = N / t x 2 (P-1)/P, NCCL's definition) is the number to compare across P.
// The naive version funnels everything through rank 0, which must receive and send (P-1) x N bytes.
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void chunking(size_t n, int P, size_t *off, size_t *cnt) {
    for (int i = 0; i < P; i++) {
        off[i] = n * i / P;
        cnt[i] = n * (i + 1) / P - off[i];
    }
}

void ring_allreduce(float *buf, size_t n, float *tmp, MPI_Comm comm) {
    int r, P;
    MPI_Comm_rank(comm, &r);
    MPI_Comm_size(comm, &P);
    if (P == 1) return;
    size_t off[256], cnt[256];
    chunking(n, P, off, cnt);
    int right = (r + 1) % P, left = (r - 1 + P) % P;
    for (int s = 0; s < P - 1; s++) {  // reduce-scatter
        int si = ((r - s) % P + P) % P, ri = ((r - s - 1) % P + P) % P;
        MPI_Sendrecv(buf + off[si], (int)cnt[si], MPI_FLOAT, right, s, tmp, (int)cnt[ri], MPI_FLOAT, left, s, comm,
                     MPI_STATUS_IGNORE);
        float *dst = buf + off[ri];
        for (size_t i = 0; i < cnt[ri]; i++) dst[i] += tmp[i];
    }
    for (int s = 0; s < P - 1; s++) {  // all-gather
        int si = ((r + 1 - s) % P + P) % P, ri = ((r - s) % P + P) % P;
        MPI_Sendrecv(buf + off[si], (int)cnt[si], MPI_FLOAT, right, 100 + s, buf + off[ri], (int)cnt[ri], MPI_FLOAT,
                     left, 100 + s, comm, MPI_STATUS_IGNORE);
    }
}

void naive_allreduce(float *buf, size_t n, float *tmp, MPI_Comm comm) {
    int r, P;
    MPI_Comm_rank(comm, &r);
    MPI_Comm_size(comm, &P);
    if (r == 0) {
        for (int src = 1; src < P; src++) {
            MPI_Recv(tmp, (int)n, MPI_FLOAT, src, 0, comm, MPI_STATUS_IGNORE);
            for (size_t i = 0; i < n; i++) buf[i] += tmp[i];
        }
        for (int dst = 1; dst < P; dst++) MPI_Send(buf, (int)n, MPI_FLOAT, dst, 1, comm);
    } else {
        MPI_Send(buf, (int)n, MPI_FLOAT, 0, 0, comm);
        MPI_Recv(buf, (int)n, MPI_FLOAT, 0, 1, comm, MPI_STATUS_IGNORE);
    }
}

void library_allreduce(float *buf, size_t n, float *tmp, MPI_Comm comm) {
    (void)tmp;
    MPI_Allreduce(MPI_IN_PLACE, buf, (int)n, MPI_FLOAT, MPI_SUM, comm);
}

// Rank r contributes (r + 1) * (i % 13): small integers, so the float sum is exact and the check can be ==.
static void fill(float *buf, size_t n, int r) {
    for (size_t i = 0; i < n; i++) buf[i] = (float)((r + 1) * (int)(i % 13));
}
static int check(const float *buf, size_t n, int P) {
    float tri = P * (P + 1) / 2;
    for (size_t i = 0; i < n; i++)
        if (buf[i] != tri * (float)(i % 13)) return 0;
    return 1;
}

typedef void (*AllreduceFn)(float *, size_t, float *, MPI_Comm);

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int r, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    const char *path = argc > 1 ? argv[1] : NULL;
    size_t nmax = (size_t)64 << 20;  // 64 M floats = 256 MiB per rank
    float *buf = malloc(nmax * 4), *tmp = malloc(nmax * 4);
    struct { const char *name; AllreduceFn f; } algos[] = {
        {"ring", ring_allreduce}, {"naive_root", naive_allreduce}, {"mpi_allreduce", library_allreduce}};
    int nalg = 3;

    FILE *f = NULL;
    if (r == 0) {
        printf("%d ranks. busbw = bytes / time x 2(P-1)/P\n", P);
        printf("%12s %-14s %10s %10s %10s\n", "bytes", "algorithm", "time_us", "algbw GB/s", "busbw GB/s");
        if (path && (f = fopen(path, "w"))) fprintf(f, "{\n  \"ranks\": %d,\n  \"points\": [\n", P);
    }
    int first = 1, all_ok = 1;
    for (size_t n = 1024; n <= nmax; n *= 4) {
        for (int a = 0; a < nalg; a++) {
            fill(buf, n, r);
            algos[a].f(buf, n, tmp, MPI_COMM_WORLD);
            int ok = check(buf, n, P), all;
            MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
            all_ok &= all;

            int reps = n <= (1 << 16) ? 50 : n <= (1 << 22) ? 10 : 3;
            double best = 1e30;
            for (int k = 0; k < reps; k++) {
                MPI_Barrier(MPI_COMM_WORLD);
                double t0 = MPI_Wtime();
                algos[a].f(buf, n, tmp, MPI_COMM_WORLD);
                double t = MPI_Wtime() - t0, tmax;
                MPI_Allreduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);  // a collective ends at its slowest rank
                if (tmax < best) best = tmax;
            }
            double bytes = n * 4.0, algbw = bytes / best, busbw = algbw * 2 * (P - 1) / P;
            if (r == 0) {
                printf("%12.0f %-14s %10.1f %10.2f %10.2f %s\n", bytes, algos[a].name, best * 1e6, algbw / 1e9,
                       busbw / 1e9, all ? "" : "WRONG");
                if (f)
                    fprintf(f, "%s    {\"algorithm\": \"%s\", \"bytes\": %.0f, \"seconds\": %.6g, \"busbw\": %.6g, "
                               "\"correct\": %s}", first ? "" : ",\n", algos[a].name, bytes, best, busbw,
                            all ? "true" : "false");
                first = 0;
            }
        }
    }
    if (f) {
        fprintf(f, "\n  ]\n}\n");
        fclose(f);
        printf("wrote %s\n", path);
    }
    free(buf);
    free(tmp);
    MPI_Finalize();
    return all_ok ? 0 : 2;
}
