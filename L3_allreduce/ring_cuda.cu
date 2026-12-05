// Ring all-reduce across GPUs, written by hand, benchmarked against NCCL.
//
//   nvcc -O3 -arch=sm_75 ring_cuda.cu -lnccl -o ring_cuda
//   ./ring_cuda ../results/L3_cuda.json             # all visible GPUs (Kaggle "GPU T4 x2" gives 2)
//   ./ring_cuda ../results/L3_virtual.json 4        # 4 virtual ranks on GPU 0: tests correctness on a single GPU
//
// Same algorithm as ring_mpi.c (reduce-scatter then all-gather, P-1 steps each), but there is no MPI: one host thread
// drives every GPU through its own stream, and CUDA events carry the step-to-step dependencies:
//   rank g, reduce-scatter step s: wait until its left neighbour finished step s-1 (the chunk it sends was updated
//   there), then pull that chunk and add it into its own copy.
// Two ways to move a chunk:
//   copy: cudaMemcpyPeerAsync into a scratch buffer, then an add kernel. Works on any pair of GPUs (staged through
//         host memory when peer access is unavailable, which is common on cloud VMs).
//   p2p:  one kernel on the receiver reads the sender's memory directly over PCIe/NVLink and adds it in. No scratch
//         buffer, one pass. Needs cudaDeviceCanAccessPeer.
// NCCL does the same reduction with far more engineering: pipelined chunks, several channels (rings) at once, and
// low-latency protocols for small messages. The gap between "ring" and "nccl" at small sizes is mostly that.
#include <nccl.h>

#include <algorithm>
#include <chrono>
#include <vector>

#include "../L1_roofline/cuda/common.cuh"

#define CKN(x)                                                                                        \
    do {                                                                                              \
        ncclResult_t r_ = (x);                                                                        \
        if (r_ != ncclSuccess) {                                                                      \
            fprintf(stderr, "%s:%d: NCCL: %s\n", __FILE__, __LINE__, ncclGetErrorString(r_));         \
            exit(1);                                                                                  \
        }                                                                                             \
    } while (0)

constexpr int MAXP = 16;

struct Rank {
    int dev;
    float *buf, *tmp;
    cudaStream_t st;
    cudaEvent_t rs[MAXP], ag[MAXP], done;
};

__global__ void add_into(float *__restrict__ dst, const float *__restrict__ src, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        dst[i] += src[i];
}

__global__ void fill(float *buf, size_t n, int r) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        buf[i] = (float)((r + 1) * (int)(i % 13));
}

static int mod(int a, int P) { return ((a % P) + P) % P; }

enum Mode { COPY, P2P };

void ring_allreduce(std::vector<Rank> &R, size_t n, Mode mode) {
    int P = R.size();
    std::vector<size_t> off(P), cnt(P);
    for (int i = 0; i < P; i++) {
        off[i] = n * i / P;
        cnt[i] = n * (i + 1) / P - off[i];
    }
    for (int s = 0; s < P - 1; s++) {  // reduce-scatter: rank g receives chunk (g - 1 - s) from its left neighbour
        for (int g = 0; g < P; g++) {
            Rank &me = R[g], &left = R[mod(g - 1, P)];
            int c = mod(g - 1 - s, P);
            CK(cudaSetDevice(me.dev));
            if (s > 0) CK(cudaStreamWaitEvent(me.st, left.rs[s - 1], 0));
            if (mode == COPY) {
                CK(cudaMemcpyPeerAsync(me.tmp, me.dev, left.buf + off[c], left.dev, cnt[c] * 4, me.st));
                add_into<<<256, 256, 0, me.st>>>(me.buf + off[c], me.tmp, cnt[c]);
            } else {
                add_into<<<256, 256, 0, me.st>>>(me.buf + off[c], left.buf + off[c], cnt[c]);  // peer read
            }
            CK(cudaEventRecord(me.rs[s], me.st));
        }
    }
    // Barrier between phases: the all-gather overwrites chunks that a slower neighbour may still be reading.
    for (int g = 0; g < P; g++) {
        CK(cudaSetDevice(R[g].dev));
        for (int h = 0; h < P; h++)
            if (h != g) CK(cudaStreamWaitEvent(R[g].st, R[h].rs[P - 2], 0));
    }
    for (int t = 0; t < P - 1; t++) {  // all-gather: rank g receives finished chunk (g - t) from its left neighbour
        for (int g = 0; g < P; g++) {
            Rank &me = R[g], &left = R[mod(g - 1, P)];
            int c = mod(g - t, P);
            CK(cudaSetDevice(me.dev));
            if (t > 0) CK(cudaStreamWaitEvent(me.st, left.ag[t - 1], 0));
            CK(cudaMemcpyPeerAsync(me.buf + off[c], me.dev, left.buf + off[c], left.dev, cnt[c] * 4, me.st));
            CK(cudaEventRecord(me.ag[t], me.st));
        }
    }
}

static void sync_all(std::vector<Rank> &R) {
    for (auto &r : R) {
        CK(cudaSetDevice(r.dev));
        CK(cudaStreamSynchronize(r.st));
    }
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "L3_cuda.json";
    int ndev;
    CK(cudaGetDeviceCount(&ndev));
    int virt = argc > 2 ? atoi(argv[2]) : 0;  // > 0: that many ranks, all on GPU 0
    int P = virt > 0 ? virt : ndev;
    if (P < 2 || P > MAXP) {
        fprintf(stderr, "need 2..%d ranks; found %d GPU(s). On one GPU, run: %s out.json 4\n", MAXP, ndev, argv[0]);
        return 1;
    }
    bool use_nccl = virt == 0;  // NCCL refuses two ranks on one device
    printf("%d ranks on %s\n", P, virt ? "GPU 0 (virtual)" : "separate GPUs");
    for (int g = 0; g < (virt ? 1 : P); g++) {
        cudaDeviceProp p;
        CK(cudaGetDeviceProperties(&p, g));
        printf("  GPU %d: %s\n", g, p.name);
    }

    bool p2p = true;
    for (int g = 0; g < P && !virt; g++) {
        int l = mod(g - 1, P), ok = 0;
        CK(cudaDeviceCanAccessPeer(&ok, g, l));
        if (!ok) p2p = false;
    }
    if (!virt && p2p)
        for (int g = 0; g < P; g++) {
            CK(cudaSetDevice(g));
            cudaError_t e = cudaDeviceEnablePeerAccess(mod(g - 1, P), 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p = false;
            cudaGetLastError();
        }
    printf("peer access between ring neighbours: %s\n", virt ? "n/a (same device)" : p2p ? "yes" : "NO (copy mode only)");

    size_t nmax = (size_t)64 << 20;  // 256 MiB per rank
    std::vector<Rank> R(P);
    for (int g = 0; g < P; g++) {
        R[g].dev = virt ? 0 : g;
        CK(cudaSetDevice(R[g].dev));
        CK(cudaMalloc(&R[g].buf, nmax * 4));
        CK(cudaMalloc(&R[g].tmp, nmax * 4 / P + 64));
        CK(cudaStreamCreateWithFlags(&R[g].st, cudaStreamNonBlocking));
        for (int s = 0; s < MAXP; s++) {
            CK(cudaEventCreateWithFlags(&R[g].rs[s], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&R[g].ag[s], cudaEventDisableTiming));
        }
    }
    std::vector<ncclComm_t> comms(P);
    if (use_nccl) {
        std::vector<int> devs(P);
        for (int g = 0; g < P; g++) devs[g] = g;
        CKN(ncclCommInitAll(comms.data(), P, devs.data()));
    }

    struct Algo { const char *name; int kind; };  // kind: 0 ring-copy, 1 ring-p2p, 2 nccl
    std::vector<Algo> algos = {{"ring_copy", 0}};
    if (p2p || virt) algos.push_back({"ring_p2p", 1});
    if (use_nccl) algos.push_back({"nccl", 2});

    auto run = [&](const Algo &a, size_t n) {
        if (a.kind == 2) {
            CKN(ncclGroupStart());
            for (int g = 0; g < P; g++)
                CKN(ncclAllReduce(R[g].buf, R[g].buf, n, ncclFloat, ncclSum, comms[g], R[g].st));
            CKN(ncclGroupEnd());
        } else {
            ring_allreduce(R, n, a.kind == 0 ? COPY : P2P);
        }
        sync_all(R);
    };

    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return 1; }
    fprintf(f, "{\n  \"ranks\": %d,\n  \"virtual\": %s,\n  \"points\": [\n", P, virt ? "true" : "false");
    printf("%12s %-10s %10s %11s %s\n", "bytes", "algorithm", "time_us", "busbw GB/s", "check");
    bool first = true, all_ok = true;
    std::vector<float> host(nmax);
    for (size_t n = 1024; n <= nmax; n *= 4) {
        for (auto &a : algos) {
            for (int g = 0; g < P; g++) {
                CK(cudaSetDevice(R[g].dev));
                fill<<<256, 256, 0, R[g].st>>>(R[g].buf, n, g);
            }
            sync_all(R);
            run(a, n);
            bool ok = true;
            float tri = P * (P + 1) / 2;
            for (int g = 0; g < P && ok; g++) {
                CK(cudaSetDevice(R[g].dev));
                CK(cudaMemcpy(host.data(), R[g].buf, n * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < n; i++)
                    if (host[i] != tri * (float)(i % 13)) { ok = false; break; }
            }
            all_ok &= ok;
            int reps = n <= (1 << 16) ? 50 : n <= (1 << 22) ? 20 : 5;
            std::vector<double> ts;
            for (int k = 0; k < reps; k++) {
                auto t0 = std::chrono::steady_clock::now();
                run(a, n);
                ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(ts.begin(), ts.end());
            double t = ts[ts.size() / 2], busbw = n * 4.0 / t * 2 * (P - 1) / P;
            printf("%12zu %-10s %10.1f %11.2f %s\n", n * 4, a.name, t * 1e6, busbw / 1e9, ok ? "OK" : "WRONG");
            fprintf(f, "%s    {\"algorithm\": \"%s\", \"bytes\": %zu, \"seconds\": %.6g, \"busbw\": %.6g, \"correct\": %s}",
                    first ? "" : ",\n", a.name, n * 4, t, busbw, ok ? "true" : "false");
            first = false;
        }
    }
    fprintf(f, "\n  ]\n}\n");
    fclose(f);
    printf("wrote %s%s\n", path, all_ok ? "" : " (SOME RESULTS WRONG)");
    if (use_nccl)
        for (auto c : comms) ncclCommDestroy(c);
    return all_ok ? 0 : 2;
}
