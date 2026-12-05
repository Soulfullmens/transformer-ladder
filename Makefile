# The ladder: one transformer layer, optimized at every level. Run from the repo root:  make <target>
#
# CPU (any Linux/macOS laptop with gcc; AVX-512 or AVX2):
#   make golden      reference inputs/weights/output for the layer (data/, not committed)
#   make cpu-peak    measure this CPU's FLOP/s and bandwidth roofs      -> results/cpu_peak.json
#   make l2          build + time every C version of the layer           -> results/L2_*.json
#   make roofline    roofline + speedup plots from the above             -> results/*.png
#   make mpi         ring all-reduce vs naive vs MPI_Allreduce, 4 ranks  -> results/L3_mpi_4ranks.json
#
# GPU (Kaggle "GPU T4 x2" or Colab T4; needs nvcc, cuBLAS, NCCL):
#   make gpu         T4 peaks, GEMM ladder, ring all-reduce vs NCCL, and their rooflines
PY      ?= python3
NVCC    ?= nvcc
ARCH    ?= sm_75
R        = results
NP      ?= 4

golden: data/golden_T1024.bin
data/golden_T1024.bin:
	$(PY) spec/layer.py --golden

cpu-peak: | bin
	gcc -O3 -march=native -fopenmp L1_roofline/cpu_peak.c -o bin/cpu_peak
	bin/cpu_peak $(R)/cpu_peak.json

l2: golden
	$(MAKE) -C L2_perf run

roofline:
	$(PY) L1_roofline/roofline.py

mpi: | bin
	mpicc -O3 -march=native -Wall L3_allreduce/ring_mpi.c -o bin/ring_mpi
	mpirun $(MPIFLAGS) --oversubscribe -np $(NP) bin/ring_mpi $(R)/L3_mpi_$(NP)ranks.json
	$(PY) L3_allreduce/plot.py $(R)/L3_mpi_$(NP)ranks.json

gpu: | bin
	$(NVCC) -O3 -arch=$(ARCH) L1_roofline/cuda/peak.cu -o bin/peak
	$(NVCC) -O3 -arch=$(ARCH) L1_roofline/cuda/gemm.cu -lcublas -o bin/gemm
	$(NVCC) -O3 -arch=$(ARCH) L3_allreduce/ring_cuda.cu -lnccl -o bin/ring_cuda
	bin/peak $(R)/T4_peak.json
	bin/gemm $(R)/T4_gemm.json
	$(PY) L1_roofline/roofline.py --hw $(R)/T4_peak.json --points $(R)/T4_gemm.json
	@if [ $$(nvidia-smi -L | wc -l) -ge 2 ]; then bin/ring_cuda $(R)/L3_cuda.json; \
	 else bin/ring_cuda $(R)/L3_virtual.json 4; fi
	for f in $(R)/L3_cuda.json $(R)/L3_virtual.json; do [ -f $$f ] && $(PY) L3_allreduce/plot.py $$f; done; true

bin:
	mkdir -p bin

.PHONY: golden cpu-peak l2 roofline mpi gpu
