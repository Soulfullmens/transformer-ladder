# The ladder: one transformer layer, optimized at every level. Run from the repo root:  make <target>
#
# CPU (any Linux/macOS laptop with gcc; AVX-512 or AVX2):
#   make golden      reference inputs/weights/output for the layer (data/, not committed)
#   make cpu-peak    measure this CPU's FLOP/s and bandwidth roofs      -> results/cpu_peak.json
#   make l2          build + time every C version of the layer           -> results/L2_*.json
#   make roofline    roofline + speedup plots from the above             -> results/*.png
#   make mpi         ring all-reduce vs naive vs MPI_Allreduce, 4 ranks  -> results/L3_mpi_4ranks.json
#   make gradcheck   C backward pass vs the float64 NumPy backward
#   make dp          data-parallel training (DDP, overlap, ZeRO-1) on 1/2/4 ranks -> results/L3b_*
#
# GPU (Kaggle "GPU T4 x2" or Colab T4; needs nvcc, cuBLAS, NCCL):
#   make gpu         T4 peaks, GEMM ladder, ring all-reduce vs NCCL, and their rooflines
#   make gpu-layer   the whole layer in CUDA (4 versions) vs PyTorch eager/compile -> results/T4_layer*
#   make gpu-decode  token-by-token inference with a KV cache, vs the memory roof     -> results/T4_decode*
#   make gpu-triton  the layer in Triton (Layer 4) + what torch.compile generates  -> results/T4_triton*, T4_inductor*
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

gradcheck: | bin
	$(PY) spec/layer.py --golden-grad --T 256
	gcc -O3 -march=native -Wall L3b_data_parallel/gradcheck.c -o bin/gradcheck -lm
	bin/gradcheck data/golden_grad_T256.bin

dp: | bin
	MPIFLAGS="$(MPIFLAGS)" $(PY) L3b_data_parallel/run.py
	$(PY) L3b_data_parallel/plot.py

gpu: | bin
	$(NVCC) -O3 -arch=$(ARCH) L1_roofline/cuda/peak.cu -o bin/peak
	$(NVCC) -O3 -arch=$(ARCH) L1_roofline/cuda/gemm.cu -lcublas -o bin/gemm
	$(NVCC) -O3 -arch=$(ARCH) L3_allreduce/ring_cuda.cu $$(sh tools/nccl_flags.sh) -o bin/ring_cuda
	nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu \
	  --format=csv -lms 50 > $(R)/T4_clocks.csv & pid=$$!; bin/peak $(R)/T4_peak.json; s=$$?; kill $$pid; exit $$s
	$(PY) L1_roofline/clocks.py $(R)/T4_clocks.csv
	bin/gemm $(R)/T4_gemm.json
	$(PY) L1_roofline/roofline.py --hw $(R)/T4_peak.json --points $(R)/T4_gemm.json
	@if [ $$(nvidia-smi -L | wc -l) -ge 2 ]; then bin/ring_cuda $(R)/L3_cuda.json; \
	 else bin/ring_cuda $(R)/L3_virtual.json 4; fi
	for f in $(R)/L3_cuda.json $(R)/L3_virtual.json; do [ -f $$f ] && $(PY) L3_allreduce/plot.py $$f; done; true

gpu-layer: golden | bin
	$(PY) spec/layer.py --golden --T 128 > /dev/null
	$(NVCC) -O3 -arch=$(ARCH) L2_gpu/layer.cu -o bin/layer_gpu
	bin/layer_gpu data/golden_T128.bin
	bin/layer_gpu data/golden_T1024.bin $(R)/T4_layer.json
	$(PY) L2_gpu/bench_torch.py data/golden_T1024.bin $(R)/T4_layer_torch.json
	$(PY) L2_gpu/plot.py

# Inference: generate one token at a time with a KV cache (memory-bound), checked against the golden file
gpu-decode: golden | bin
	$(NVCC) -O3 -arch=$(ARCH) L2_gpu/decode.cu -o bin/decode_gpu
	bin/decode_gpu data/golden_T1024.bin $(R)/T4_decode.json
	$(PY) L2_gpu/plot_decode.py

# Real GPT-2 small (OpenAI's weights) writing text with decode.cu's kernels, against Hugging Face (needs a GPU)
gpu-gpt2: bin
	pip install -q transformers
	$(PY) L2_gpu/gpt2_hf.py export data/gpt2.bin
	$(PY) L2_gpu/gpt2_hf.py reference data/gpt2_prompt.bin --n 200
	$(NVCC) -O3 -arch=$(ARCH) L2_gpu/gpt2.cu -o bin/gpt2
	bin/gpt2 data/gpt2.bin data/gpt2_prompt.bin $(R)/T4_gpt2_ours.json fp16 data/gpt2_teacher.bin
	bin/gpt2 data/gpt2.bin data/gpt2_prompt.bin $(R)/T4_gpt2_ours_int8.json int8 data/gpt2_teacher.bin
	$(PY) L2_gpu/gpt2_hf.py compare
	$(PY) L2_gpu/plot_gpt2.py

# Layer 4: the layer in Triton (needs a GPU; TRITON_INTERPRET=1 checks it on a CPU), and what torch.compile generates
gpu-triton: golden
	$(PY) spec/layer.py --golden --T 128 > /dev/null
	$(PY) L4_compilers/layer_triton.py data/golden_T128.bin
	$(PY) L4_compilers/layer_triton.py data/golden_T1024.bin $(R)/T4_triton.json
	$(PY) L4_compilers/inductor_dump.py data/golden_T1024.bin $(R)/T4_inductor
	$(PY) L2_gpu/plot.py

bin:
	mkdir -p bin

.PHONY: golden cpu-peak l2 roofline mpi gradcheck dp gpu gpu-layer gpu-decode gpu-gpt2 gpu-triton
