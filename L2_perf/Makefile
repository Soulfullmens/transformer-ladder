# Layer 2: the transformer layer in C, one optimization per version.
#   make              build every version
#   make run          time every version on the golden file and write results/L2_*.json
#   make run V=v3_microkernel   one version
#   REPEATS=3         separate process runs per version; the median one is kept (this VM is noisy)
CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter
LDLIBS  = -lm
GOLDEN  ?= ../data/golden_T1024.bin
RESULTS = ../results
BIN     = bin
REPEATS ?= 3

VERSIONS = $(basename $(wildcard v*_*.c))
V ?= $(VERSIONS)

all: $(addprefix $(BIN)/,$(VERSIONS))

$(BIN)/%: %.c bench.c common.h | $(BIN)
	$(CC) $(CFLAGS) $< bench.c -o $@ $(LDLIBS)

$(BIN):
	mkdir -p $@

$(GOLDEN):
	cd .. && python3 spec/layer.py --golden

run: all $(GOLDEN)
	@for v in $(V); do \
	  runs=""; \
	  for r in $$(seq $(REPEATS)); do \
	    ./$(BIN)/$$v $(GOLDEN) $(BIN)/$$v.run$$r.json > $(BIN)/$$v.run$$r.txt || { cat $(BIN)/$$v.run$$r.txt; exit 1; }; \
	    head -1 $(BIN)/$$v.run$$r.txt; \
	    runs="$$runs $(BIN)/$$v.run$$r.json"; \
	  done; \
	  python3 median.py $(RESULTS)/L2_$$v.json $$runs || exit 1; \
	done

clean:
	rm -rf $(BIN)

.PHONY: all run clean
