# Layer 2: the transformer layer in C, one optimization per version.
#   make            build every version
#   make run        time every version on the golden file and write results/L2_*.json
#   make run V=v3   one version
CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter
LDLIBS  = -lm
GOLDEN  ?= ../data/golden_T1024.bin
RESULTS = ../results
BIN     = bin

VERSIONS = $(basename $(wildcard v*_*.c))
V ?= $(VERSIONS)

all: $(addprefix $(BIN)/,$(VERSIONS))

$(BIN)/%: %.c bench.c common.h | $(BIN)
	$(CC) $(CFLAGS) $< bench.c -o $@ $(LDLIBS)

$(BIN):
	mkdir -p $@

$(GOLDEN):
	python spec/layer.py --golden

run: all $(GOLDEN)
	@for v in $(V); do ./$(BIN)/$$v $(GOLDEN) $(RESULTS)/L2_$$v.json || exit 1; done

clean:
	rm -rf $(BIN)

.PHONY: all run clean
