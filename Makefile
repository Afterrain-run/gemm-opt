CC      ?= gcc
MPICC   ?= mpicc
CFLAGS  ?= -O3 -march=native -fopenmp -std=c11 -Wall -Wextra -D_POSIX_C_SOURCE=200809L
INC      = -Iinclude -I/usr/include/x86_64-linux-gnu/openblas-pthread
LIBS     = -lopenblas -lm

SRC_GEMM = src/gemm_basic.c src/gemm_packed.c

all: bench mpi_gemm

bench: src/bench.c $(SRC_GEMM) include/gemm.h
	$(CC) $(CFLAGS) $(INC) src/bench.c $(SRC_GEMM) -o $@ $(LIBS)

mpi_gemm: src/mpi_gemm.c $(SRC_GEMM) include/gemm.h
	$(MPICC) $(CFLAGS) $(INC) src/mpi_gemm.c $(SRC_GEMM) -o $@ $(LIBS)

# 快速正确性测试：包含不是 6/8 倍数的"奇怪"尺寸，专门检查边界处理
test: bench
	./bench 1 7 33 100 257 | awk -F, 'NR>1 { ok = ($$5 < 1e-10); bad += !ok; \
	    printf "%-12s n=%-4s err=%-9s %s\n", $$1, $$2, $$5, ok ? "PASS" : "FAIL" } \
	    END { exit bad > 0 }'

clean:
	rm -f bench mpi_gemm

.PHONY: all test clean
