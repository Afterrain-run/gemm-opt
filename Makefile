CC      ?= gcc
MPICC   ?= mpicc
CFLAGS  ?= -O3 -march=native -fopenmp -std=c11 -Wall -Wextra -D_POSIX_C_SOURCE=200809L
INC      = -Iinclude -I/usr/include/x86_64-linux-gnu/openblas-pthread
LIBS     = -lopenblas -lm

SRC_GEMM = src/gemm_basic.c src/gemm_packed.c

all: bench mpi_gemm mpi_summa roofline_bench

bench: src/bench.c $(SRC_GEMM) include/gemm.h
	$(CC) $(CFLAGS) $(INC) src/bench.c $(SRC_GEMM) -o $@ $(LIBS)

mpi_gemm: src/mpi_gemm.c $(SRC_GEMM) include/gemm.h
	$(MPICC) $(CFLAGS) $(INC) src/mpi_gemm.c $(SRC_GEMM) -o $@ $(LIBS)

mpi_summa: src/mpi_summa.c $(SRC_GEMM) include/gemm.h
	$(MPICC) $(CFLAGS) $(INC) src/mpi_summa.c $(SRC_GEMM) -o $@ $(LIBS)

roofline_bench: src/roofline_bench.c
	$(CC) $(CFLAGS) src/roofline_bench.c -o $@ -lm

# 快速正确性测试：包含不是 6/8/进程网格 倍数的"奇怪"尺寸，检查单机各版与 2D SUMMA (含融合打包模式) 边界处理
test: bench mpi_summa
	./bench 1 7 33 100 257 | awk -F, 'NR>1 { ok = ($$8 < 1e-10); bad += !ok; \
	    printf "%-12s n=%-4s err=%-9s %s\n", $$1, $$2, $$8, ok ? "PASS" : "FAIL" } \
	    END { exit bad > 0 }'
	@for P in 1 2 4; do \
	  for F in 0 1 2; do \
	    mpirun --oversubscribe -np $$P -x OMP_NUM_THREADS=1 ./mpi_summa 517 64 1 $$F 1 | \
	      awk -F, '{ ok = ($$16 >= 0 && $$16 < 1e-12); \
	        printf "%-15s grid=%-4s n=%-4s err=%-9s %s\n", $$1, $$3, $$2, $$16, ok ? "PASS" : "FAIL"; \
	        exit !ok }'; \
	  done; \
	done

clean:
	rm -f bench mpi_gemm mpi_summa roofline_bench

.PHONY: all test clean
