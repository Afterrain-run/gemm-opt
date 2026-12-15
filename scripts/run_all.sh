#!/usr/bin/env bash
# 一键跑完所有实验：单机各版本对比 + 多级存储带宽 (Roofline) + 1D MPI + 2D SUMMA，结果写入 results/
set -euo pipefail
cd "$(dirname "$0")/.."
make -s all
mkdir -p results

NCORES=$(nproc)
echo "== CPU: $(lscpu | grep 'Model name' | sed 's/.*: *//'), ${NCORES} cores"

echo "== 单机各版本对比 (OMP_NUM_THREADS=${NCORES})"
OMP_NUM_THREADS=${NCORES} OPENBLAS_NUM_THREADS=${NCORES} \
    ./bench 256 512 768 1024 1536 2048 3072 4096 | tee results/bench.csv

echo "== Roofline 多级缓存与主存带宽实测"
OMP_NUM_THREADS=${NCORES} ./roofline_bench | tee results/roofline_bw.csv

echo "== 1D MPI：进程数 x 线程数 的不同组合 (n=4096)"
echo "n,procs,threads,total_s,comm_s,compute_s,gflops,max_rel_err" > results/mpi.csv
for P in 1 2; do
    for T in 1 2; do
        [ $((P * T)) -le "${NCORES}" ] || continue
        mpirun --oversubscribe --bind-to none -np "$P" -x OMP_NUM_THREADS="$T" \
            ./mpi_gemm 4096 | tee -a results/mpi.csv
    done
done

echo "== 2D SUMMA：不同进程网格与同步/异步双缓冲对比 (n=4096)"
echo "algo,n,grid,threads,kb,total_s,comm_s,compute_s,gflops,mem_mb,comm_mb,max_rel_err" > results/summa.csv
mpirun --oversubscribe --bind-to none -np 1 -x OMP_NUM_THREADS=1 ./mpi_summa 4096 256 0 | tee -a results/summa.csv
mpirun --oversubscribe --bind-to none -np 1 -x OMP_NUM_THREADS=2 ./mpi_summa 4096 256 0 | tee -a results/summa.csv
for P in 2 4; do
    for A in 0 1; do
        mpirun --oversubscribe --bind-to none -np "$P" -x OMP_NUM_THREADS=1 \
            ./mpi_summa 4096 256 "$A" | tee -a results/summa.csv
    done
done

python3 scripts/plot.py
