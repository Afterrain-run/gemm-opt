#!/usr/bin/env bash
# 一键跑完所有实验：单机各版本对比 + 多级存储带宽 (Roofline) + 1D MPI + 2D SUMMA 融合消融
set -euo pipefail
cd "$(dirname "$0")/.."
make -s all
mkdir -p results

NCORES=$(nproc)
echo "== CPU: $(lscpu | grep 'Model name' | sed 's/.*: *//'), ${NCORES} cores"

echo "== 1. 单机各版本对比（中位数 + min/max，v0 测到 n=2048）"
OMP_NUM_THREADS=${NCORES} OPENBLAS_NUM_THREADS=${NCORES} \
    ./bench 256 512 768 1024 1536 2048 3072 4096 | tee results/bench.csv

echo "== 2. Roofline 多级缓存与主存带宽实测"
OMP_NUM_THREADS=${NCORES} ./roofline_bench | tee results/roofline_bw.csv

echo "== 3. 1D MPI：进程数 x 线程数 的不同组合 (n=4096)"
echo "n,procs,threads,total_s,comm_s,compute_s,gflops,max_rel_err" > results/mpi.csv
for P in 1 2; do
    for T in 1 2; do
        [ $((P * T)) -le "${NCORES}" ] || continue
        mpirun --oversubscribe --bind-to none -np "$P" -x OMP_NUM_THREADS="$T" \
            ./mpi_gemm 4096 | tee -a results/mpi.csv
    done
done

echo "== 4. 2D SUMMA 同尺寸对比 (n=1024/2048/4096) 与 Packing-Broadcast 融合消融"
echo "algo,n,grid,threads,kb,reps,median_s,min_s,max_s,pack_s,wait_s,comp_s,gflops_median,mem_mb,comm_mb,max_rel_err" > results/summa.csv
for N in 1024 2048; do
    mpirun --oversubscribe --bind-to none -np 2 -x OMP_NUM_THREADS=1 ./mpi_summa "$N" 256 0 0 5 | tee -a results/summa.csv
    for F in 0 1 2; do
        mpirun --oversubscribe --bind-to none -np 2 -x OMP_NUM_THREADS=1 ./mpi_summa "$N" 256 1 "$F" 5 | tee -a results/summa.csv
    done
done
mpirun --oversubscribe --bind-to none -np 1 -x OMP_NUM_THREADS=1 ./mpi_summa 4096 256 0 0 3 | tee -a results/summa.csv
mpirun --oversubscribe --bind-to none -np 1 -x OMP_NUM_THREADS=2 ./mpi_summa 4096 256 0 0 3 | tee -a results/summa.csv
for P in 2 4; do
    mpirun --oversubscribe --bind-to none -np "$P" -x OMP_NUM_THREADS=1 ./mpi_summa 4096 256 0 0 3 | tee -a results/summa.csv
    for F in 0 1 2; do
        mpirun --oversubscribe --bind-to none -np "$P" -x OMP_NUM_THREADS=1 ./mpi_summa 4096 256 1 "$F" 3 | tee -a results/summa.csv
    done
done

python3 scripts/plot.py
