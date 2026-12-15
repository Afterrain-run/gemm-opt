/*
 * mpi_gemm.c - MPI + OpenMP 混合并行 GEMM（一维行划分）
 *
 *   rank 0 生成 A、B
 *   MPI_Scatterv : 把 A 按行切给各进程（n 不整除时前几个进程多拿一行）
 *   MPI_Bcast    : 每个进程都需要完整的 B
 *   本地计算     : C_local = A_local * B，调用 v4 (OpenMP + AVX2)
 *   MPI_Gatherv  : 把各进程的 C 行块收回 rank 0
 *
 * 用法: mpirun -np P ./mpi_gemm n
 * 输出: n,procs,threads,total_s,comm_s,compute_s,gflops,max_rel_err
 *
 * 局限：每个进程都要存完整的 B，通信量 O(P * n^2)，进程很多时不可扩展。
 * 更好的算法是 2D 划分的 SUMMA / Cannon，见 README 的"后续计划"。
 */
#include <cblas.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include "gemm.h"

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int n = argc > 1 ? atoi(argv[1]) : 2048;

    /* 计算每个进程负责的行数与偏移 */
    int *counts = malloc(sizeof(int) * size), *displs = malloc(sizeof(int) * size);
    for (int r = 0, off = 0; r < size; r++) {
        int rows = n / size + (r < n % size ? 1 : 0);
        counts[r] = rows * n;
        displs[r] = off;
        off += counts[r];
    }
    const int my_rows = counts[rank] / n;

    double *A = NULL, *C = NULL;
    double *B = malloc(sizeof(double) * (size_t)n * n);
    double *A_loc = malloc(sizeof(double) * (size_t)my_rows * n + 8);
    double *C_loc = malloc(sizeof(double) * (size_t)my_rows * n + 8);

    if (rank == 0) {
        A = malloc(sizeof(double) * (size_t)n * n);
        C = malloc(sizeof(double) * (size_t)n * n);
        srand(42);
        for (size_t i = 0; i < (size_t)n * n; i++) {
            A[i] = (double)rand() / RAND_MAX - 0.5;
            B[i] = (double)rand() / RAND_MAX - 0.5;
        }
    }

    /* 预热一次（建立 MPI 连接、触发页分配），再正式计时 */
    for (int iter = 0; iter < 2; iter++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        MPI_Scatterv(A, counts, displs, MPI_DOUBLE, A_loc, counts[rank],
                     MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(B, n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double t1 = MPI_Wtime();

        if (my_rows > 0)
            gemm_v4_omp_general(my_rows, n, n, A_loc, n, B, n, C_loc, n);
        double t2 = MPI_Wtime();

        MPI_Gatherv(C_loc, counts[rank], MPI_DOUBLE, C, counts, displs,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double t3 = MPI_Wtime();

        /* 取所有进程中最慢的计算时间 = 负载不均衡时的真实瓶颈 */
        double comp = t2 - t1, comp_max;
        MPI_Reduce(&comp, &comp_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0 && iter == 1) {
            double total = t3 - t0;
            double *R = malloc(sizeof(double) * (size_t)n * n);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                        1.0, A, n, B, n, 0.0, R, n);
            double diff = 0.0, ref = 0.0; /* 范数相对误差，同 bench.c */
            for (size_t i = 0; i < (size_t)n * n; i++) {
                diff = fmax(diff, fabs(C[i] - R[i]));
                ref = fmax(ref, fabs(R[i]));
            }
            double err = diff / ref;
            printf("%d,%d,%d,%.4f,%.4f,%.4f,%.3f,%.2e\n", n, size,
                   omp_get_max_threads(), total, total - comp_max, comp_max,
                   2.0 * n * n * (double)n / total * 1e-9, err);
            free(R);
        }
    }

    free(A); free(B); free(C); free(A_loc); free(C_loc);
    free(counts); free(displs);
    MPI_Finalize();
    return 0;
}
