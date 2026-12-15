/*
 * gemm.h - 所有 GEMM 版本的统一接口
 *
 * 计算 C = A * B，A/B/C 都是 n x n 的行主序（row-major）双精度方阵。
 * 每个版本内部会先把 C 清零，再累加。
 */
#ifndef GEMM_H
#define GEMM_H

#include <stddef.h>

typedef void (*gemm_fn)(int n, const double *A, const double *B, double *C);

/* v0: 教科书三重循环 i-j-k */
void gemm_v0_naive(int n, const double *A, const double *B, double *C);
/* v1: 调整循环顺序为 i-k-j，让最内层顺序访问内存 */
void gemm_v1_reorder(int n, const double *A, const double *B, double *C);
/* v2: 在 v1 基础上做 cache 分块（tiling） */
void gemm_v2_blocked(int n, const double *A, const double *B, double *C);
/* v3: 数据打包（packing）+ 6x8 AVX2/FMA 寄存器分块微内核（BLIS 风格） */
void gemm_v3_simd(int n, const double *A, const double *B, double *C);
/* v4: v3 + OpenMP 多线程 */
void gemm_v4_omp(int n, const double *A, const double *B, double *C);

/*
 * 通用版本：C(m x n) = A(m x k) * B(k x n)，行主序，lda/ldb/ldc 为行跨度。
 * MPI 版本里每个进程只算 A 的若干行，需要这个非方阵接口。
 */
void gemm_v4_omp_general(int m, int n, int k,
                         const double *A, int lda,
                         const double *B, int ldb,
                         double *C, int ldc);

/* C += A * B（不清零 C），供 2D SUMMA 按 K 面板分步累加使用 */
void gemm_v4_omp_accumulate(int m, int n, int k,
                            const double *A, int lda,
                            const double *B, int ldb,
                            double *C, int ldc);

#endif
