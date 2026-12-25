/*
 * gemm.h - 所有 GEMM 版本的统一接口
 *
 * 计算 C = A * B，A/B/C 都是行主序（row-major）双精度矩阵。
 * 方阵接口内部会先把 C 清零，再累加。
 */
#ifndef GEMM_H
#define GEMM_H

#include <stddef.h>

#define GEMM_MR 6
#define GEMM_NR 8
#define GEMM_MC 72
#define GEMM_KC 256
#define GEMM_NC 2048

static inline int gemm_pad(int x, int align)
{
    return ((x + align - 1) / align) * align;
}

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

/*
 * 供 2D SUMMA 融合广播使用（Issue #2）：
 * - gemm_pack_A_panel: 将 m x k 的 A 子块直接打包成 MR=6 连续微面板 (需 gemm_pad(m, MR) * k 个 double)
 * - gemm_pack_B_panel: 将 k x n 的 B 子块直接打包成 NR=8 连续微面板 (需 gemm_pad(n, NR) * k 个 double)
 * - gemm_v4_omp_accumulate_fused: 要求 k <= GEMM_KC；当 a_prepacked/b_prepacked 为 1 时，
 *   直接消费已打包好的 Ap/Bp 缓冲，跳过本地重复 Packing。
 */
void gemm_pack_A_panel(int m, int k, const double *A, int lda, double *Ap);
void gemm_pack_B_panel(int k, int n, const double *B, int ldb, double *Bp);
void gemm_v4_omp_accumulate_fused(int m, int n, int k,
                                  const double *A, int lda,
                                  const double *B, int ldb,
                                  double *C, int ldc,
                                  int a_prepacked, int b_prepacked);

#endif
