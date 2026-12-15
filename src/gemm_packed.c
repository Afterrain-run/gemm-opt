/*
 * gemm_packed.c - v3 / v4：BLIS 风格的高性能 GEMM
 *
 * 核心思想（参考 Goto & van de Geijn, "Anatomy of High-Performance Matrix
 * Multiplication", 以及 BLIS 框架）：
 *
 *   for jc in 0..n step NC          <- B 的列块，KC x NC 打包后放进 L3
 *     for pc in 0..k step KC        <- 公共维度分块
 *       pack B[pc:pc+KC, jc:jc+NC] -> Bp
 *       for ic in 0..m step MC      <- A 的行块，MC x KC 打包后放进 L2   (v4: OpenMP 并行这一层)
 *         pack A[ic:ic+MC, pc:pc+KC] -> Ap
 *         for jr in 0..NC step NR   <- B 的一个 KC x NR 微面板留在 L1
 *           for ir in 0..MC step MR
 *             micro-kernel: C[MR x NR] += Ap[MR x KC] * Bp[KC x NR]   <- 寄存器
 *
 * 微内核 6x8：C 的 6x8 小块 = 12 个 256-bit ymm 寄存器（每个 4 个 double），
 * 加上 2 个寄存器装 B 的一行 (8 个 double)、1 个寄存器广播 A 的元素，
 * 共 15 个，正好不超过 AVX2 的 16 个 ymm 寄存器。
 * 每次迭代：2 次 load + 6 次 broadcast + 12 条 FMA，FMA 占主导，
 * Haswell 每周期可发射 2 条 FMA，12 个独立累加器也足以掩盖 FMA 的 5 周期延迟
 * （需要 >= 2 * 5 = 10 条独立的 FMA 在飞）。
 *
 * 打包（packing）的作用：把 A/B 子块重排成微内核按顺序读取的连续内存，
 * 消除 TLB miss 和跨步访问，边界处补零，使微内核无需处理边界。
 */
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include "gemm.h"

#define MIN(a, b) ((a) < (b) ? (a) : (b))

#define MR 6
#define NR 8
#define MC 72   /* MC*KC*8 = 144 KB，放进 L2 (Haswell 每核 256 KB) */
#define KC 256  /* KC*NR*8 = 16 KB，B 的微面板放进 L1d (32 KB) */
#define NC 2048 /* KC*NC*8 = 4 MB，放进 L3 */

/* 把 A 的 mc x kc 子块打包成若干个 MR 行的面板，每个面板按列存储 */
static void pack_A(int mc, int kc, const double *A, int lda, double *Ap)
{
    for (int i = 0; i < mc; i += MR) {
        const int mr = MIN(MR, mc - i);
        for (int p = 0; p < kc; p++) {
            int r = 0;
            for (; r < mr; r++) *Ap++ = A[(size_t)(i + r) * lda + p];
            for (; r < MR; r++) *Ap++ = 0.0;
        }
    }
}

/* 把 B 的 kc x nr 列条带打包成一个 NR 宽的微面板，按行存储 */
static void pack_B_panel(int kc, int nr, const double *B, int ldb, double *Bp)
{
    for (int p = 0; p < kc; p++) {
        const double *b = B + (size_t)p * ldb;
        int j = 0;
        for (; j < nr; j++) *Bp++ = b[j];
        for (; j < NR; j++) *Bp++ = 0.0;
    }
}

/* 6x8 AVX2 + FMA 微内核：C[6x8] += a[6 x kc] * b[kc x 8] */
static inline void kernel_6x8(int kc, const double *restrict a,
                              const double *restrict b,
                              double *restrict c, int ldc)
{
    __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
    __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
    __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
    __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
    __m256d c40 = _mm256_setzero_pd(), c41 = _mm256_setzero_pd();
    __m256d c50 = _mm256_setzero_pd(), c51 = _mm256_setzero_pd();

    for (int p = 0; p < kc; p++) {
        const __m256d b0 = _mm256_load_pd(b);
        const __m256d b1 = _mm256_load_pd(b + 4);
        __m256d av;
        av = _mm256_broadcast_sd(a + 0);
        c00 = _mm256_fmadd_pd(av, b0, c00); c01 = _mm256_fmadd_pd(av, b1, c01);
        av = _mm256_broadcast_sd(a + 1);
        c10 = _mm256_fmadd_pd(av, b0, c10); c11 = _mm256_fmadd_pd(av, b1, c11);
        av = _mm256_broadcast_sd(a + 2);
        c20 = _mm256_fmadd_pd(av, b0, c20); c21 = _mm256_fmadd_pd(av, b1, c21);
        av = _mm256_broadcast_sd(a + 3);
        c30 = _mm256_fmadd_pd(av, b0, c30); c31 = _mm256_fmadd_pd(av, b1, c31);
        av = _mm256_broadcast_sd(a + 4);
        c40 = _mm256_fmadd_pd(av, b0, c40); c41 = _mm256_fmadd_pd(av, b1, c41);
        av = _mm256_broadcast_sd(a + 5);
        c50 = _mm256_fmadd_pd(av, b0, c50); c51 = _mm256_fmadd_pd(av, b1, c51);
        a += MR;
        b += NR;
    }

#define ACC_ROW(r, lo, hi)                                                   \
    do {                                                                     \
        double *cr = c + (size_t)(r) * ldc;                                  \
        _mm256_storeu_pd(cr, _mm256_add_pd(_mm256_loadu_pd(cr), lo));        \
        _mm256_storeu_pd(cr + 4, _mm256_add_pd(_mm256_loadu_pd(cr + 4), hi)); \
    } while (0)
    ACC_ROW(0, c00, c01);
    ACC_ROW(1, c10, c11);
    ACC_ROW(2, c20, c21);
    ACC_ROW(3, c30, c31);
    ACC_ROW(4, c40, c41);
    ACC_ROW(5, c50, c51);
#undef ACC_ROW
}

/* 对一个 mc x nc 的 C 块调用微内核，边界块先写入临时缓冲再累加 */
static void macro_kernel(int mc, int nc, int kc, const double *Ap,
                         const double *Bp, double *C, int ldc)
{
    double tmp[MR * NR] __attribute__((aligned(64)));
    for (int jr = 0; jr < nc; jr += NR) {
        const int nr = MIN(NR, nc - jr);
        for (int ir = 0; ir < mc; ir += MR) {
            const int mr = MIN(MR, mc - ir);
            const double *a = Ap + (size_t)ir * kc;
            const double *b = Bp + (size_t)jr * kc;
            double *c = C + (size_t)ir * ldc + jr;
            if (mr == MR && nr == NR) {
                kernel_6x8(kc, a, b, c, ldc);
            } else {
                memset(tmp, 0, sizeof(tmp));
                kernel_6x8(kc, a, b, tmp, NR);
                for (int i = 0; i < mr; i++)
                    for (int j = 0; j < nr; j++)
                        c[(size_t)i * ldc + j] += tmp[i * NR + j];
            }
        }
    }
}

static void gemm_packed(int m, int n, int k,
                        const double *A, int lda,
                        const double *B, int ldb,
                        double *C, int ldc, int parallel, int zero_c)
{
    if (zero_c) {
        for (int i = 0; i < m; i++)
            memset(C + (size_t)i * ldc, 0, sizeof(double) * n);
    }

    double *Bp = aligned_alloc(64, sizeof(double) * KC * NC);

    /* parallel == 0 时 if 子句使并行区只有 1 个线程，等价于串行代码 */
#pragma omp parallel if (parallel)
    {
        double *Ap = aligned_alloc(64, sizeof(double) * MC * KC); /* 每线程私有 */
        for (int jc = 0; jc < n; jc += NC) {
            const int nc = MIN(NC, n - jc);
            for (int pc = 0; pc < k; pc += KC) {
                const int kc = MIN(KC, k - pc);

                /* 所有线程协作打包共享的 Bp；omp for 末尾有隐式 barrier */
#pragma omp for schedule(static)
                for (int jp = 0; jp < nc; jp += NR)
                    pack_B_panel(kc, MIN(NR, nc - jp),
                                 B + (size_t)pc * ldb + jc + jp, ldb,
                                 Bp + (size_t)jp * kc);

                /* 不同线程负责 C 的不同行块，互不冲突，无需加锁 */
#pragma omp for schedule(dynamic)
                for (int ic = 0; ic < m; ic += MC) {
                    const int mc = MIN(MC, m - ic);
                    pack_A(mc, kc, A + (size_t)ic * lda + pc, lda, Ap);
                    macro_kernel(mc, nc, kc, Ap, Bp, C + (size_t)ic * ldc + jc, ldc);
                }
            }
        }
        free(Ap);
    }
    free(Bp);
}

void gemm_v3_simd(int n, const double *A, const double *B, double *C)
{
    gemm_packed(n, n, n, A, n, B, n, C, n, 0, 1);
}

void gemm_v4_omp(int n, const double *A, const double *B, double *C)
{
    gemm_packed(n, n, n, A, n, B, n, C, n, 1, 1);
}

void gemm_v4_omp_general(int m, int n, int k,
                         const double *A, int lda,
                         const double *B, int ldb,
                         double *C, int ldc)
{
    gemm_packed(m, n, k, A, lda, B, ldb, C, ldc, 1, 1);
}

void gemm_v4_omp_accumulate(int m, int n, int k,
                            const double *A, int lda,
                            const double *B, int ldb,
                            double *C, int ldc)
{
    gemm_packed(m, n, k, A, lda, B, ldb, C, ldc, 1, 0);
}
