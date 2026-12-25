/*
 * gemm_packed.c - v3 / v4：BLIS 风格的高性能 GEMM，及供 SUMMA 融合广播使用的 prepacked 接口
 */
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>
#include "gemm.h"

#define MIN(a, b) ((a) < (b) ? (a) : (b))

#define MR GEMM_MR
#define NR GEMM_NR
#define MC GEMM_MC
#define KC GEMM_KC
#define NC GEMM_NC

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
static void pack_B_micro(int kc, int nr, const double *B, int ldb, double *Bp)
{
    for (int p = 0; p < kc; p++) {
        const double *b = B + (size_t)p * ldb;
        int j = 0;
        for (; j < nr; j++) *Bp++ = b[j];
        for (; j < NR; j++) *Bp++ = 0.0;
    }
}

void gemm_pack_A_panel(int m, int k, const double *A, int lda, double *Ap)
{
#pragma omp parallel for schedule(static) if (m >= MC * 2)
    for (int i = 0; i < m; i += MR) {
        const int mr = MIN(MR, m - i);
        double *dst = Ap + (size_t)i * k;
        for (int p = 0; p < k; p++) {
            int r = 0;
            for (; r < mr; r++) *dst++ = A[(size_t)(i + r) * lda + p];
            for (; r < MR; r++) *dst++ = 0.0;
        }
    }
}

void gemm_pack_B_panel(int k, int n, const double *B, int ldb, double *Bp)
{
#pragma omp parallel for schedule(static) if (n >= NR * 16)
    for (int jp = 0; jp < n; jp += NR) {
        pack_B_micro(k, MIN(NR, n - jp), B + jp, ldb, Bp + (size_t)jp * k);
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

#pragma omp parallel if (parallel)
    {
        double *Ap = aligned_alloc(64, sizeof(double) * MC * KC);
        for (int jc = 0; jc < n; jc += NC) {
            const int nc = MIN(NC, n - jc);
            for (int pc = 0; pc < k; pc += KC) {
                const int kc = MIN(KC, k - pc);

#pragma omp for schedule(static)
                for (int jp = 0; jp < nc; jp += NR)
                    pack_B_micro(kc, MIN(NR, nc - jp),
                                 B + (size_t)pc * ldb + jc + jp, ldb,
                                 Bp + (size_t)jp * kc);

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

/*
 * 融合广播专用接口（要求 k <= KC）：
 * - 当 b_prepacked == 1 时，B 已按 NR=8 微面板打包为 gemm_pad(n, NR) * k 连续缓冲，
 *   任意列块 jc 的指针直接是 B + jc * k，完全跳过本地 pack_B。
 * - 当 a_prepacked == 1 时，A 已按 MR=6 微面板打包为 gemm_pad(m, MR) * k 连续缓冲，
 *   任意行块 ic 的指针直接是 A + ic * k，完全跳过本地 pack_A。
 */
void gemm_v4_omp_accumulate_fused(int m, int n, int k,
                                  const double *A, int lda,
                                  const double *B, int ldb,
                                  double *C, int ldc,
                                  int a_prepacked, int b_prepacked)
{
    if (!a_prepacked && !b_prepacked) {
        gemm_packed(m, n, k, A, lda, B, ldb, C, ldc, 1, 0);
        return;
    }

    double *Bp_scratch = b_prepacked ? NULL : aligned_alloc(64, sizeof(double) * KC * NC);

#pragma omp parallel
    {
        double *Ap_scratch = a_prepacked ? NULL : aligned_alloc(64, sizeof(double) * MC * KC);

        for (int jc = 0; jc < n; jc += NC) {
            const int nc = MIN(NC, n - jc);
            const double *Bp_cur;

            if (b_prepacked) {
                Bp_cur = B + (size_t)jc * k;
            } else {
#pragma omp for schedule(static)
                for (int jp = 0; jp < nc; jp += NR)
                    pack_B_micro(k, MIN(NR, nc - jp), B + jc + jp, ldb,
                                 Bp_scratch + (size_t)jp * k);
                Bp_cur = Bp_scratch;
            }

#pragma omp for schedule(dynamic)
            for (int ic = 0; ic < m; ic += MC) {
                const int mc = MIN(MC, m - ic);
                const double *Ap_cur;
                if (a_prepacked) {
                    Ap_cur = A + (size_t)ic * k;
                } else {
                    pack_A(mc, k, A + (size_t)ic * lda, lda, Ap_scratch);
                    Ap_cur = Ap_scratch;
                }
                macro_kernel(mc, nc, k, Ap_cur, Bp_cur, C + (size_t)ic * ldc + jc, ldc);
            }
        }
        free(Ap_scratch);
    }
    free(Bp_scratch);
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
