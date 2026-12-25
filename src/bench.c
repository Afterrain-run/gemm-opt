/*
 * bench.c - 单机正确性校验 + 重复计时基准（输出中位数与 min-max 波动范围）
 *
 * 计时边界约定（Issue #1 统一口径）：
 *   - 仅计时 GEMM 内核本身（包含内部 C 清零与全部计算）；
 *   - 不包含矩阵分配、随机初始化与 OpenBLAS 精度校验。
 *
 * 用法: ./bench [n1 n2 ...]
 * 输出: version,n,reps,median_s,min_s,max_s,gflops_median,max_rel_err
 */
#include <cblas.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "gemm.h"

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void ref_openblas(int n, const double *A, const double *B, double *C)
{
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                1.0, A, n, B, n, 0.0, C, n);
}

typedef struct {
    const char *name;
    gemm_fn fn;
    int max_n;
} version_t;

static const version_t versions[] = {
    {"v0_naive",   gemm_v0_naive,   2048},
    {"v1_reorder", gemm_v1_reorder, 2048},
    {"v2_blocked", gemm_v2_blocked, 4096},
    {"v3_simd",    gemm_v3_simd,    8192},
    {"v4_omp",     gemm_v4_omp,     8192},
    {"openblas",   ref_openblas,    8192},
};

static double max_rel_err(int n, const double *C, const double *R)
{
    double diff = 0.0, ref = 0.0;
    for (size_t i = 0; i < (size_t)n * n; i++) {
        diff = fmax(diff, fabs(C[i] - R[i]));
        ref = fmax(ref, fabs(R[i]));
    }
    return ref > 0 ? diff / ref : diff;
}

int main(int argc, char **argv)
{
    int sizes_default[] = {256, 512, 768, 1024, 1536, 2048};
    int nsizes = argc > 1 ? argc - 1 : (int)(sizeof(sizes_default) / sizeof(int));
    int *sizes = malloc(sizeof(int) * nsizes);
    for (int i = 0; i < nsizes; i++)
        sizes[i] = argc > 1 ? atoi(argv[i + 1]) : sizes_default[i];

    printf("version,n,reps,median_s,min_s,max_s,gflops_median,max_rel_err\n");
    srand(42);
    for (int s = 0; s < nsizes; s++) {
        const int n = sizes[s];
        const size_t bytes = sizeof(double) * (size_t)n * n;
        double *A = aligned_alloc(64, bytes), *B = aligned_alloc(64, bytes);
        double *C = aligned_alloc(64, bytes), *R = aligned_alloc(64, bytes);
        for (size_t i = 0; i < (size_t)n * n; i++) {
            A[i] = (double)rand() / RAND_MAX - 0.5;
            B[i] = (double)rand() / RAND_MAX - 0.5;
        }
        ref_openblas(n, A, B, R);

        const double flops = 2.0 * n * n * (double)n;
        for (size_t v = 0; v < sizeof(versions) / sizeof(versions[0]); v++) {
            if (n > versions[v].max_n) continue;

            /* 预热一次，并根据单次耗时自适应决定重复次数（极慢版本减少重复以免超时） */
            double tw0 = now();
            versions[v].fn(n, A, B, C);
            double warm_s = now() - tw0;

            int reps = 7;
            if (warm_s > 15.0) reps = 1;
            else if (warm_s > 2.0) reps = 3;
            else if (warm_s > 0.3) reps = 5;

            double times[7];
            if (reps == 1) {
                times[0] = warm_s;
            } else {
                for (int r = 0; r < reps; r++) {
                    double t0 = now();
                    versions[v].fn(n, A, B, C);
                    times[r] = now() - t0;
                }
            }
            qsort(times, reps, sizeof(double), cmp_double);
            double med = times[reps / 2];
            double tmin = times[0], tmax = times[reps - 1];

            printf("%s,%d,%d,%.6f,%.6f,%.6f,%.3f,%.2e\n",
                   versions[v].name, n, reps, med, tmin, tmax,
                   flops / med * 1e-9, max_rel_err(n, C, R));
            fflush(stdout);
        }
        free(A); free(B); free(C); free(R);
    }
    free(sizes);
    return 0;
}
