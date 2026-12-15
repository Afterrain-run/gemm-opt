/*
 * bench.c - 正确性校验 + 性能测试，结果以 CSV 输出
 *
 * 用法: ./bench [n1 n2 ...]      默认 n = 256 512 768 1024 1536 2048
 * 输出: version,n,seconds,gflops,max_rel_err
 *
 * 正确性以 OpenBLAS 的 cblas_dgemm 为参考答案。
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

static void ref_openblas(int n, const double *A, const double *B, double *C)
{
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                1.0, A, n, B, n, 0.0, C, n);
}

typedef struct {
    const char *name;
    gemm_fn fn;
    int max_n; /* 太慢的版本在大规模下跳过 */
} version_t;

static const version_t versions[] = {
    {"v0_naive",   gemm_v0_naive,   1024},
    {"v1_reorder", gemm_v1_reorder, 2048},
    {"v2_blocked", gemm_v2_blocked, 4096},
    {"v3_simd",    gemm_v3_simd,    8192},
    {"v4_omp",     gemm_v4_omp,     8192},
    {"openblas",   ref_openblas,    8192},
};

static double max_rel_err(int n, const double *C, const double *R)
{
    /* 用"范数相对误差" max|C-R| / max|R|：逐元素相对误差在 R[i] 接近 0 时
       会被浮点舍入放大到毫无意义，范数形式才反映真实精度 */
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

    printf("version,n,seconds,gflops,max_rel_err\n");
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

        for (size_t v = 0; v < sizeof(versions) / sizeof(versions[0]); v++) {
            if (n > versions[v].max_n) continue;
            /* 预热一次，然后取多次运行中最快的一次（排除噪声） */
            versions[v].fn(n, A, B, C);
            const double flops = 2.0 * n * n * (double)n;
            int reps = flops < 2e9 ? 5 : (flops < 2e10 ? 3 : 1);
            double best = 1e30;
            for (int r = 0; r < reps; r++) {
                double t0 = now();
                versions[v].fn(n, A, B, C);
                double t = now() - t0;
                if (t < best) best = t;
            }
            printf("%s,%d,%.6f,%.3f,%.2e\n", versions[v].name, n, best,
                   flops / best * 1e-9, max_rel_err(n, C, R));
            fflush(stdout);
        }
        free(A); free(B); free(C); free(R);
    }
    free(sizes);
    return 0;
}
