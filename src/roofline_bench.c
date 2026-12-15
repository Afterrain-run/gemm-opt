/*
 * roofline_bench.c - 实测多级存储带宽（L1 / L2 / L3 / DRAM），用于构建 Roofline 模型
 *
 * 测试内容：
 *   1. 不同工作集大小下的 AVX2 顺序读带宽：
 *        - L1d : 16 KiB  (< 32 KiB L1d)
 *        - L2  : 128 KiB (< 256 KiB L2)
 *        - L3  : 16 MiB  (< 45 MiB L3)
 *        - DRAM: 256 MiB (>> 45 MiB L3)
 *   2. STREAM Triad (a[i] = b[i] + s * c[i]) 持续主存带宽（单核 vs 多核），
 *      这是 HPC 领域构建 DRAM Roofline 斜线的标准基准（McCalpin STREAM）。
 *
 * 输出 CSV: level,threads,working_set_kb,gbps
 */
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* 单线程/多线程每核独立工作集的 AVX2 顺序读取带宽（避免编译器死代码消除） */
static double measure_read_bw(size_t bytes_per_thread, int threads, int iters)
{
    const size_t n = bytes_per_thread / sizeof(double);
    double best = 1e30;
    volatile double sink = 0.0;

    double *all_buf = aligned_alloc(64, sizeof(double) * n * threads);
    for (size_t i = 0; i < n * threads; i++)
        all_buf[i] = 1.0 + (double)(i & 255) * 1e-6;

    for (int rep = 0; rep < 5; rep++) {
        double sum_out = 0.0;
        double t0 = now();
#pragma omp parallel num_threads(threads) reduction(+ : sum_out)
        {
            const int tid = omp_get_thread_num();
            const double *p = all_buf + (size_t)tid * n;
            __m256d acc0 = _mm256_setzero_pd();
            __m256d acc1 = _mm256_setzero_pd();
            __m256d acc2 = _mm256_setzero_pd();
            __m256d acc3 = _mm256_setzero_pd();
            for (int it = 0; it < iters; it++) {
                for (size_t i = 0; i < n; i += 16) {
                    acc0 = _mm256_add_pd(acc0, _mm256_load_pd(p + i));
                    acc1 = _mm256_add_pd(acc1, _mm256_load_pd(p + i + 4));
                    acc2 = _mm256_add_pd(acc2, _mm256_load_pd(p + i + 8));
                    acc3 = _mm256_add_pd(acc3, _mm256_load_pd(p + i + 12));
                }
            }
            __m256d s = _mm256_add_pd(_mm256_add_pd(acc0, acc1),
                                      _mm256_add_pd(acc2, acc3));
            double tmp[4];
            _mm256_storeu_pd(tmp, s);
            sum_out += tmp[0] + tmp[1] + tmp[2] + tmp[3];
        }
        double dt = now() - t0;
        sink += sum_out;
        if (dt < best) best = dt;
    }
    (void)sink;
    free(all_buf);
    double total_bytes = (double)bytes_per_thread * threads * iters;
    return total_bytes / best * 1e-9;
}

/*
 * STREAM Triad: a[i] = b[i] + scalar * c[i]
 * 使用非临时写 (_mm256_stream_pd) 绕过 write-allocate，精确测量 2 读 + 1 写 = 24 B/elem 的持续 DRAM 带宽；
 * 同时测量常规存储 (含 write-allocate 时实际主存流量为 32 B/elem，但按 STREAM 惯例计 24 B/elem)。
 */
static double measure_stream_triad(size_t n_elems, int threads, int iters)
{
    double *a = aligned_alloc(64, sizeof(double) * n_elems);
    double *b = aligned_alloc(64, sizeof(double) * n_elems);
    double *c = aligned_alloc(64, sizeof(double) * n_elems);

#pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t i = 0; i < n_elems; i++) {
        a[i] = 0.0;
        b[i] = 1.0;
        c[i] = 2.0;
    }

    const __m256d sv = _mm256_set1_pd(3.0);
    double best = 1e30;
    for (int rep = 0; rep < iters; rep++) {
        double t0 = now();
#pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = 0; i < n_elems; i += 4) {
            __m256d bv = _mm256_load_pd(b + i);
            __m256d cv = _mm256_load_pd(c + i);
            _mm256_stream_pd(a + i, _mm256_fmadd_pd(sv, cv, bv));
        }
        _mm_sfence();
        double dt = now() - t0;
        if (dt < best) best = dt;
    }

    volatile double check = a[n_elems / 2];
    (void)check;
    free(a); free(b); free(c);
    return (3.0 * sizeof(double) * n_elems) / best * 1e-9;
}

int main(void)
{
    int max_t = omp_get_max_threads();
    printf("level,threads,working_set_kb,gbps\n");

    struct {
        const char *name;
        size_t bytes;
        int iters;
    } levels[] = {
        {"L1_read",   16ULL * 1024,         200000},
        {"L2_read",   128ULL * 1024,        40000},
        {"L3_read",   16ULL * 1024 * 1024,  200},
        {"DRAM_read", 128ULL * 1024 * 1024, 16},
    };

    int thread_list[2] = {1, max_t};
    int nt = (max_t > 1) ? 2 : 1;

    for (int ti = 0; ti < nt; ti++) {
        int t = thread_list[ti];
        for (size_t l = 0; l < sizeof(levels) / sizeof(levels[0]); l++) {
            double bw = measure_read_bw(levels[l].bytes, t, levels[l].iters);
            printf("%s,%d,%zu,%.2f\n",
                   levels[l].name, t, (levels[l].bytes * t) / 1024, bw);
            fflush(stdout);
        }
        /* 3 x 128 MiB = 384 MiB >> 45 MiB L3 */
        size_t n_triad = (128ULL * 1024 * 1024) / sizeof(double);
        double triad_bw = measure_stream_triad(n_triad, t, 8);
        printf("DRAM_triad,%d,%zu,%.2f\n",
               t, (3 * n_triad * sizeof(double)) / 1024, triad_bw);
        fflush(stdout);
    }
    return 0;
}
