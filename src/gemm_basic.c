/*
 * gemm_basic.c - v0 / v1 / v2：不使用手写 SIMD 的"基础"优化
 */
#include <string.h>
#include "gemm.h"

#define MIN(a, b) ((a) < (b) ? (a) : (b))

/*
 * v0: 朴素 i-j-k。
 * 最内层 k 循环里 B[k*n + j] 每次跨一整行（stride = n），
 * 几乎每次访问都是一次 cache miss，而且编译器无法向量化。
 */
void gemm_v0_naive(int n, const double *A, const double *B, double *C)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++)
                sum += A[(size_t)i * n + k] * B[(size_t)k * n + j];
            C[(size_t)i * n + j] = sum;
        }
}

/*
 * v1: i-k-j。
 * 最内层 j 循环对 B 的一行、C 的一行都是连续访问（stride = 1），
 * A[i][k] 是循环不变量。这样 cache line 被充分利用，
 * 编译器在 -O3 -march=native 下还能自动向量化成 AVX2 指令。
 */
void gemm_v1_reorder(int n, const double *A, const double *B, double *C)
{
    memset(C, 0, sizeof(double) * (size_t)n * n);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            const double a = A[(size_t)i * n + k];
            const double *b = B + (size_t)k * n;
            double *c = C + (size_t)i * n;
            for (int j = 0; j < n; j++)
                c[j] += a * b[j];
        }
}

/*
 * v2: 分块。
 * 当 n 很大时，v1 中 B 的一整行 + C 的一整行装不进 L1/L2，
 * 每次 i 循环都要把整个 B 从内存重新读一遍。
 * 把矩阵切成 BS x BS 的小块，使得工作集 (3 * BS^2 * 8 字节) 留在 cache 内，
 * 每个从内存读进来的数据被复用 BS 次。
 */
#define BS_I 64
#define BS_K 128
#define BS_J 256

void gemm_v2_blocked(int n, const double *A, const double *B, double *C)
{
    memset(C, 0, sizeof(double) * (size_t)n * n);
    for (int jj = 0; jj < n; jj += BS_J) {
        const int je = MIN(jj + BS_J, n);
        for (int kk = 0; kk < n; kk += BS_K) {
            const int ke = MIN(kk + BS_K, n);
            for (int ii = 0; ii < n; ii += BS_I) {
                const int ie = MIN(ii + BS_I, n);
                for (int i = ii; i < ie; i++) {
                    double *c = C + (size_t)i * n;
                    for (int k = kk; k < ke; k++) {
                        const double a = A[(size_t)i * n + k];
                        const double *b = B + (size_t)k * n;
                        for (int j = jj; j < je; j++)
                            c[j] += a * b[j];
                    }
                }
            }
        }
    }
}
