/*
 * mpi_summa.c - 二维划分分布式矩阵乘法 SUMMA (MPI + OpenMP + AVX2)
 *
 * 参考: R. van de Geijn, J. Watts, "SUMMA: Scalable Universal Matrix
 * Multiplication Algorithm", Concurrency: Practice and Experience, 1997.
 *
 * 为什么需要 2D SUMMA？（对比 mpi_gemm.c 的 1D 行划分）
 *   - 1D 行划分中每个进程都要保存完整的 B (n x n)：
 *       单进程内存 O(n^2)，单进程通信量 O(n^2)，进程数 P 增大时内存完全不降。
 *   - 2D SUMMA 把 P 个进程排成 pr x pc 的二维笛卡尔网格（MPI_Cart_create）：
 *       进程 (r, c) 只持有 A_loc (n/pr x n/pc)、B_loc (n/pr x n/pc)、C_loc (n/pr x n/pc)
 *       以及两个宽度为 kb 的条带缓冲区：
 *       单进程内存降为 O(n^2 / P)，单进程通信量降为 O(n^2 / sqrt(P))！
 *
 * 算法流程（沿公共维度 K 以面板宽度 kb 推进）：
 *   对每一步面板 [k0, k0 + cur_kb)：
 *     1. 持有 A[:, k0:k0+cur_kb] 的那一列进程 (col == oc) 在【行通信子 row_comm】内广播 A_panel
 *     2. 持有 B[k0:k0+cur_kb, :] 的那一行进程 (row == orow) 在【列通信子 col_comm】内广播 B_panel
 *     3. 所有进程本地执行 C_loc += A_panel * B_panel（调用 gemm_v4_omp_accumulate）
 *
 * 同时支持双缓冲非阻塞流水线（async=1）：
 *   在计算第 s 步面板的同时，用 MPI_Ibcast 后台传输第 s+1 步的 A_panel / B_panel，
 *   实现通信与计算重叠（Communication-Computation Overlap）。
 *
 * 用法: mpirun -np P ./mpi_summa [n=2048] [kb=256] [async=0|1]
 * 输出: algo,n,grid,threads,kb,total_s,comm_s,compute_s,gflops,mem_mb,comm_mb,max_rel_err
 */
#include <cblas.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gemm.h"

#define MIN(a, b) ((a) < (b) ? (a) : (b))

static inline int blk_len(int n, int p, int idx)
{
    return (n / p) + (idx < (n % p) ? 1 : 0);
}

static inline int blk_off(int n, int p, int idx)
{
    return idx * (n / p) + (idx < (n % p) ? idx : (n % p));
}

/* 由全局坐标 (i, j) 确定性生成 [-0.5, 0.5] 元素，使各进程无需在根进程分配整张大矩阵 */
static inline double elem_val(int i, int j, uint64_t seed)
{
    uint64_t x = ((uint64_t)i * 0x9E3779B97F4A7C15ULL) ^
                 ((uint64_t)j * 0xBF58476D1CE4E5B9ULL) ^ seed;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return (double)(x >> 11) * (1.0 / 9007199254740992.0) - 0.5;
}

typedef struct {
    int k0;
    int kb;
    int oc;
    int orow;
} panel_step_t;

static void pack_local_panels(const panel_step_t *st,
                              int my_row, int my_col, int n, int pr, int pc,
                              int m_loc, int kA_loc, int n_loc,
                              const double *A_loc, const double *B_loc,
                              double *A_panel, double *B_panel)
{
    if (my_col == st->oc && m_loc > 0) {
        int loc_c = st->k0 - blk_off(n, pc, st->oc);
        for (int i = 0; i < m_loc; i++)
            memcpy(A_panel + (size_t)i * st->kb,
                   A_loc + (size_t)i * kA_loc + loc_c,
                   sizeof(double) * st->kb);
    }
    if (my_row == st->orow && n_loc > 0) {
        int loc_r = st->k0 - blk_off(n, pr, st->orow);
        memcpy(B_panel,
               B_loc + (size_t)loc_r * n_loc,
               sizeof(double) * (size_t)st->kb * n_loc);
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    const int n     = argc > 1 ? atoi(argv[1]) : 2048;
    const int kb    = argc > 2 ? atoi(argv[2]) : 256;
    const int async = argc > 3 ? atoi(argv[3]) : 0;

    /* 构建 pr x pc 二维笛卡尔进程网格，并拆分为行通信子与列通信子 */
    int dims[2] = {0, 0}, periods[2] = {0, 0};
    MPI_Dims_create(world_size, 2, dims);
    const int pr = dims[0], pc = dims[1];

    MPI_Comm cart_comm, row_comm, col_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);
    int rank, coords[2];
    MPI_Comm_rank(cart_comm, &rank);
    MPI_Cart_coords(cart_comm, rank, 2, coords);
    const int my_row = coords[0], my_col = coords[1];

    int keep_row[2] = {0, 1}, keep_col[2] = {1, 0};
    MPI_Cart_sub(cart_comm, keep_row, &row_comm); /* 同一进程行内通信（横向广播 A） */
    MPI_Cart_sub(cart_comm, keep_col, &col_comm); /* 同一进程列内通信（纵向广播 B） */

    /* 当前进程负责的局部块尺寸 */
    const int r0     = blk_off(n, pr, my_row);
    const int c0     = blk_off(n, pc, my_col);
    const int m_loc  = blk_len(n, pr, my_row);
    const int n_loc  = blk_len(n, pc, my_col);
    const int kA_loc = n_loc; /* A 的列划分与网格列一致 */
    const int kB_loc = m_loc; /* B 的行划分与网格行一致 */

    double *A_loc = aligned_alloc(64, sizeof(double) * ((size_t)m_loc * kA_loc + 8));
    double *B_loc = aligned_alloc(64, sizeof(double) * ((size_t)kB_loc * n_loc + 8));
    double *C_loc = aligned_alloc(64, sizeof(double) * ((size_t)m_loc * n_loc + 8));

    int nbuf = async ? 2 : 1;
    double *A_panel[2] = {NULL, NULL}, *B_panel[2] = {NULL, NULL};
    for (int b = 0; b < nbuf; b++) {
        A_panel[b] = aligned_alloc(64, sizeof(double) * ((size_t)m_loc * kb + 8));
        B_panel[b] = aligned_alloc(64, sizeof(double) * ((size_t)kb * n_loc + 8));
    }

    for (int i = 0; i < m_loc; i++)
        for (int j = 0; j < kA_loc; j++)
            A_loc[(size_t)i * kA_loc + j] = elem_val(r0 + i, c0 + j, 0x12345678ULL);
    for (int i = 0; i < kB_loc; i++)
        for (int j = 0; j < n_loc; j++)
            B_loc[(size_t)i * n_loc + j] = elem_val(r0 + i, c0 + j, 0x87654321ULL);

    /* 预先切分 K 轴面板，确保每个面板完全落在单一进程列 (A) 与单一进程行 (B) 内 */
    int cap = n / kb + pr + pc + 4, nsteps = 0;
    panel_step_t *steps = malloc(sizeof(panel_step_t) * cap);
    for (int k0 = 0, oc = 0, orow = 0; k0 < n; ) {
        while (oc + 1 < pc && blk_off(n, pc, oc + 1) <= k0) oc++;
        while (orow + 1 < pr && blk_off(n, pr, orow + 1) <= k0) orow++;
        int c_end = blk_off(n, pc, oc) + blk_len(n, pc, oc);
        int r_end = blk_off(n, pr, orow) + blk_len(n, pr, orow);
        int cur = MIN(kb, MIN(c_end - k0, r_end - k0));
        steps[nsteps++] = (panel_step_t){k0, cur, oc, orow};
        k0 += cur;
    }

    /* 统计单进程驻留内存与理论广播接收数据量 */
    double mem_mb = (double)((size_t)m_loc * kA_loc + (size_t)kB_loc * n_loc +
                             (size_t)m_loc * n_loc +
                             (size_t)nbuf * ((size_t)m_loc * kb + (size_t)kb * n_loc)) *
                    sizeof(double) / (1024.0 * 1024.0);
    double comm_bytes = 0.0;
    for (int s = 0; s < nsteps; s++) {
        if (pc > 1 && my_col != steps[s].oc)
            comm_bytes += (double)m_loc * steps[s].kb * sizeof(double);
        if (pr > 1 && my_row != steps[s].orow)
            comm_bytes += (double)steps[s].kb * n_loc * sizeof(double);
    }
    double comm_mb = comm_bytes / (1024.0 * 1024.0);

    /* iter=0 预热 MPI 通道与页表，iter=1 正式计时 */
    for (int iter = 0; iter < 2; iter++) {
        memset(C_loc, 0, sizeof(double) * (size_t)m_loc * n_loc);
        MPI_Barrier(cart_comm);
        double t0 = MPI_Wtime();
        double comp_s = 0.0;

        if (!async) {
            for (int s = 0; s < nsteps; s++) {
                const panel_step_t *st = &steps[s];
                pack_local_panels(st, my_row, my_col, n, pr, pc,
                                  m_loc, kA_loc, n_loc, A_loc, B_loc,
                                  A_panel[0], B_panel[0]);
                if (m_loc > 0)
                    MPI_Bcast(A_panel[0], m_loc * st->kb, MPI_DOUBLE, st->oc, row_comm);
                if (n_loc > 0)
                    MPI_Bcast(B_panel[0], st->kb * n_loc, MPI_DOUBLE, st->orow, col_comm);

                double tc0 = MPI_Wtime();
                if (m_loc > 0 && n_loc > 0)
                    gemm_v4_omp_accumulate(m_loc, n_loc, st->kb,
                                           A_panel[0], st->kb, B_panel[0], n_loc,
                                           C_loc, n_loc);
                comp_s += MPI_Wtime() - tc0;
            }
        } else {
            MPI_Request reqs[2][2] = {{MPI_REQUEST_NULL, MPI_REQUEST_NULL},
                                      {MPI_REQUEST_NULL, MPI_REQUEST_NULL}};
            if (nsteps > 0) {
                const panel_step_t *st0 = &steps[0];
                pack_local_panels(st0, my_row, my_col, n, pr, pc,
                                  m_loc, kA_loc, n_loc, A_loc, B_loc,
                                  A_panel[0], B_panel[0]);
                if (m_loc > 0)
                    MPI_Ibcast(A_panel[0], m_loc * st0->kb, MPI_DOUBLE,
                               st0->oc, row_comm, &reqs[0][0]);
                if (n_loc > 0)
                    MPI_Ibcast(B_panel[0], st0->kb * n_loc, MPI_DOUBLE,
                               st0->orow, col_comm, &reqs[0][1]);
            }
            for (int s = 0; s < nsteps; s++) {
                int cur_b = s & 1, nxt_b = (s + 1) & 1;
                if (s + 1 < nsteps) {
                    const panel_step_t *nxt = &steps[s + 1];
                    pack_local_panels(nxt, my_row, my_col, n, pr, pc,
                                      m_loc, kA_loc, n_loc, A_loc, B_loc,
                                      A_panel[nxt_b], B_panel[nxt_b]);
                    if (m_loc > 0)
                        MPI_Ibcast(A_panel[nxt_b], m_loc * nxt->kb, MPI_DOUBLE,
                                   nxt->oc, row_comm, &reqs[nxt_b][0]);
                    if (n_loc > 0)
                        MPI_Ibcast(B_panel[nxt_b], nxt->kb * n_loc, MPI_DOUBLE,
                                   nxt->orow, col_comm, &reqs[nxt_b][1]);
                }
                MPI_Waitall(2, reqs[cur_b], MPI_STATUSES_IGNORE);

                double tc0 = MPI_Wtime();
                const panel_step_t *st = &steps[s];
                if (m_loc > 0 && n_loc > 0)
                    gemm_v4_omp_accumulate(m_loc, n_loc, st->kb,
                                           A_panel[cur_b], st->kb,
                                           B_panel[cur_b], n_loc,
                                           C_loc, n_loc);
                comp_s += MPI_Wtime() - tc0;
            }
        }

        MPI_Barrier(cart_comm);
        double total_s = MPI_Wtime() - t0;

        double comp_max, mem_max, comm_max;
        MPI_Reduce(&comp_s,  &comp_max, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
        MPI_Reduce(&mem_mb,  &mem_max,  1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
        MPI_Reduce(&comm_mb, &comm_max, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);

        if (iter == 1) {
            /* 计时结束后在 n <= 4096 时收集 C_loc 与 OpenBLAS 校验精度 */
            double err = -1.0;
            if (n <= 4096) {
                if (rank != 0) {
                    int meta[4] = {r0, m_loc, c0, n_loc};
                    MPI_Send(meta, 4, MPI_INT, 0, 100, cart_comm);
                    if (m_loc > 0 && n_loc > 0)
                        MPI_Send(C_loc, m_loc * n_loc, MPI_DOUBLE, 0, 101, cart_comm);
                } else {
                    double *A = malloc(sizeof(double) * (size_t)n * n);
                    double *B = malloc(sizeof(double) * (size_t)n * n);
                    double *C = malloc(sizeof(double) * (size_t)n * n);
                    double *R = malloc(sizeof(double) * (size_t)n * n);
                    for (int i = 0; i < n; i++)
                        for (int j = 0; j < n; j++) {
                            A[(size_t)i * n + j] = elem_val(i, j, 0x12345678ULL);
                            B[(size_t)i * n + j] = elem_val(i, j, 0x87654321ULL);
                        }
                    for (int i = 0; i < m_loc; i++)
                        memcpy(C + (size_t)(r0 + i) * n + c0,
                               C_loc + (size_t)i * n_loc,
                               sizeof(double) * n_loc);
                    for (int p = 1; p < world_size; p++) {
                        int meta[4];
                        MPI_Recv(meta, 4, MPI_INT, p, 100, cart_comm, MPI_STATUS_IGNORE);
                        int pr0 = meta[0], pm = meta[1], pc0 = meta[2], pn = meta[3];
                        if (pm > 0 && pn > 0) {
                            double *buf = malloc(sizeof(double) * (size_t)pm * pn);
                            MPI_Recv(buf, pm * pn, MPI_DOUBLE, p, 101, cart_comm, MPI_STATUS_IGNORE);
                            for (int i = 0; i < pm; i++)
                                memcpy(C + (size_t)(pr0 + i) * n + pc0,
                                       buf + (size_t)i * pn,
                                       sizeof(double) * pn);
                            free(buf);
                        }
                    }
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                                1.0, A, n, B, n, 0.0, R, n);
                    double diff = 0.0, ref = 0.0;
                    for (size_t i = 0; i < (size_t)n * n; i++) {
                        diff = fmax(diff, fabs(C[i] - R[i]));
                        ref  = fmax(ref,  fabs(R[i]));
                    }
                    err = ref > 0 ? diff / ref : diff;
                    free(A); free(B); free(C); free(R);
                }
            }

            if (rank == 0) {
                printf("%s,%d,%dx%d,%d,%d,%.4f,%.4f,%.4f,%.3f,%.2f,%.2f,%.2e\n",
                       async ? "summa_async" : "summa_sync",
                       n, pr, pc, omp_get_max_threads(), kb,
                       total_s, total_s - comp_max, comp_max,
                       2.0 * n * n * (double)n / total_s * 1e-9,
                       mem_max, comm_max, err);
                fflush(stdout);
            }
        }
    }

    free(steps);
    for (int b = 0; b < nbuf; b++) {
        free(A_panel[b]);
        free(B_panel[b]);
    }
    free(A_loc); free(B_loc); free(C_loc);
    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&col_comm);
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}
