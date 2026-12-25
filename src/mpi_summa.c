/*
 * mpi_summa.c - 二维划分分布式矩阵乘法 SUMMA (MPI + OpenMP + AVX2)
 *
 * 支持 Issue #2 提出的“通信面板构造与 GEMM Packing 融合”消融模式（fuse_mode）：
 *   0 (baseline) : 原版 SUMMA —— 根进程 pack_local_panels -> MPI_Bcast/Ibcast ->
 *                  接收端在 gemm_v4_omp_accumulate 内再次 pack_A & pack_B
 *   1 (fused_b)  : 融合 B 打包 —— 根进程直接按 NR=8 微面板打包 B -> 广播 Bp ->
 *                  所有进程跳过本地 pack_B，仅打包 A 并调用 macro_kernel
 *   2 (fused_ab) : 融合 A+B 打包 —— 根进程直接按 MR=6 打包 A、按 NR=8 打包 B ->
 *                  广播 Ap/Bp -> 所有进程跳过本地 pack_A 与 pack_B，直接进入 macro_kernel
 *
 * 计时边界约定（Issue #1 统一口径）：
 *   - 仅计时分布式 GEMM 本体（前后由 MPI_Barrier 对齐，含 C_loc 清零、面板打包、
 *     MPI 广播/等待与全部本地微内核累加）；
 *   - 不包含进程网格构建、初始矩阵生成与计时后的 OpenBLAS 精度校验。
 *   - 预热 1 次后重复 reps 次，输出中位数与 min-max 波动范围，以及四段耗时分解：
 *     pack_s（通信前面板打包）、wait_s（广播发起+等待）、comp_s（本地计算）、total_s（端到端）。
 *
 * 用法: mpirun -np P ./mpi_summa [n=2048] [kb=256] [async=1] [fuse=0|1|2] [reps=5]
 * 输出: algo,n,grid,threads,kb,reps,median_s,min_s,max_s,pack_s,wait_s,comp_s,gflops_median,mem_mb,comm_mb,max_rel_err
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

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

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

static void prepare_local_panels(const panel_step_t *st,
                                 int my_row, int my_col, int n, int pr, int pc,
                                 int m_loc, int kA_loc, int n_loc,
                                 const double *A_loc, const double *B_loc,
                                 double *A_panel, double *B_panel,
                                 int fuse_a, int fuse_b)
{
    if (my_col == st->oc && m_loc > 0) {
        int loc_c = st->k0 - blk_off(n, pc, st->oc);
        if (fuse_a) {
            gemm_pack_A_panel(m_loc, st->kb, A_loc + loc_c, kA_loc, A_panel);
        } else {
            for (int i = 0; i < m_loc; i++)
                memcpy(A_panel + (size_t)i * st->kb,
                       A_loc + (size_t)i * kA_loc + loc_c,
                       sizeof(double) * st->kb);
        }
    }
    if (my_row == st->orow && n_loc > 0) {
        int loc_r = st->k0 - blk_off(n, pr, st->orow);
        if (fuse_b) {
            gemm_pack_B_panel(st->kb, n_loc, B_loc + (size_t)loc_r * n_loc, n_loc, B_panel);
        } else {
            memcpy(B_panel,
                   B_loc + (size_t)loc_r * n_loc,
                   sizeof(double) * (size_t)st->kb * n_loc);
        }
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int world_size;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    const int n         = argc > 1 ? atoi(argv[1]) : 2048;
    const int kb_req    = argc > 2 ? atoi(argv[2]) : GEMM_KC;
    const int async     = argc > 3 ? atoi(argv[3]) : 1;
    const int fuse_mode = argc > 4 ? atoi(argv[4]) : 0; /* 0=baseline, 1=fused_b, 2=fused_ab */
    const int reps      = argc > 5 ? atoi(argv[5]) : 5;

    const int fuse_a = (fuse_mode == 2);
    const int fuse_b = (fuse_mode >= 1);
    const int kb = (fuse_mode > 0 && kb_req > GEMM_KC) ? GEMM_KC : kb_req;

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
    MPI_Cart_sub(cart_comm, keep_row, &row_comm);
    MPI_Cart_sub(cart_comm, keep_col, &col_comm);

    const int r0     = blk_off(n, pr, my_row);
    const int c0     = blk_off(n, pc, my_col);
    const int m_loc  = blk_len(n, pr, my_row);
    const int n_loc  = blk_len(n, pc, my_col);
    const int kA_loc = n_loc;
    const int kB_loc = m_loc;

    /* 融合打包时面板按 MR=6 / NR=8 向上对齐补零 */
    const int m_send = fuse_a ? gemm_pad(m_loc, GEMM_MR) : m_loc;
    const int n_send = fuse_b ? gemm_pad(n_loc, GEMM_NR) : n_loc;

    double *A_loc = aligned_alloc(64, sizeof(double) * ((size_t)m_loc * kA_loc + 8));
    double *B_loc = aligned_alloc(64, sizeof(double) * ((size_t)kB_loc * n_loc + 8));
    double *C_loc = aligned_alloc(64, sizeof(double) * ((size_t)m_loc * n_loc + 8));

    int nbuf = async ? 2 : 1;
    double *A_panel[2] = {NULL, NULL}, *B_panel[2] = {NULL, NULL};
    for (int b = 0; b < nbuf; b++) {
        A_panel[b] = aligned_alloc(64, sizeof(double) * ((size_t)m_send * kb + 8));
        B_panel[b] = aligned_alloc(64, sizeof(double) * ((size_t)kb * n_send + 8));
    }

    for (int i = 0; i < m_loc; i++)
        for (int j = 0; j < kA_loc; j++)
            A_loc[(size_t)i * kA_loc + j] = elem_val(r0 + i, c0 + j, 0x12345678ULL);
    for (int i = 0; i < kB_loc; i++)
        for (int j = 0; j < n_loc; j++)
            B_loc[(size_t)i * n_loc + j] = elem_val(r0 + i, c0 + j, 0x87654321ULL);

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

    double mem_mb = (double)((size_t)m_loc * kA_loc + (size_t)kB_loc * n_loc +
                             (size_t)m_loc * n_loc +
                             (size_t)nbuf * ((size_t)m_send * kb + (size_t)kb * n_send)) *
                    sizeof(double) / (1024.0 * 1024.0);
    double comm_bytes = 0.0;
    for (int s = 0; s < nsteps; s++) {
        if (pc > 1 && my_col != steps[s].oc)
            comm_bytes += (double)m_send * steps[s].kb * sizeof(double);
        if (pr > 1 && my_row != steps[s].orow)
            comm_bytes += (double)steps[s].kb * n_send * sizeof(double);
    }
    double comm_mb = comm_bytes / (1024.0 * 1024.0);

    double *tot_arr  = malloc(sizeof(double) * reps);
    double *pack_arr = malloc(sizeof(double) * reps);
    double *wait_arr = malloc(sizeof(double) * reps);
    double *comp_arr = malloc(sizeof(double) * reps);

    /* iter == 0 为预热，iter == 1..reps 为正式计时 */
    for (int iter = 0; iter <= reps; iter++) {
        MPI_Barrier(cart_comm);
        double t0 = MPI_Wtime();
        memset(C_loc, 0, sizeof(double) * (size_t)m_loc * n_loc);

        double pack_s = 0.0, wait_s = 0.0, comp_s = 0.0;

        if (!async) {
            for (int s = 0; s < nsteps; s++) {
                const panel_step_t *st = &steps[s];
                double tp0 = MPI_Wtime();
                prepare_local_panels(st, my_row, my_col, n, pr, pc,
                                     m_loc, kA_loc, n_loc, A_loc, B_loc,
                                     A_panel[0], B_panel[0], fuse_a, fuse_b);
                double tp1 = MPI_Wtime();
                pack_s += tp1 - tp0;

                if (m_send > 0)
                    MPI_Bcast(A_panel[0], m_send * st->kb, MPI_DOUBLE, st->oc, row_comm);
                if (n_send > 0)
                    MPI_Bcast(B_panel[0], st->kb * n_send, MPI_DOUBLE, st->orow, col_comm);
                double tw1 = MPI_Wtime();
                wait_s += tw1 - tp1;

                if (m_loc > 0 && n_loc > 0)
                    gemm_v4_omp_accumulate_fused(m_loc, n_loc, st->kb,
                                                 A_panel[0], st->kb, B_panel[0], n_loc,
                                                 C_loc, n_loc, fuse_a, fuse_b);
                comp_s += MPI_Wtime() - tw1;
            }
        } else {
            MPI_Request reqs[2][2] = {{MPI_REQUEST_NULL, MPI_REQUEST_NULL},
                                      {MPI_REQUEST_NULL, MPI_REQUEST_NULL}};
            if (nsteps > 0) {
                const panel_step_t *st0 = &steps[0];
                double tp0 = MPI_Wtime();
                prepare_local_panels(st0, my_row, my_col, n, pr, pc,
                                     m_loc, kA_loc, n_loc, A_loc, B_loc,
                                     A_panel[0], B_panel[0], fuse_a, fuse_b);
                double tp1 = MPI_Wtime();
                pack_s += tp1 - tp0;
                if (m_send > 0)
                    MPI_Ibcast(A_panel[0], m_send * st0->kb, MPI_DOUBLE,
                               st0->oc, row_comm, &reqs[0][0]);
                if (n_send > 0)
                    MPI_Ibcast(B_panel[0], st0->kb * n_send, MPI_DOUBLE,
                               st0->orow, col_comm, &reqs[0][1]);
                wait_s += MPI_Wtime() - tp1;
            }
            for (int s = 0; s < nsteps; s++) {
                int cur_b = s & 1, nxt_b = (s + 1) & 1;
                if (s + 1 < nsteps) {
                    const panel_step_t *nxt = &steps[s + 1];
                    double tp0 = MPI_Wtime();
                    prepare_local_panels(nxt, my_row, my_col, n, pr, pc,
                                         m_loc, kA_loc, n_loc, A_loc, B_loc,
                                         A_panel[nxt_b], B_panel[nxt_b], fuse_a, fuse_b);
                    double tp1 = MPI_Wtime();
                    pack_s += tp1 - tp0;
                    if (m_send > 0)
                        MPI_Ibcast(A_panel[nxt_b], m_send * nxt->kb, MPI_DOUBLE,
                                   nxt->oc, row_comm, &reqs[nxt_b][0]);
                    if (n_send > 0)
                        MPI_Ibcast(B_panel[nxt_b], nxt->kb * n_send, MPI_DOUBLE,
                                   nxt->orow, col_comm, &reqs[nxt_b][1]);
                    wait_s += MPI_Wtime() - tp1;
                }
                double tw0 = MPI_Wtime();
                MPI_Waitall(2, reqs[cur_b], MPI_STATUSES_IGNORE);
                double tw1 = MPI_Wtime();
                wait_s += tw1 - tw0;

                const panel_step_t *st = &steps[s];
                if (m_loc > 0 && n_loc > 0)
                    gemm_v4_omp_accumulate_fused(m_loc, n_loc, st->kb,
                                                 A_panel[cur_b], st->kb,
                                                 B_panel[cur_b], n_loc,
                                                 C_loc, n_loc, fuse_a, fuse_b);
                comp_s += MPI_Wtime() - tw1;
            }
        }

        MPI_Barrier(cart_comm);
        double total_s = MPI_Wtime() - t0;

        double pack_max, wait_max, comp_max, tot_max;
        MPI_Reduce(&pack_s,  &pack_max, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
        MPI_Reduce(&wait_s,  &wait_max, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
        MPI_Reduce(&comp_s,  &comp_max, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
        MPI_Reduce(&total_s, &tot_max,  1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);

        if (rank == 0 && iter >= 1) {
            tot_arr[iter - 1]  = tot_max;
            pack_arr[iter - 1] = pack_max;
            wait_arr[iter - 1] = wait_max;
            comp_arr[iter - 1] = comp_max;
        }
    }

    double mem_max, comm_max;
    MPI_Reduce(&mem_mb,  &mem_max,  1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
    MPI_Reduce(&comm_mb, &comm_max, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);

    /* 计时结束后校验精度（n <= 4096） */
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
        qsort(tot_arr,  reps, sizeof(double), cmp_double);
        qsort(pack_arr, reps, sizeof(double), cmp_double);
        qsort(wait_arr, reps, sizeof(double), cmp_double);
        qsort(comp_arr, reps, sizeof(double), cmp_double);
        double med  = tot_arr[reps / 2];
        double tmin = tot_arr[0], tmax = tot_arr[reps - 1];
        const char *tag = "summa_sync";
        if (async && fuse_mode == 0) tag = "summa_async";
        else if (async && fuse_mode == 1) tag = "summa_fused_b";
        else if (async && fuse_mode == 2) tag = "summa_fused_ab";
        else if (!async && fuse_mode == 1) tag = "summa_sync_fused_b";
        else if (!async && fuse_mode == 2) tag = "summa_sync_fused_ab";

        printf("%s,%d,%dx%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.3f,%.2f,%.2f,%.2e\n",
               tag, n, pr, pc, omp_get_max_threads(), kb, reps,
               med, tmin, tmax,
               pack_arr[reps / 2], wait_arr[reps / 2], comp_arr[reps / 2],
               2.0 * n * n * (double)n / med * 1e-9,
               mem_max, comm_max, err);
        fflush(stdout);
    }

    free(tot_arr); free(pack_arr); free(wait_arr); free(comp_arr);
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
