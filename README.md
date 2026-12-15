# gemm-opt：从三重循环到 AVX2 微内核、Hierarchical Roofline 与 2D SUMMA

从最朴素的三重循环出发，依次引入 **访存顺序重排 → Cache 分块 → 数据打包（Packing）+ 6×8 AVX2/FMA 寄存器微内核 → OpenMP 多线程 → 1D MPI → 2D SUMMA + `MPI_Ibcast` 双缓冲通信计算重叠**，并配合实测多级存储带宽构建 **Hierarchical Roofline 模型** 定量解释每一步的硬件瓶颈。

在一台 2 核 Haswell 虚拟机上，双精度矩阵乘法（DGEMM）从 **0.49 GFLOPS 提升至 48.0–55.0 GFLOPS（约 97–112 倍）**，达到 OpenBLAS 的 **76%–87%**、理论浮点峰值的 **65%–75%**。所有版本均与 OpenBLAS 校验精度（包含非对齐质数尺寸边界测试）。

![performance](results/gflops.png)

## 单机各版本实测一览

测试平台：Intel Xeon @ 2.30GHz（Haswell，AVX2 + FMA），2 核，L1d 32KB / L2 256KB / L3 45MB，GCC 13.3 `-O3 -march=native`。

| 版本 | 关键技术 | n=1024 GFLOPS | n=2048 GFLOPS | n=4096 GFLOPS | 相对 v0 加速 (n=1024) |
|---|---|---:|---:|---:|---:|
| `v0_naive` | 三重循环 `i-j-k` | 0.49 | – | – | 1× |
| `v1_reorder` | 循环重排 `i-k-j`（连续访存 + 自动向量化） | 4.70 | 2.65 | – | 9.5× |
| `v2_blocked` | 三维 Cache 分块 | 7.93 | 7.68 | 7.12 | 16× |
| `v3_simd` | Packing + 6×8 AVX2/FMA 寄存器微内核（单核） | 23.3 | 22.8 | 23.8 | 47× |
| `v4_omp` | `v3` + OpenMP（2 线程） | 44.7 | 46.1 | 48.0 | **91×** |
| `summa_async` | 2D SUMMA + `MPI_Ibcast` 双缓冲（2×1 网格） | – | – | **55.0** | – |
| `openblas` | 参考基线：OpenBLAS 0.3（2 线程） | 59.2 | 61.0 | 63.1 | 120× |

理论双精度峰值：$2.3\text{ GHz} \times 2\text{ FMA} \times 4\text{ double} \times 2\text{ flop} = \mathbf{36.8\text{ GFLOPS/核}}$，双核 **73.6 GFLOPS**。

---

## Hierarchical Roofline 模型分析

为了定量回答“每一步到底卡在内存带宽、L1 读写端口还是 FMA 计算单元”，`src/roofline_bench.c` 实测了当前机器在各存储层级下的持续带宽（`results/roofline_bw.csv`）：

| 存储层级 | 工作集大小（每核） | 单核实测带宽 (GB/s) | 双核实测带宽 (GB/s) |
|---|---:|---:|---:|
| L1d 顺序读 | 16 KiB | 81.9 | 171.9 |
| L2 顺序读 | 128 KiB | 84.0 | 164.0 |
| L3 顺序读 | 16 MiB | 22.3 | 40.9 |
| DRAM 顺序读 | 128 MiB | 12.2 | 23.7 |
| **DRAM STREAM Triad** | 384 MiB（总计） | **11.9** | **23.0** |

由此得到单核 DRAM Roofline 拐点（Ridge Point）为 $36.8 / 11.9 = \mathbf{3.09\text{ FLOP/Byte}}$。结合各版本的真实访存流量绘制分层 Roofline 图：

![roofline](results/roofline.png)

从图上可以清晰看到五次跃迁背后的硬件机理：

1. **`v0_naive`（`AI_DRAM ≈ 0.028 FLOP/B`，0.49 GFLOPS）**：内层循环 `B[k*n + j]` 每次跨一整行（$\ge 8\text{ KiB}$），每拉取一条 64B Cache Line 只用其中 8B（浪费 7/8 带宽）并伴随严重 TLB miss，同时编译器无法向量化，落在左下角深访存受限区。
2. **`v1_reorder`（`AI_DRAM = 0.25 FLOP/B`，n=2048 时 2.65 GFLOPS）**：改为 `i-k-j` 后，`C[i, :]`（16 KiB）常驻 L1d，但外层每换一个 `i` 都要把整张 `B` 从主存流式重读一遍（总主存流量 $8n^3$ 字节，算术强度 $2n^3 / 8n^3 = 0.25\text{ FLOP/B}$）。单核 DRAM Roofline 在该处的理论上限是 $11.9 \times 0.25 = 2.98\text{ GFLOPS}$，实测 **2.65 GFLOPS（达带宽上限的 89%）**——刚好贴在绿色 DRAM 斜线上，这正是 `v1` 随 $n$ 增大不断掉速的原因。
3. **`v2_blocked`（为什么曲线变平了，却卡在 ~7.5 GFLOPS？）**：
   - 分块后子块在 Cache 内复用，主存算术强度右移到 **`AI_DRAM ≈ 8.9 FLOP/B`**（越过了 `3.09` 的 DRAM 拐点），因此彻底摆脱了主存带宽限制，$n$ 从 1024 到 4096 性能曲线完全变平；
   - **但为什么到不了 36.8 GFLOPS？** 看图中棕色虚线箭头指向左端的棕色方块：内层循环 `c[j] += a * b[j]` 每做 2 FLOP，都要在 L1d 上做 **1 次读 `b` + 1 次读 `c` + 1 次写 `c` = 24 Bytes**（`AI_L1 = 2/24 = 0.083 FLOP/B`）。按单核 L1 带宽上限估算 $81.9 \times 0.0833 = 6.83\text{ GFLOPS}$，实测 **7.12–7.98 GFLOPS**——正好撞上了 **L1 Load/Store 带宽天花板**！
4. **`v3_simd`（`AI_L1 = 0.86`、`AI_DRAM = 29.2 FLOP/B`，23.8 GFLOPS）**：
   - **6×8 寄存器分块微内核**：用 12 个 `ymm` 寄存器把 `C` 的 $6\times 8$ 小块钉在寄存器里累加完整个 `KC=256`，K 循环期间对 `C` **零访存**。每轮从 L1/L2 读 $6+8=14$ 个 `double`（112 B）完成 $6\times 8\times 2 = 96$ FLOP，**L1 算术强度暴涨 10.3 倍**，一举越过 L1 拐点（`0.45 FLOP/B`）进入计算受限区；
   - **12 个独立累加器掩盖流水线延迟**：Haswell FMA 延迟 5 周期、吞吐 2 条/周期，根据 Little 定律至少需要 $5\times 2 = 10$ 条独立 FMA 才能填满流水线，12 个寄存器恰好满足且总用量 $12+2+1=15 \le 16$ 不溢出；
   - **Packing**：把离散子块重排为微内核顺序读取的连续内存，消除 TLB miss 与跨步预取失效。单核达理论峰值的 **65%–75%**。
5. **`v4_omp`（48.0 GFLOPS）**：在 `ic` 行块维度做 OpenMP 并行，各线程写 `C` 的不相交行块、无锁无竞争，共享 `Bp` 协作打包、私有 `Ap` 独立打包，双核加速比 **~2.0×**。

---

## 分布式并行：从 1D 行划分到 2D SUMMA + 异步双缓冲

### 1D 行划分（`src/mpi_gemm.c`）及其扩展性瓶颈
`MPI_Scatterv` 按行切分 `A`，`MPI_Bcast` 广播**整张** `B`，各进程算完后 `MPI_Gatherv` 回收 `C`。实现简单，但每个进程都必须存完整的 `B`：
- **单进程内存 $\Theta(n^2)$**：哪怕开 64 个进程，每个进程仍至少占一整张 `B`（$n=4096$ 时为 128 MiB 下限）；
- **单进程通信量 $\Theta(n^2)$**：无法随进程数 $P$ 增加而缩减。

### 2D SUMMA 算法 + `MPI_Ibcast` 通信计算重叠（`src/mpi_summa.c`）
采用 ScaLAPACK `pdgemm` 同款的 **二维笛卡尔网格 SUMMA 算法**（van de Geijn & Watts, 1997）：
- 用 `MPI_Dims_create` + `MPI_Cart_create` 将 $P$ 个进程排成 $p_r \times p_c$ 网格，并用 `MPI_Cart_sub` 拆出**行通信子 `row_comm`** 与**列通信子 `col_comm`**；
- 每个进程只持有局部子块 $A_{\text{loc}}, B_{\text{loc}}, C_{\text{loc}}$（大小均为 $\frac{n}{p_r}\times\frac{n}{p_c}$）以及宽度为 $k_b=256$ 的面板缓冲：
  - **单进程内存降至 $\Theta(n^2 / P)$**；
  - **单进程通信量降至 $\Theta(n^2 / \sqrt{P})$**；
- **任意网格与任意矩阵尺寸支持**：沿 K 轴自动在进程列边界与进程行边界处切分面板，原生支持非方阵网格（如 $2\times 1$）与不可整除的质数尺寸（如 $n=517$）；
- **`MPI_Ibcast` 双缓冲流水线（`async=1`）**：计算第 $s$ 步面板 $C_{\text{loc}} \mathrel{+}= A_{\text{panel}}[s\bmod 2] \cdot B_{\text{panel}}[s\bmod 2]$ 的同时，后台用非阻塞 `MPI_Ibcast` 预取第 $s+1$ 步面板，隐藏广播与同步开销。

![summa_vs_1d](results/summa_vs_1d.png)

$n=4096, k_b=256$ 实测对比（`results/mpi.csv`、`results/summa.csv`）：

| 算法与配置 | 网格 | 总时间 (s) | 通信/同步开销 (s) | 计算 (s) | GFLOPS | 单进程内存 (MiB) | 与 OpenBLAS 相对误差 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1D MPI (`2P × 1T`) | `2` (1D) | 3.071 | 0.090 | 2.982 | 44.7 | $\ge 256$ | `0.00e+00` |
| 2D SUMMA (`1P × 2T`) | `1×1` | 2.498 | 0.067 | 2.432 | 55.0 | 400 | `0.00e+00` |
| 2D SUMMA Sync (`MPI_Bcast`) | `2×1` | 2.660 | 0.090 | 2.570 | 51.7 | **204** | `0.00e+00` |
| **2D SUMMA Async (`MPI_Ibcast`)** | **`2×1`** | **2.497** | **0.052 (-43%)** | **2.446** | **55.0** | **216** | `0.00e+00` |
| 2D SUMMA Sync (`MPI_Bcast`) | `2×2` | 2.609 | 0.114 | 2.495 | 52.7 | **104** | `0.00e+00` |
| **2D SUMMA Async (`MPI_Ibcast`)** | **`2×2`** | **2.576** | **0.065 (-43%)** | **2.511** | **53.4** | **112** | `0.00e+00` |

几个值得注意的实测现象：
- **内存严格按 $1/P$ 缩减**：从 `1×1` 的 400 MiB → `2×1` 的 204 MiB → `2×2` 的 **104 MiB**（已经低于单张 `B` 矩阵的 128 MiB 下限）；
- **`MPI_Ibcast` 双缓冲显著隐藏通信开销**：在 `2×1` 和 `2×2` 网格上，非计算开销均降低了 **43%**（`90ms → 52ms`、`114ms → 65ms`），`2×1` 异步版追平了单进程双线程的 **55.0 GFLOPS**（达 OpenBLAS 的 **87%**）；
- **为什么 SUMMA 反而比单机 `v4_omp`（48.0 GFLOPS）还快？** 因为 SUMMA 外层先把 $k_b=256$ 面板拷入连续紧凑的 `A_panel` / `B_panel`（仅 8 MiB），再送入 `gemm_v4_omp_accumulate`，大幅减少了原大矩阵跨行读取时的 TLB miss 与 Cache 冲突。

---

## 正确性校验

所有单机与分布式版本均以 OpenBLAS `cblas_dgemm` 为基准，采用范数相对误差 $\max|C-R| / \max|R|$ 校验（逐元素相对误差在真值接近 0 的元素上会被浮点舍入放大而产生假阳性）。

`make test` 自动测试：
1. 单机全部版本在 `n = 1, 7, 33, 100, 257`（均非 6 或 8 的倍数）下的边界拼块精度；
2. 2D SUMMA 同步/异步模式在 `1×1`、`2×1`、`2×2` 进程网格、质数尺寸 `n = 517, kb = 64` 下的精度；
全部 36 项测试均通过，误差 $< 10^{-15}$。

## 快速复现

```bash
sudo apt-get install libopenmpi-dev openmpi-bin libopenblas-dev
pip install matplotlib numpy

make                                                    # 编译 bench / mpi_gemm / mpi_summa / roofline_bench
make test                                               # 36 项非对齐边界尺寸 + 多网格 SUMMA 正确性测试
./bench 512 1024 2048 4096                              # 单机各版本对比
./roofline_bench                                        # 多级缓存与 STREAM Triad 带宽实测
mpirun -np 2 -x OMP_NUM_THREADS=1 ./mpi_gemm 4096       # 1D 行划分 MPI
mpirun -np 4 -x OMP_NUM_THREADS=1 ./mpi_summa 4096 256 1  # 2D SUMMA (2x2 网格 + MPI_Ibcast 双缓冲)
./scripts/run_all.sh                                    # 一键跑完全部实验并重新生成 results/*.png
```

## 目录结构

```
include/gemm.h          统一接口（含 C = A*B 与 C += A*B 累加接口）
src/gemm_basic.c        v0 朴素 / v1 循环重排 / v2 Cache 分块
src/gemm_packed.c       v3 Packing + 6×8 AVX2/FMA 微内核 / v4 OpenMP
src/roofline_bench.c    L1 / L2 / L3 顺序读与 DRAM STREAM Triad 带宽基准
src/mpi_gemm.c          1D 行划分 MPI + OpenMP
src/mpi_summa.c         2D 笛卡尔网格 SUMMA + MPI_Ibcast 双缓冲重叠
src/bench.c             单机正确性校验与计时驱动
scripts/run_all.sh      一键复现全部实验
scripts/plot.py         生成性能曲线、加速比、Hierarchical Roofline、1D vs 2D SUMMA 图
results/                实测 CSV 数据与 PNG 图表
```

## 后续可继续深入的方向

- **冲击 OpenBLAS 剩下的 ~13%**：在 `kernel_6x8` 中加入 `_mm_prefetch` 软件预取下一块 `A`/`B` 与 `C`、K 循环 4 路展开并用内联汇编固定寄存器分配，消除编译器指令调度抖动。
- **多机集群实测强/弱扩展性**：在多节点 InfiniBand 网络上测试 $P = 4, 16, 64$ 时 `MPI_Ibcast` 双缓冲与面板宽度 $k_b$ 对跨节点通信隐藏的效果。
- **AVX-512 / CUDA 移植**：在 AVX-512（32 个 `zmm` 寄存器）上扩展为 $14\times 16$ 微内核；在 GPU 上用 Shared Memory 双缓冲 + Warp Tile 实现高性能 SGEMM/DGEMM。

## 参考资料

- K. Goto, R. van de Geijn. *Anatomy of High-Performance Matrix Multiplication*. ACM TOMS, 2008.
- F. Van Zee, R. van de Geijn. *BLIS: A Framework for Rapidly Instantiating BLAS Functionality*. ACM TOMS, 2015.
- S. Williams, A. Waterman, D. Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. CACM, 2009.
- R. van de Geijn, J. Watts. *SUMMA: Scalable Universal Matrix Multiplication Algorithm*. Concurrency: Practice and Experience, 1997.
