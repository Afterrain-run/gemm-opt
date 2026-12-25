# gemm-opt：从三重循环到 AVX2 微内核、Hierarchical Roofline 与 2D SUMMA

从最朴素的三重循环出发，依次引入 **访存顺序重排 → Cache 分块 → 数据打包（Packing）+ 6×8 AVX2/FMA 寄存器微内核 → OpenMP 多线程 → 1D MPI → 2D SUMMA（含 `MPI_Ibcast` 双缓冲与 Packing-Broadcast 融合）**，并配合实测多级存储带宽构建 **Hierarchical Roofline 模型** 定量分析硬件瓶颈。

在一台 2 核 Haswell 虚拟机上，严格同尺寸实测：
- **`n = 1536`（非 2 的幂次公平基线）**：`v0_naive` 27.54s（0.26 GFLOPS）→ `v4_omp` 0.137s（53.1 GFLOPS），**同尺寸实测提速 202×**（达 OpenBLAS 70.0 GFLOPS 的 76%）；
- **`n = 2048`（含 2D SUMMA 同尺寸对照）**：`v0_naive` 107.02s（0.16 GFLOPS，受 2 的幂次跨步组相联冲突缺失影响）→ `v4_omp` / `summa_fused_b` 0.317s（54.1 GFLOPS），**同尺寸实测提速 337×**；
- **`n = 4096`**：`v4_omp` 55.5 GFLOPS、`summa_fused_ab`（`2×1` 网格）55.6 GFLOPS，达 OpenBLAS（69.2 GFLOPS）的 **80.4%**、理论双核峰值（73.6 GFLOPS）的 **75.6%**。

![performance](results/gflops.png)

## 实验口径与计时边界（Response to Issue #1）

为保证不同版本之间严格可比，所有基准统一以下口径：
- **单机 `bench`**：仅计时 GEMM 内核本身（含内部 `C` 清零与全部计算），不包含矩阵分配、随机初始化和 OpenBLAS 精度校验。每个尺寸先预热 1 次，再按耗时自适应重复 `reps = 1..7` 次，报告**中位数（median）及 min–max 波动范围**（原始数据见 `results/bench.csv`）。
- **分布式 `mpi_summa`**：计时区间由前后 `MPI_Barrier` 对齐，包含 `C_loc` 清零、根进程面板打包（`pack_s`）、`MPI_Bcast/Ibcast` 与 `MPI_Waitall`（`wait_s`）以及全部本地微内核累加（`comp_s`）；不包含进程网格构建、初始局部矩阵生成和计时后的精度收集校验。预热 1 次后重复 `3..5` 次报告中位数与 min–max（原始数据见 `results/summa.csv`）。
- **同尺寸加速比**：所有加速比均严格取**同一矩阵规模 `n`** 下 `median_s(v0) / median_s(v)` 计算，不做跨尺寸吞吐量相除。

## 严格同尺寸实测一览

测试平台：Intel Xeon @ 2.30GHz（Haswell，AVX2 + FMA），2 核，L1d 32KB / L2 256KB / L3 45MB，GCC 13.3 `-O3 -march=native`。

| 版本 | 关键技术 | `n=1024` 中位数 GFLOPS (同尺寸加速) | `n=1536` 中位数 GFLOPS (同尺寸加速) | `n=2048` 中位数 GFLOPS (同尺寸加速) | `n=4096` 中位数 GFLOPS |
|---|---|---:|---:|---:|---:|
| `v0_naive` | 三重循环 `i-j-k` | 0.66 (1.0×) | 0.26 (1.0×) | 0.16 (1.0×) | – |
| `v1_reorder` | 循环重排 `i-k-j` | 5.44 (8.2×) | 5.52 (21.0×) | 3.98 (24.8×) | – |
| `v2_blocked` | 三维 Cache 分块 | 8.59 (13.0×) | 9.04 (34.3×) | 9.00 (56.1×) | 8.24 |
| `v3_simd` | Packing + 6×8 AVX2/FMA（单核） | 25.87 (39.2×) | 25.98 (98.7×) | 27.43 (170.8×) | 28.13 |
| `v4_omp` | `v3` + OpenMP（2 线程） | 29.53* (44.8×) | **53.07 (201.6×)** | **54.13 (337.2×)** | **55.50** |
| `summa_fused_b` | 2D SUMMA + 融合 B 打包（`2×1`） | 53.76 (81.6×) | – | **54.10 (337.0×)** | 54.87 |
| `summa_fused_ab` | 2D SUMMA + 融合 A+B 打包（`2×1`） | **54.11 (82.1×)** | – | 52.50 (327.0×) | **55.61** |
| `openblas` | 参考基线：OpenBLAS 0.3（2 线程） | 33.45* (50.8×) | 70.04 (266.1×) | 70.51 (439.2×) | 69.18 |

> *注：在 `n=1024` 短耗时区间（<70ms），云虚拟机 vCPU 调度抖动导致该轮 `v4_omp` 与 `openblas` 出现明显波动（`v4_omp` min–max 为 `0.061s–0.104s`，而 `summa_fused_ab` 稳定在 `0.038s–0.041s`）；到 `n ≥ 1536` 时所有多核版本均稳定达到 `53–55.6 GFLOPS`（详细 min/max 见 `results/bench.csv`）。*

![speedup](results/speedup.png)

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

由此得到单核 DRAM Roofline 拐点（Ridge Point）为 $36.8 / 11.9 = \mathbf{3.09\text{ FLOP/Byte}}$：

![roofline](results/roofline.png)

1. **`v0_naive`**：按列访问 `B[k*n + j]` 导致每条 64B Cache Line 只用 8B；在 `n=2048`（行跨度 16 KiB）时还会触发严重的 8-way 组相联冲突缺失，性能骤降至 `0.16 GFLOPS`。
2. **`v1_reorder`**：`i-k-j` 连续访存让主存算术强度提升至 `0.25 FLOP/B`，但大矩阵下每换一行 `i` 仍要重读整张 `B`，贴在 DRAM 带宽斜线上随 `n` 增大掉速。
3. **`v2_blocked`**：三维分块将主存算术强度推到 `8.9 FLOP/B`（越过 DRAM 拐点，大矩阵不再掉速），但内层每做 2 FLOP 仍要在 L1 读写 24 字节（`AI_L1 = 0.083 FLOP/B`），正好卡在实测 L1 带宽上限（`81.9 × 0.083 = 6.8–9.0 GFLOPS`）。
4. **`v3_simd` / `v4_omp`**：6×8 寄存器微内核把 `C` 块钉在 12 个 `ymm` 寄存器中累加完整个 `KC=256`，将 L1 算术强度放大 10.3 倍进入计算受限区；OpenMP 双核并行达 `53–55.5 GFLOPS`。

---

## 2D SUMMA 与 Packing-Broadcast 融合消融实验（Response to Issue #2）

### 为什么融合通信面板构造与 GEMM Packing？
在原版 `mpi_summa.c` 中存在两次重复的内存布局整理：
1. 广播前，根进程用 `memcpy` 将局部块拷入连续通信面板；
2. 广播后，每个接收进程在 `gemm_v4_omp_accumulate` 中又把刚收到的面板重新 `pack_A`（`MR=6`）和 `pack_B`（`NR=8`）一遍。

在 `include/gemm.h` / `src/gemm_packed.c` 中新增了独立打包入口（`gemm_pack_A_panel`、`gemm_pack_B_panel`）与直接消费预打包缓冲的 `gemm_v4_omp_accumulate_fused`（当 `kb ≤ KC = 256` 时，预打包缓冲可直接按 `Ap + ic * kb` / `Bp + jc * kb` 喂给 `macro_kernel`，接收端零重复打包）。

![summa_vs_1d](results/summa_vs_1d.png)

### 消融实验结果（`n = 4096, kb = 256, async = 1, reps = 3`，中位数）

| 网格 | 模式 | 端到端中位数 (s) | 波动范围 min–max (s) | Root Packing (s) | MPI Ibcast+Wait (s) | Local Compute (s) | 中位数 GFLOPS | 相对 Base | 单进程通信量 (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2×1` | `summa_async` (Base) | 2.5545 | 2.493–2.822 | 0.0324 | 0.0365 | 2.4949 | 53.80 | 1.00× | 64.00 |
| `2×1` | `summa_fused_b` | 2.5048 | 2.470–2.564 | 0.0402 | **0.0279** | 2.4342 | 54.87 | +2.0% | 64.00 |
| `2×1` | **`summa_fused_ab`** | **2.4715** | **2.469–2.477** | 0.0372 | 0.0433 | **2.4099** | **55.61** | **+3.4%** | 64.02 |
| `2×2` | `summa_async` (Base) | 2.8300 | 2.807–2.853 | 0.0348 | 0.1192 | 2.7472 | 48.57 | 1.00× | 64.00 |
| `2×2` | `summa_fused_b` | 2.5830 | 2.576–2.601 | 0.0383 | **0.0517** | 2.5030 | 53.21 | +9.6% | 64.00 |
| `2×2` | **`summa_fused_ab`** | **2.5710** | **2.549–2.594** | 0.0371 | 0.0792 | **2.4901** | **53.46** | **+10.1%** | 64.06 |

**消融结论与 Trade-off 分析**：
1. **收益明确，且在多进程网格（`2×2`）更显著**：融合后跳过接收端重复打包并省去临时 `Bp_scratch` / `Ap_scratch` 缓冲，降低了共享 L3/内存带宽争用，`2×1` 端到端提速 **+3.4%**（且抖动大幅收窄），`2×2` 端到端提速 **+10.1%**（`48.57 → 53.46 GFLOPS`），其中 `MPI Wait` 耗时最高下降 56%。
2. **根进程打包开销**：`pack_s` 确实小幅上升约 `3–8 ms`（非连续跨行按 `MR/NR` 打包略慢于纯 `memcpy`），但远小于接收端省下的 `85–257 ms` 本地计算与等待时间。
3. **边界 Padding 通信代价**：`n = 4096` 时 `m_loc = 2048` 向上对齐到 `MR = 6` 的倍数 `2052`，额外通信量仅 `+0.06 MiB`（`+0.09%`），可忽略不计。
4. **耦合限制**：当前融合要求面板宽度 `kb <= KC (256)`；若未来在多机网络上需要更大的 `kb` 来摊薄网络延迟，只需按 `KC` 为步长将预打包面板分段即可解耦。

---

## 正确性校验与快速复现

`make test` 自动执行 39 项边界精度测试（单机 5 个非对齐尺寸 `1, 7, 33, 100, 257` + 2D SUMMA 三种融合模式在 `1×1 / 2×1 / 2×2` 网格、质数 `n = 517, kb = 64` 下的精度校验），全部以 OpenBLAS 为基准，范数相对误差 `< 1e-15`。

```bash
sudo apt-get install libopenmpi-dev openmpi-bin libopenblas-dev
pip install matplotlib numpy

make                                                          # 编译全部目标
make test                                                     # 39 项边界与融合模式正确性测试
./bench 1024 1536 2048                                        # 单机同尺寸中位数基准
./roofline_bench                                              # 多级缓存与 STREAM Triad 带宽实测
mpirun -np 4 -x OMP_NUM_THREADS=1 ./mpi_summa 4096 256 1 2 3  # 2D SUMMA Fused-AB (2x2, 3次中位数)
./scripts/run_all.sh                                          # 一键复现全部实验并重新画图
```
