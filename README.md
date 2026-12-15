# gemm-opt：一步步把矩阵乘法优化到 OpenBLAS 的 76%

从三重循环出发，依次用上 **访存优化 → cache 分块 → 数据打包 + AVX2/FMA 寄存器分块 → OpenMP 多线程 → MPI 多进程**，
把双精度矩阵乘法（DGEMM）在一台 2 核 Haswell 虚拟机上从 **0.49 GFLOPS 提升到 ~46 GFLOPS（约 90 倍）**，
达到 OpenBLAS 的 ~76%、理论峰值的 ~65%。每一步都经过正确性校验，并用实测数据解释为什么快。

![performance](results/gflops.png)

## 结果一览

测试平台：Intel Xeon @ 2.30GHz（Haswell，AVX2 + FMA），2 核，L1d 32KB / L2 256KB / L3 45MB，GCC 13.3 `-O3 -march=native`。

| 版本 | 关键技术 | n=1024 GFLOPS | n=2048 GFLOPS | 相对 v0 加速 (n=1024) |
|---|---|---:|---:|---:|
| v0_naive | 三重循环 i-j-k | 0.49 | – | 1× |
| v1_reorder | 循环重排 i-k-j | 4.70 | 2.65 | 9.5× |
| v2_blocked | cache 分块 | 7.93 | 7.68 | 16× |
| v3_simd | packing + 6×8 AVX2/FMA 微内核（单核） | 23.3 | 22.8 | 47× |
| v4_omp | v3 + OpenMP（2 线程） | 44.7 | 46.1 | **91×** |
| openblas | 参考：OpenBLAS 0.3（2 线程） | 59.2 | 61.0 | 120× |

理论峰值：2.3 GHz × 2 FMA 单元 × 4 double × 2 flop = **36.8 GFLOPS/核**，两核 73.6 GFLOPS。

MPI + OpenMP 混合并行（n=4096，`results/mpi.csv`）：

| 配置 | 总时间 (s) | 通信 (s) | 计算 (s) | GFLOPS |
|---|---:|---:|---:|---:|
| 1 进程 × 1 线程 | 5.93 | 0.06 | 5.87 | 23.2 |
| 1 进程 × 2 线程 | 2.98 | 0.06 | 2.93 | 46.1 |
| 2 进程 × 1 线程 | 3.07 | 0.09 | 2.98 | 44.7 |

## 每一步为什么快

### v0 → v1：循环重排（9.5×）
v0 最内层 `sum += A[i][k] * B[k][j]` 中 B 按列访问，每次跨 `n*8` 字节，**每次访问都落在不同的 cache line 上**，
一条 64 字节的 cache line 只用了 8 字节。改成 i-k-j 后最内层 `C[i][j] += a * B[k][j]` 对 B、C 都是连续访问，
cache line 被充分利用，编译器还能自动向量化。

但注意 v1 的曲线随 n 增大**持续下滑**（8.1 → 2.65 GFLOPS）：n 大时 B 装不进 cache，每算 C 的一行就要把整个 B 从内存再读一遍，
程序变成**内存带宽受限**。

### v1 → v2：cache 分块（大矩阵上 ~3×）
把循环切成小块，让一小块 B 在 cache 里被反复使用多次再换出。v2 的性能曲线变**平**了——
不再随 n 增大而下降，说明内存墙被挡住了。但仍只有 ~8 GFLOPS，因为编译器生成的代码每算一次 FMA 都要 load/store C，
瓶颈转移到了 load/store 端口。

### v2 → v3：packing + 寄存器分块微内核（3×）
这是 BLIS / OpenBLAS / GotoBLAS 的核心思想（见 `src/gemm_packed.c` 顶部注释）：

- **五层循环分块**，块大小按 cache 容量设计：`KC×NR` 的 B 微面板 (16KB) 进 L1，`MC×KC` 的 A 块 (144KB) 进 L2，`KC×NC` 的 B 块 (4MB) 进 L3。
- **Packing**：把 A、B 的子块拷贝成微内核按顺序读取的连续内存，消除跨步访问和 TLB miss，边界补零，微内核无需判断边界。
- **6×8 微内核**：C 的 6×8 小块常驻 12 个 ymm 寄存器，整个 K 循环中**完全不访问 C**。每轮 2 次 load + 6 次 broadcast 喂 12 条 FMA。
  - 为什么是 6×8？AVX2 只有 16 个 ymm 寄存器：12（累加器）+ 2（B）+ 1（A）= 15，刚好不溢出。
  - 为什么要 12 个独立累加器？Haswell FMA 延迟 5 周期、每周期可发射 2 条，需要至少 2×5=10 条互不依赖的 FMA 才能填满流水线。
  - 计算访存比：每读 14 个 double 做 48 个 flop，远高于 v2。

单核达到 23–28 GFLOPS，即**理论峰值的 ~65–75%**。

### v3 → v4：OpenMP（≈2×，接近线性）
在 `ic` 循环（A 的行块）上并行：每个线程写 C 的不同行块，**天然无数据竞争、无需加锁**；
共享的 Bp 由所有线程协作打包，每个线程有私有的 Ap 缓冲区。2 线程加速 1.93–2.0×。

### v5：MPI（一维行划分）
`src/mpi_gemm.c`：rank 0 用 `MPI_Scatterv` 把 A 按行分发（n 不整除时自动处理余数），`MPI_Bcast` 广播 B，
各进程本地调用 v4 内核，最后 `MPI_Gatherv` 收集 C。通信只占总时间 ~2–3%。
在单机 2 核上"2 进程×1 线程"和"1 进程×2 线程"性能相当，前者多了进程间拷贝的开销。

**局限**：每个进程都持有完整的 B，通信量和内存都是 O(P·n²)，进程多了不可扩展——这正是 SUMMA / Cannon 等二维算法要解决的问题。

## 正确性

所有版本都以 OpenBLAS 为参考答案，误差用范数相对误差 `max|C−R| / max|R|` 衡量
（一开始用逐元素相对误差，结果在接近 0 的元素上被舍入误差放大到 1e-10 量级而误报失败——这本身就是一个关于浮点数的有趣教训）。
`make test` 专门用 1、7、33、100、257 等**不是 6 或 8 倍数**的尺寸测试边界处理，全部误差 < 1e-13。

有意思的是 v3/v4 与 OpenBLAS 的误差恰好是 0：OpenBLAS 在 Haswell 上的 K 方向分块也是 256，且同样逐个 k 用 FMA 累加，
所以两者的浮点运算顺序完全一致，结果逐位相同。

## 如何运行

```bash
sudo apt-get install libopenmpi-dev openmpi-bin libopenblas-dev
pip install matplotlib

make            # 编译 bench 和 mpi_gemm
make test       # 边界尺寸正确性测试
./bench 512 1024 2048                                   # 单机各版本对比，CSV 输出
mpirun -np 2 -x OMP_NUM_THREADS=1 ./mpi_gemm 4096       # MPI 版本
./scripts/run_all.sh                                    # 一键跑完全部实验并画图
```

## 目录结构

```
include/gemm.h        统一接口
src/gemm_basic.c      v0 朴素 / v1 循环重排 / v2 cache 分块
src/gemm_packed.c     v3 packing + AVX2 微内核 / v4 OpenMP
src/bench.c           正确性校验 + 计时（取多次最快）
src/mpi_gemm.c        MPI + OpenMP 混合并行
scripts/run_all.sh    一键实验
scripts/plot.py       画图
results/              实测数据和图表
```

## 后续计划

- **追平 OpenBLAS 剩下的 ~24%**：软件预取（`_mm_prefetch`）下一个 A/B 面板和 C 块、K 循环展开、内联汇编精细排布指令、
  用 `perf stat` 看 IPC / cache miss 定位瓶颈，画 Roofline 图。
- **二维分布式算法**：实现 SUMMA，让每个进程只存 O(n²/P) 的数据，并在多节点上测强/弱扩展性。
- **计算与通信重叠**：用 `MPI_Ibcast` 非阻塞通信预取下一块数据。
- **AVX-512 / GPU**：在支持 AVX-512 的机器上改为 32 个 zmm 寄存器的更大微内核；或用 CUDA 实现 shared memory 分块的 SGEMM。

## 参考资料

- K. Goto, R. van de Geijn. *Anatomy of High-Performance Matrix Multiplication*. ACM TOMS, 2008.
- F. Van Zee, R. van de Geijn. *BLIS: A Framework for Rapidly Instantiating BLAS Functionality*. ACM TOMS, 2015.
- [how-to-optimize-gemm](https://github.com/flame/how-to-optimize-gemm)
- 超算队推荐资料：程序优化、微架构、MPI 编程概述
