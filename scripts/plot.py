"""根据 results/*.csv 画图，输出到 results/*.png"""
import csv
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")

# Haswell 每核每周期 2 条 FMA x 4 double x 2 flop = 16 DP flop/cycle
FREQ_GHZ = 2.3
NCORES = os.cpu_count() or 2
PEAK_1 = FREQ_GHZ * 16
PEAK_ALL = PEAK_1 * NCORES


def load_bench():
    data = defaultdict(dict)
    with open(os.path.join(RES, "bench.csv")) as f:
        for row in csv.DictReader(f):
            data[row["version"]][int(row["n"])] = float(row["gflops"])
    return data


def plot_bench():
    data = load_bench()
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, pts_map in data.items():
        xs, ys = zip(*sorted(pts_map.items()))
        ax.plot(xs, ys, marker="o", label=name, linestyle="--" if name == "openblas" else "-")
    ax.axhline(PEAK_1, color="gray", ls=":", label=f"1-core peak ({PEAK_1:.1f})")
    ax.axhline(PEAK_ALL, color="black", ls=":", label=f"{NCORES}-core peak ({PEAK_ALL:.1f})")
    ax.set_xlabel("matrix size n")
    ax.set_ylabel("GFLOPS (double)")
    ax.set_title("DGEMM performance by optimization step")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "gflops.png"), dpi=150)
    plt.close(fig)

    # 在 n=1024 处的加速比柱状图（v0 在更大规模下被跳过）
    n0 = 1024
    at = {k: v[n0] for k, v in data.items() if n0 in v}
    base = at["v0_naive"]
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(at.keys())
    bars = ax.bar(names, [at[k] / base for k in names],
                  color=["#bbb" if k == "openblas" else "#4c72b0" for k in names])
    for b, k in zip(bars, names):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f"{at[k] / base:.0f}x\n{at[k]:.1f} GF", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel(f"speedup vs v0 (n={n0})")
    ax.set_title(f"Speedup over naive, n={n0}")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "speedup.png"), dpi=150)
    plt.close(fig)


def plot_mpi():
    path = os.path.join(RES, "mpi.csv")
    if not os.path.exists(path):
        return
    with open(path) as f:
        rows = list(csv.DictReader(f))
    labels = [f"{r['procs']}P x {r['threads']}T" for r in rows]
    comm = [float(r["comm_s"]) for r in rows]
    comp = [float(r["compute_s"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, comp, label="compute")
    ax.bar(labels, comm, bottom=comp, label="communication")
    for i, r in enumerate(rows):
        ax.text(i, comp[i] + comm[i], f"{float(r['gflops']):.1f} GF", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("time (s)")
    ax.set_title(f"1D MPI + OpenMP, n={rows[0]['n']}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "mpi.png"), dpi=150)
    plt.close(fig)


def plot_roofline():
    bw_path = os.path.join(RES, "roofline_bw.csv")
    if not os.path.exists(bw_path):
        return
    bw = {}
    with open(bw_path) as f:
        for r in csv.DictReader(f):
            bw[(r["level"], int(r["threads"]))] = float(r["gbps"])

    dram1 = bw.get(("DRAM_triad", 1), 11.9)
    dram_all = bw.get(("DRAM_triad", NCORES), dram1 * NCORES)
    l1_1 = bw.get(("L1_read", 1), 81.9)

    bench = load_bench()
    gf_v0 = bench["v0_naive"][1024]
    gf_v1 = bench["v1_reorder"][2048]
    gf_v2 = bench["v2_blocked"][4096]
    gf_v3 = bench["v3_simd"][4096]
    gf_v4 = bench["v4_omp"][4096]
    gf_ob = bench["openblas"][4096]

    # 各版本在大矩阵下的真实访存算术强度 (FLOP / Byte)
    # v0: B 按列跨步访问，每读一条 64B cache line 只用 1 个 double，加 A 顺序读 8B => 2 / 72
    ai_v0 = 2.0 / 72.0
    # v1: C[i,:] 留在 L1，但每个 i 都要把整张 B 从主存流式重读一遍 => 2*n^3 / (8*n^3) = 0.25
    ai_v1 = 0.25
    # v2: 分块后 DRAM 流量大幅下降 (AI_DRAM ≈ 2 / (8/128 + 8/256 + 16/128) = 8.89)，
    #     但内层循环每次 FMA 仍需从 L1 读 b[j]、读 c[j]、写 c[j] => AI_L1 = 2 / 24 = 0.0833
    ai_v2_l1 = 2.0 / 24.0
    ai_v2_dram = 2.0 / (8.0 / 128.0 + 8.0 / 256.0 + 16.0 / 128.0)
    # v3 / v4: MC=72, KC=256, NC=2048, n=4096 => AI_DRAM = 2 / (8/4096 + 8/2048 + 16/256) ≈ 29.2
    ai_v3 = 2.0 / (8.0 / 4096.0 + 8.0 / 2048.0 + 16.0 / 256.0)

    xs = np.logspace(-2, 2.3, 500)
    roof_1core_dram = np.minimum(PEAK_1, dram1 * xs)
    roof_all_dram = np.minimum(PEAK_ALL, dram_all * xs)
    roof_1core_l1 = np.minimum(PEAK_1, l1_1 * xs)

    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.loglog(xs, roof_all_dram, color="#1f77b4", lw=2.2,
              label=f"{NCORES}-core Roofline (Peak {PEAK_ALL:.1f} GF, DRAM {dram_all:.1f} GB/s)")
    ax.loglog(xs, roof_1core_dram, color="#2ca02c", lw=2.0,
              label=f"1-core Roofline (Peak {PEAK_1:.1f} GF, DRAM {dram1:.1f} GB/s)")
    ax.loglog(xs, roof_1core_l1, color="#9467bd", lw=1.4, ls="--", alpha=0.8,
              label=f"1-core L1d Roofline (L1 read {l1_1:.1f} GB/s)")

    # 标出单核 DRAM 拐点 (Ridge Point)
    ridge1 = PEAK_1 / dram1
    ax.axvline(ridge1, color="#2ca02c", ls=":", lw=1.0, alpha=0.6)
    ax.text(ridge1 * 1.06, 0.36, f"1-core DRAM ridge\n({ridge1:.2f} FLOP/B)",
            fontsize=8, color="#2ca02c")

    pts = [
        (ai_v0, gf_v0, f"v0_naive\n({gf_v0:.2f} GF)", "#d62728", "o", (8, -6)),
        (ai_v1, gf_v1, f"v1_reorder\n({gf_v1:.2f} GF, 89% DRAM BW)", "#ff7f0e", "o", (8, -10)),
        (ai_v2_l1, gf_v2, f"v2 (L1 traffic)\n({gf_v2:.2f} GF, L1-bound)", "#8c564b", "s", (-12, 12)),
        (ai_v2_dram, gf_v2, f"v2_blocked (DRAM AI)\n({gf_v2:.2f} GF)", "#8c564b", "o", (8, -10)),
        (ai_v3, gf_v3, f"v3_simd (1T)\n({gf_v3:.1f} GF, 65% 1-core)", "#2ca02c", "^", (-78, -22)),
        (ai_v3, gf_v4, f"v4_omp ({NCORES}T)\n({gf_v4:.1f} GF)", "#1f77b4", "D", (-78, -6)),
        (ai_v3, gf_ob, f"OpenBLAS ({NCORES}T)\n({gf_ob:.1f} GF, 86% peak)", "#333333", "*", (10, -14)),
    ]

    for x, y, lbl, col, mk, off in pts:
        ax.scatter([x], [y], color=col, marker=mk, s=75, zorder=5)
        ax.annotate(lbl, (x, y), xytext=off, textcoords="offset points",
                    fontsize=8, color=col, fontweight="bold")

    # 虚线箭头连接 v2 的 L1 AI 与 DRAM AI，展示为什么分块后曲线变平却停在 ~7.5 GF
    ax.annotate("", xy=(ai_v2_l1 * 1.12, gf_v2), xytext=(ai_v2_dram * 0.88, gf_v2),
                arrowprops=dict(arrowstyle="<-", ls="--", color="#8c564b", lw=1.2))

    ax.set_xlim(0.015, 260)
    ax.set_ylim(0.25, 120)
    ax.set_xlabel("Operational Intensity (FLOP / Byte)")
    ax.set_ylabel("Performance (GFLOPS, double precision)")
    ax.set_title("Hierarchical Roofline Model of DGEMM Optimizations (Intel Xeon Haswell @ 2.30 GHz)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "roofline.png"), dpi=150)
    plt.close(fig)


def plot_summa():
    summa_path = os.path.join(RES, "summa.csv")
    mpi_path = os.path.join(RES, "mpi.csv")
    if not os.path.exists(summa_path):
        return
    with open(summa_path) as f:
        srows = list(csv.DictReader(f))
    mrows = []
    if os.path.exists(mpi_path):
        with open(mpi_path) as f:
            mrows = list(csv.DictReader(f))

    n = int(srows[0]["n"])
    mat_mb = (n * n * 8) / (1024.0 * 1024.0)  # 单张 4096x4096 矩阵 = 128 MiB

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # 左图：1D 行划分 vs 2D SUMMA 的单进程内存占用随进程数 P 的扩展曲线 (n=4096)
    ps = [1, 2, 4, 8, 16, 64]
    # 1D 非根进程也必须存完整 B (mat_mb) + A_loc (mat_mb/P) + C_loc (mat_mb/P)
    mem_1d = [mat_mb * (1.0 + 2.0 / p) for p in ps]
    # 2D SUMMA 单进程存 3 * mat_mb / P + 面板缓冲 2 * (n/sqrt(P)) * kb * 8B
    kb = int(srows[0]["kb"])
    mem_2d = [
        3.0 * mat_mb / p + 2.0 * (n / math.sqrt(p)) * kb * 8 / (1024 * 1024)
        for p in ps
    ]

    ax1.plot(ps, mem_1d, "o--", color="#d62728", lw=2, label="1D Row Decomp (holds full B)")
    ax1.plot(ps, mem_2d, "s-", color="#1f77b4", lw=2, label="2D SUMMA (O(n²/P) per rank)")
    ax1.axhline(mat_mb, color="#d62728", ls=":", alpha=0.6, label=f"Single matrix B ({mat_mb:.0f} MiB floor)")

    # 叠加 P=1,2,4 的实测内存点
    measured_p, measured_m = [], []
    for r in srows:
        if r["algo"] == "summa_sync" and int(r["threads"]) == 1:
            gr, gc = map(int, r["grid"].split("x"))
            measured_p.append(gr * gc)
            measured_m.append(float(r["mem_mb"]))
    ax1.scatter(measured_p, measured_m, color="#08306b", zorder=6, s=55, label="2D SUMMA measured")
    for p_val, m_val in zip(measured_p, measured_m):
        ax1.annotate(f"{m_val:.0f} MB", (p_val, m_val), xytext=(4, 6),
                     textcoords="offset points", fontsize=8, color="#08306b")

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log", base=2)
    ax1.set_xticks(ps)
    ax1.set_xticklabels([str(p) for p in ps])
    yticks = [8, 16, 32, 64, 128, 256, 512]
    ax1.set_yticks(yticks)
    ax1.set_yticklabels([str(y) for y in yticks])
    ax1.set_ylim(6, 580)
    ax1.set_xlabel("MPI Processes (P)")
    ax1.set_ylabel("Per-rank Memory Footprint (MiB)")
    ax1.set_title(f"Memory Scalability: 1D vs 2D SUMMA (n={n})")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8)

    # 右图：n=4096 实测时间分解（1D 2Px1T vs 2D SUMMA Sync/Async）
    bars_lbl, bars_comp, bars_comm, bars_gf = [], [], [], []
    for r in mrows:
        if int(r["procs"]) == 2 and int(r["threads"]) == 1:
            bars_lbl.append("1D MPI\n(2P×1T)")
            bars_comp.append(float(r["compute_s"]))
            bars_comm.append(float(r["comm_s"]))
            bars_gf.append(float(r["gflops"]))
    for r in srows:
        if r["grid"] == "1x1" and int(r["threads"]) == 2:
            bars_lbl.append("SUMMA\n1×1 (2T)")
            bars_comp.append(float(r["compute_s"]))
            bars_comm.append(float(r["comm_s"]))
            bars_gf.append(float(r["gflops"]))
        elif r["grid"] in ("2x1", "2x2"):
            tag = "Async\n(Ibcast)" if r["algo"] == "summa_async" else "Sync\n(Bcast)"
            bars_lbl.append(f"SUMMA {r['grid']}\n{tag}")
            bars_comp.append(float(r["compute_s"]))
            bars_comm.append(float(r["comm_s"]))
            bars_gf.append(float(r["gflops"]))

    idx = np.arange(len(bars_lbl))
    ax2.bar(idx, bars_comp, width=0.55, color="#4c72b0", label="compute")
    ax2.bar(idx, bars_comm, width=0.55, bottom=bars_comp, color="#dd8452", label="comm / sync overhead")
    for i in range(len(idx)):
        tot = bars_comp[i] + bars_comm[i]
        ax2.text(i, tot + 0.04, f"{bars_gf[i]:.1f} GF\n(comm {bars_comm[i]*1e3:.0f}ms)",
                 ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(idx)
    ax2.set_xticklabels(bars_lbl, fontsize=8)
    ax2.set_ylim(0, max(c + m for c, m in zip(bars_comp, bars_comm)) * 1.24)
    ax2.set_ylabel("Time (s)")
    ax2.set_title(f"Measured Runtime & Ibcast Overlap (n={n})")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(os.path.join(RES, "summa_vs_1d.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot_bench()
    plot_mpi()
    plot_roofline()
    plot_summa()
    print("plots written to", RES)
