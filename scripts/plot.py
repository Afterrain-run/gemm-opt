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

FREQ_GHZ = 2.3
NCORES = os.cpu_count() or 2
PEAK_1 = FREQ_GHZ * 16
PEAK_ALL = PEAK_1 * NCORES


def load_bench():
    data = defaultdict(dict)
    with open(os.path.join(RES, "bench.csv")) as f:
        for row in csv.DictReader(f):
            gf = float(row.get("gflops_median", row.get("gflops")))
            data[row["version"]][int(row["n"])] = gf
    return data


def plot_bench():
    data = load_bench()
    fig, ax = plt.subplots(figsize=(8.2, 5))
    for name, pts_map in data.items():
        xs, ys = zip(*sorted(pts_map.items()))
        ax.plot(xs, ys, marker="o", label=name, linestyle="--" if name == "openblas" else "-")
    ax.axhline(PEAK_1, color="gray", ls=":", label=f"1-core peak ({PEAK_1:.1f})")
    ax.axhline(PEAK_ALL, color="black", ls=":", label=f"{NCORES}-core peak ({PEAK_ALL:.1f})")
    ax.set_xlabel("matrix size n")
    ax.set_ylabel("Median GFLOPS (double)")
    ax.set_title("DGEMM performance by optimization step (median of repeated runs)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "gflops.png"), dpi=150)
    plt.close(fig)

    # 严格同尺寸 (n=1536 非2的幂次公平基线, 以及 n=2048) 加速比柱状图
    n0 = 1536
    at = {k: v[n0] for k, v in data.items() if n0 in v}
    base = at["v0_naive"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    names = list(at.keys())
    bars = ax.bar(names, [at[k] / base for k in names],
                  color=["#bbb" if k == "openblas" else "#4c72b0" for k in names])
    for b, k in zip(bars, names):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f"{at[k] / base:.1f}x\n{at[k]:.1f} GF", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(0.8, (at["openblas"] / base) * 2.5)
    ax.set_ylabel(f"Same-size speedup vs v0 (n={n0})")
    ax.set_title(f"Strict Same-Size Speedup over v0_naive at n={n0} (non-power-of-2)")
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

    ai_v0 = 2.0 / 72.0
    ai_v1 = 0.25
    ai_v2_l1 = 2.0 / 24.0
    ai_v2_dram = 2.0 / (8.0 / 128.0 + 8.0 / 256.0 + 16.0 / 128.0)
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

    ridge1 = PEAK_1 / dram1
    ax.axvline(ridge1, color="#2ca02c", ls=":", lw=1.0, alpha=0.6)
    ax.text(ridge1 * 1.06, 0.36, f"1-core DRAM ridge\n({ridge1:.2f} FLOP/B)",
            fontsize=8, color="#2ca02c")

    pts = [
        (ai_v0, gf_v0, f"v0_naive\n({gf_v0:.2f} GF)", "#d62728", "o", (8, -6)),
        (ai_v1, gf_v1, f"v1_reorder\n({gf_v1:.2f} GF)", "#ff7f0e", "o", (8, -10)),
        (ai_v2_l1, gf_v2, f"v2 (L1 traffic)\n({gf_v2:.2f} GF, L1-bound)", "#8c564b", "s", (-12, 12)),
        (ai_v2_dram, gf_v2, f"v2_blocked (DRAM AI)\n({gf_v2:.2f} GF)", "#8c564b", "o", (8, -10)),
        (ai_v3, gf_v3, f"v3_simd (1T)\n({gf_v3:.1f} GF, 76% 1-core)", "#2ca02c", "^", (-78, -22)),
        (ai_v3, gf_v4, f"v4_omp ({NCORES}T)\n({gf_v4:.1f} GF)", "#1f77b4", "D", (-82, -6)),
        (ai_v3, gf_ob, f"OpenBLAS ({NCORES}T)\n({gf_ob:.1f} GF, 94% peak)", "#333333", "*", (10, -14)),
    ]

    for x, y, lbl, col, mk, off in pts:
        ax.scatter([x], [y], color=col, marker=mk, s=75, zorder=5)
        ax.annotate(lbl, (x, y), xytext=off, textcoords="offset points",
                    fontsize=8, color=col, fontweight="bold")

    ax.annotate("", xy=(ai_v2_l1 * 1.12, gf_v2), xytext=(ai_v2_dram * 0.88, gf_v2),
                arrowprops=dict(arrowstyle="<-", ls="--", color="#8c564b", lw=1.2))

    ax.set_xlim(0.015, 260)
    ax.set_ylim(0.25, 120)
    ax.set_xlabel("Operational Intensity (FLOP / Byte)")
    ax.set_ylabel("Median Performance (GFLOPS, double precision)")
    ax.set_title("Hierarchical Roofline Model of DGEMM Optimizations (Intel Xeon Haswell @ 2.30 GHz)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "roofline.png"), dpi=150)
    plt.close(fig)


def plot_summa():
    summa_path = os.path.join(RES, "summa.csv")
    if not os.path.exists(summa_path):
        return
    with open(summa_path) as f:
        srows = [r for r in csv.DictReader(f) if int(r["n"]) == 4096]
    if not srows:
        return

    n = 4096
    kb = 256
    mat_mb = (n * n * 8) / (1024.0 * 1024.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # 左图：1D vs 2D SUMMA 内存扩展性
    ps = [1, 2, 4, 8, 16, 64]
    mem_1d = [mat_mb * (1.0 + 2.0 / p) for p in ps]
    mem_2d = [3.0 * mat_mb / p + 2.0 * (n / math.sqrt(p)) * kb * 8 / (1024 * 1024) for p in ps]

    ax1.plot(ps, mem_1d, "o--", color="#d62728", lw=2, label="1D Row Decomp (holds full B)")
    ax1.plot(ps, mem_2d, "s-", color="#1f77b4", lw=2, label="2D SUMMA (O(n²/P) per rank)")
    ax1.axhline(mat_mb, color="#d62728", ls=":", alpha=0.6, label=f"Single matrix B ({mat_mb:.0f} MiB floor)")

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

    # 右图：Issue #2 融合消融实验（n=4096, 2x1 与 2x2 网格的 pack / wait / comp 三段分解）
    ablation_keys = [
        ("2x1", "summa_async", "2×1\nBase"),
        ("2x1", "summa_fused_b", "2×1\nFused-B"),
        ("2x1", "summa_fused_ab", "2×1\nFused-AB"),
        ("2x2", "summa_async", "2×2\nBase"),
        ("2x2", "summa_fused_b", "2×2\nFused-B"),
        ("2x2", "summa_fused_ab", "2×2\nFused-AB"),
    ]
    row_map = {(r["grid"], r["algo"]): r for r in srows}
    labels, packs, waits, comps, gfs = [], [], [], [], []
    for g, a, lbl in ablation_keys:
        if (g, a) not in row_map:
            continue
        r = row_map[(g, a)]
        labels.append(lbl)
        packs.append(float(r["pack_s"]))
        waits.append(float(r["wait_s"]))
        comps.append(float(r["comp_s"]))
        gfs.append(float(r["gflops_median"]))

    idx = np.arange(len(labels))
    ax2.bar(idx, comps, width=0.55, color="#4c72b0", label="compute (macro_kernel + local pack)")
    ax2.bar(idx, packs, width=0.55, bottom=comps, color="#55a868", label="root panel pack")
    bottom_w = [c + p for c, p in zip(comps, packs)]
    ax2.bar(idx, waits, width=0.55, bottom=bottom_w, color="#dd8452", label="MPI Ibcast + Wait")
    for i in range(len(idx)):
        tot = comps[i] + packs[i] + waits[i]
        ax2.text(i, tot + 0.04, f"{gfs[i]:.1f} GF\n(wait {waits[i]*1e3:.0f}ms)",
                 ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(idx)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylim(0, max(c + p + w for c, p, w in zip(comps, packs, waits)) * 1.24)
    ax2.set_ylabel("Median Phase Time (s)")
    ax2.set_title(f"SUMMA Packing-Broadcast Fusion Ablation (n={n})")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(RES, "summa_vs_1d.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot_bench()
    plot_mpi()
    plot_roofline()
    plot_summa()
    print("plots written to", RES)
