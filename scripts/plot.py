"""根据 results/*.csv 画图，输出到 results/*.png"""
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")

# Haswell 每核每周期 2 条 FMA x 4 double x 2 flop = 16 DP flop/cycle
FREQ_GHZ = 2.3
NCORES = os.cpu_count()
PEAK_1 = FREQ_GHZ * 16
PEAK_ALL = PEAK_1 * NCORES


def plot_bench():
    data = defaultdict(list)
    with open(os.path.join(RES, "bench.csv")) as f:
        for row in csv.DictReader(f):
            data[row["version"]].append((int(row["n"]), float(row["gflops"])))

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, pts in data.items():
        xs, ys = zip(*sorted(pts))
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

    # 在 n=1024 处的加速比柱状图（v0 在更大规模下被跳过）
    n0 = 1024
    at = {k: dict(v)[n0] for k, v in data.items() if n0 in dict(v)}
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


def plot_mpi():
    path = os.path.join(RES, "mpi.csv")
    if not os.path.exists(path):
        return
    rows = list(csv.DictReader(open(path)))
    labels = [f"{r['procs']}P x {r['threads']}T" for r in rows]
    comm = [float(r["comm_s"]) for r in rows]
    comp = [float(r["compute_s"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, comp, label="compute")
    ax.bar(labels, comm, bottom=comp, label="communication")
    for i, r in enumerate(rows):
        ax.text(i, comp[i] + comm[i], f"{float(r['gflops']):.1f} GF", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("time (s)")
    ax.set_title(f"MPI + OpenMP, n={rows[0]['n']}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "mpi.png"), dpi=150)


if __name__ == "__main__":
    plot_bench()
    plot_mpi()
    print("plots written to", RES)
