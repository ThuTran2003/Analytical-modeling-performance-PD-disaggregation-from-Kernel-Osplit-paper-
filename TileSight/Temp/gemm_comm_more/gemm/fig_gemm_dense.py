"""ICML double-column figures (6.75 in, serif 8 pt, vector PDF), one per library, 12 panels (3 x 4, one per tile):
dots = measured on GPU 2 (nsys kernel time, median), line = TileSight prediction with the GPU-2-calibrated arch.
Q.K^T GEMM, M = N = S, K = 128, fp16.  reads tile_table_gpu2_qk_calib_gpu2_1410_1223.json (gemm_qk.py: 50 sizes 1K-32K, GPU 2 at 1410 MHz, model with
the fresh microbench calib_gpu2_1410_1223)
writes fig_gemm_{cublas,tilelang}_gpu2_icml.{pdf,png}
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, LogLocator

D = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(f"{D}/tile_table_gpu2_qk_calib_gpu2_1410_1223.json"))
shapes = sorted(data["shapes"], key=lambda s: s["m"])
cols = [tuple(c) for c in data["columns"]]
SIZES = [s["m"] for s in shapes]
LIBS = {"cublas": ("cuBLAS", "#2370cd")}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.3, "ytick.minor.size": 1.3, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def wmape(pred, meas):
    return 100 * sum(abs(p - m) for p, m in zip(pred, meas)) / sum(meas)


summary = {}
for lib, (name, color) in LIBS.items():
    fig, axes = plt.subplots(3, 4, figsize=(6.75, 4.6), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.38, "wspace": 0.12})
    allp, allm = [], []
    for j, (ax, col) in enumerate(zip(axes.flat, cols)):
        cells = [s["cells"][j] for s in shapes]
        assert all(tuple(c["tile"]) == col for c in cells)
        pred = [c["model_us"] for c in cells]
        meas = [c[lib + "_us"] for c in cells]
        ok = [(s, p, m) for s, p, m in zip(SIZES, pred, meas) if m]
        ax.plot(SIZES, pred, color=INK, lw=1.0, zorder=2)
        ax.scatter([s for s, _, _ in ok], [m for _, _, m in ok], s=9, color=color, edgecolors="white",
                   linewidths=0.5, zorder=3)
        w = wmape([p for _, p, _ in ok], [m for _, _, m in ok])
        allp += [p for _, p, _ in ok]
        allm += [m for _, _, m in ok]
        summary[(lib, col)] = (w, len(ok))
        bm, bn, bk, st = col
        ax.set_title(rf"${bm}\times{bn}\times{bk}$, {st} stages", pad=2.5)
        ax.text(0.96, 0.05, f"wMAPE {w:.1f}%", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
                color=INK)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator([1024, 2048, 4096, 8192, 16384, 32768]))
        ax.xaxis.set_minor_locator(FixedLocator(SIZES))
        ax.set_xticklabels(["1K", "2K", "4K", "8K", "16K", "32K"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=60))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="both", top=True, right=True)
        ax.grid(True, which="major", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlim(SIZES[0] / 1.25, SIZES[-1] * 1.25)
    for ax in axes[-1]:
        ax.set_xlabel(r"$S$ ($M=N=S$, $K=128$)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Time ($\mu$s)")
    total = wmape(allp, allm)
    summary[(lib, "all")] = (total, len(allm))
    handles = [Line2D([], [], color=INK, lw=1.0, label="TileSight prediction"),
               Line2D([], [], color=color, marker="o", ls="", ms=4, mec="white", mew=0.5,
                      label=f"{name} measured (nsys)")]
    fig.subplots_adjust(top=0.9)
    fig.legend(handles=handles + [Line2D([], [], ls="", label=f"overall wMAPE {total:.1f}% ({len(allm)} points)")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.925), handlelength=1.8,
               columnspacing=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{D}/fig_gemm_{lib}_gpu2_1410_icml.{ext}", dpi=300)
    plt.close(fig)

for lib in LIBS:
    print(f"{lib}: overall wMAPE {summary[(lib, 'all')][0]:.1f}% over {summary[(lib, 'all')][1]} points")
    for col in cols:
        print("   %-16s wMAPE %5.1f%%  (n=%d)" % ("x".join(map(str, col[:3])) + "/s%d" % col[3], *summary[(lib, col)]))
