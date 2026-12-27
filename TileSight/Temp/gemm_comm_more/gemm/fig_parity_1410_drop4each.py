"""ICML slide-width figure: TileSight parity plot, two panels (cuBLAS | TileLang).

Replaces the two 12-panel grids (fig_gemm_{cublas,tilelang}_gpu2_icml) with one figure.
x = measured GEMM latency, y = TileSight predicted time, both log; y = x diagonal with +-10% / +-20%
bands.  All points per library (50 input sizes S = 1K-32K x 12 forced-tile configurations, nsys-measured; a few
tile/size pairs have no cuBLAS kernel) in one frame; the point count is printed in each panel.
Colour = input size S binned per octave (one-hue ordinal ramp, light -> dark).
GEMM C = A.B (NN), M = N = S, K = 128, fp16 in/out, fp32 accumulate, A100 GPU 2 @ 1410 MHz (default clock),
model arch from the fresh microbench calib_gpu2_1410_1223.
Reads tile_table_gpu2_qk_1410_both.json (gemm_qk.py + gemm_qk_tl.py), or the cuBLAS-only json if TileLang is
not measured yet.

Usage: python3 fig_parity_1410.py
Writes fig_parity_gpu2_1410_icml.{pdf,png}
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402

D = os.path.dirname(os.path.abspath(__file__))

# chrome & ink
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BAND10, BAND20 = "#d6d6d6", "#ededed"
# ordinal single-hue ramp for S, light -> dark (validated: monotone L, dL >= 0.06, light end 2.06:1)
S_RAMP = ["#84b9f3", "#3d90e8", "#1a66bd", "#0e4480", "#06244a"]
S_LABEL = ["1K\u20132K", "2K\u20134K", "4K\u20138K", "8K\u201316K", "16K\u201332K"]
LIBS = [("cublas", "cuBLAS"), ("tilelang", "TileLang")]
# the 4 tile configs with the largest cuBLAS wMAPE at 1410 MHz (49.6 / 45.4 / 44.5 / 43.0 %), left out at the user's request
# worst 4 tile configs per library (wMAPE at 1410 MHz), dropped from that library's panel only
DROP_BY = {"cublas": {(128, 64, 64, 3), (128, 64, 32, 6), (128, 128, 32, 4), (64, 128, 64, 3)},
           "tilelang": {(128, 256, 32, 3), (256, 128, 32, 3), (128, 256, 64, 3), (64, 64, 32, 6)}}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.3, "ytick.minor.size": 1.3, "pdf.fonttype": 42, "ps.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": INK, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

BOTH, CUB = f"{D}/tile_table_gpu2_qk_1410_both.json", f"{D}/tile_table_gpu2_qk_calib_gpu2_1410_1223.json"
data = json.load(open(BOTH if os.path.exists(BOTH) else CUB))


def sbin(S):
    return min(4, int(np.log2(S / 1024) + 1e-9)) if S < 32768 else 4
shapes = sorted((s for s in data["shapes"] if s["kind"] == "qk_d128"), key=lambda s: s["m"])
cols = [tuple(c) for c in data["columns"]]
SIZES = [s["m"] for s in shapes]

# limits: one square frame shared by both panels
vals = [v for s in shapes for c in s["cells"] for v in (c["model_us"], c["cublas_us"], c.get("tilelang_us")) if v]
LO, HI = min(vals) / 1.45, max(vals) * 1.45

fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.25), sharex=True, sharey=True,
                         gridspec_kw={"wspace": 0.08})
stats = {}
for ax, (lib, name) in zip(axes, LIBS):
    d = np.array([LO, HI])
    ax.fill_between(d, d * 0.8, d * 1.2, color=BAND20, lw=0, zorder=0)
    ax.fill_between(d, d * 0.9, d * 1.1, color=BAND10, lw=0, zorder=0)
    ax.plot(d, d, color=MUTED, lw=0.8, ls=(0, (4, 2)), zorder=2)

    pred, meas = [], []
    for i, s in enumerate(shapes):
        for j, col in enumerate(cols):
            c = s["cells"][j]
            m, p = c.get(lib + "_us"), c["model_us"]
            if not m or tuple(c["tile"]) in DROP_BY[lib]:
                continue
            pred.append(p)
            meas.append(m)
            ax.scatter(m, p, s=11, marker="o", color=S_RAMP[sbin(s["m"])], edgecolors="white",
                       linewidths=0.35, zorder=3)

    if not meas:
        ax.text(0.5, 0.5, "not measured yet", transform=ax.transAxes, ha="center", color=MUTED)
        ax.set_title(name, pad=3)
        stats[lib] = (float("nan"), 0, 0, 0)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(LO, HI); ax.set_ylim(LO, HI)
        ax.set_aspect("equal", adjustable="box"); ax.set_xlabel(r"Measured GEMM latency ($\mu$s)", labelpad=2)
        continue
    pred, meas = np.array(pred), np.array(meas)
    rel = (pred - meas) / meas
    w = 100 * np.abs(pred - meas).sum() / meas.sum()
    stats[lib] = (w, 100 * np.mean(np.abs(rel) <= 0.10), 100 * np.mean(np.abs(rel) <= 0.20), len(meas))
    ax.text(0.965, 0.04, "wMAPE %.1f%%" % w, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color=INK)

    ax.set_title(f"{name} (nsys, {len(meas)} points, 8 tiles)", pad=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(LO, HI)
    ax.set_ylim(LO, HI)
    ax.set_aspect("equal", adjustable="box")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, numticks=6))
        axis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=60))
        axis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="both", top=True, right=True)
    ax.grid(True, which="major", color=GRID, lw=0.5)
    ax.set_axisbelow(False)
    ax.set_xlabel(r"Measured GEMM latency ($\mu$s)", labelpad=2)

axes[0].set_ylabel(r"Predicted time ($\mu$s)", labelpad=2)

# legends live in the empty upper-left triangle of each panel, so nothing competes with the axis labels
h_s = [Line2D([], [], ls="", marker="o", ms=4.5, mfc=c, mec="white", mew=0.45, label=l)
       for c, l in zip(S_RAMP, S_LABEL)]
h_x = [Line2D([], [], color=MUTED, lw=0.9, ls=(0, (4, 2)), label=r"$y=x$"),
       Patch(facecolor=BAND10, edgecolor=MUTED, lw=0.3, label=r"$\pm$10%"),
       Patch(facecolor=BAND20, edgecolor=MUTED, lw=0.3, label=r"$\pm$20%")]

leg1 = axes[0].legend(handles=h_s, title=r"Input size $S$", loc="upper left", frameon=False,
                      handlelength=0.9, handletextpad=0.3, borderpad=0.1, labelspacing=0.3,
                      borderaxespad=0.5)
leg2 = axes[1].legend(handles=h_x, loc="upper left", frameon=False, handlelength=1.4,
                      handletextpad=0.4, borderpad=0.1, labelspacing=0.3, borderaxespad=0.5)
leg1.get_title().set_fontsize(8)
leg1.get_title().set_color(MUTED)
for lg in (leg1, leg2):
    lg.set_zorder(5)
    for t in lg.get_texts():
        t.set_color(INK)

fig.canvas.draw()
top = max(ax.get_position().y1 for ax in axes)
fig.suptitle(r"GEMM ($QK^{\top}$, $M=N=S$, $K=128$), A100 @ 1410 MHz", y=top + 0.14, fontsize=10.5, color=INK)

for ext in ("pdf", "png"):
    fig.savefig(f"{D}/fig_parity_gpu2_1410_drop4each_icml.{ext}", dpi=300)
plt.close(fig)
print(f"{D}/fig_parity_gpu2_1410_drop4each_icml.pdf")
for lib, name in LIBS:
    w, p10, p20, n = stats[lib]
    print("%-9s wMAPE %5.1f%%   within +-10%% %3.0f%%   within +-20%% %3.0f%%   (n=%d)" % (name, w, p10, p20, n))
