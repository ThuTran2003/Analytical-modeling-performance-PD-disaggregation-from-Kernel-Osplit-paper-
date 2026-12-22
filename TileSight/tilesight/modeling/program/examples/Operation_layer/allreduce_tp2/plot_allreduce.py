"""Fig.7-style plot: TileSight Eq.(11) prediction vs NCCL ground truth, ring AllReduce TP2 (GPU 2,3).
usage: python plot_allreduce.py [gt_csv] [tag]   (default gt: gt_allreduce_tp2_nccltests.csv = multi_gpu.py --backend nccl)
writes: fig_allreduce_tp2[_tag].png, table_allreduce_tp2[_tag].csv
"""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

D = os.path.dirname(os.path.abspath(__file__))
GT = sys.argv[1] if len(sys.argv) > 1 else f"{D}/gt_allreduce_tp2_nccltests.csv"
TAG = ("_" + sys.argv[2]) if len(sys.argv) > 2 else ""
GT_LABEL = "torch.distributed" if "default" in GT else "nccl-tests all_reduce_perf"
gt = {int(r["bytes"]): float(r["time_us"]) for r in csv.DictReader(open(GT))}
pr = {int(r["bytes"]): float(r["pred_us"]) for r in csv.DictReader(open(f"{D}/pred_allreduce_tp2.csv"))}
sizes = sorted(set(gt) & set(pr))
g = [gt[n] for n in sizes]
p = [pr[n] for n in sizes]
err = [100 * (b - a) / a for a, b in zip(g, p)]
wmape = 100 * sum(abs(b - a) for a, b in zip(g, p)) / sum(g)
mape = sum(abs(e) for e in err) / len(err)


def fmt(n):
    for u, s in ((1 << 30, "GiB"), (1 << 20, "MiB"), (1 << 10, "KiB")):
        if n >= u:
            return f"{n // u} {s}"
    return f"{n} B"


with open(f"{D}/table_allreduce_tp2{TAG}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["bytes", "size", "gt_us", "pred_us", "err_pct"])
    for n, a, b, e in zip(sizes, g, p, err):
        w.writerow([n, fmt(n), f"{a:.2f}", f"{b:.2f}", f"{e:+.1f}"])

# ordinal blue ramp (steps 250 -> 700): small messages light, large dark
ramp = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
cmap = ListedColormap(ramp)
norm = BoundaryNorm(range(len(ramp) + 1), cmap.N)
idx = [min(len(ramp) - 1, i * len(ramp) // len(sizes)) for i in range(len(sizes))]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.15]})

# (a) predicted vs measured
lo, hi = min(g + p) / 1.6, max(g + p) * 1.6
xs = [lo, hi]
ax.fill_between(xs, [x * 0.9 for x in xs], [x * 1.1 for x in xs], color="#efefef", lw=0, label="±10%")
ax.plot(xs, xs, color=MUTED, lw=1, ls="--", label="y = x")
sc = ax.scatter(g, p, c=idx, cmap=cmap, norm=norm, s=46, edgecolors="white", linewidths=1.2, zorder=3)
for n, a, b in zip(sizes, g, p):
    if n in (1 << 10, 1 << 20, 1 << 29):
        right = n < (1 << 29)
        ax.annotate(fmt(n), (a, b), xytext=(7 if right else -8, -3 if right else 4), textcoords="offset points",
                    ha="left" if right else "right", fontsize=8.5, color=INK)
ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi),
       xlabel=f"Ground truth: NCCL ring AllReduce, {GT_LABEL} (µs)", ylabel="Predicted: TileSight Eq. (11) (µs)")
ax.set_aspect("equal")
ax.grid(True, which="major", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.legend(loc="upper left", frameon=False)
ax.set_title(f"(a) Prediction vs ground truth\nwMAPE {wmape:.1f}%,  MAPE {mape:.1f}%", fontsize=10.5, color=INK, loc="left")
cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03, ticks=[0.5, len(ramp) - 0.5])
cb.ax.set_yticklabels([fmt(sizes[0]), fmt(sizes[-1])])
cb.set_label("message size", color=MUTED)
cb.outline.set_visible(False)

# (b) signed error vs size
bx.axhspan(-10, 10, color="#efefef", lw=0, label="±10%")
bx.axhline(0, color=MUTED, lw=1, ls="--")
bx.plot(sizes, err, color="#2370cd", lw=2, marker="o", ms=6, mec="white", mew=1.2)
for n, e in zip(sizes, err):
    if n in (1 << 10, 1 << 20, 16 << 20, 1 << 29):
        bx.annotate(f"{e:+.0f}%", (n, e), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
bx.set_xscale("log", base=2)
bx.set_xticks([1 << k for k in range(10, 30, 3)], [fmt(1 << k) for k in range(10, 30, 3)])
bx.set(xlabel="message size", ylabel="(predicted − ground truth) / ground truth (%)", ylim=(-100, 20))
bx.grid(True, axis="y", color=GRID, lw=0.8)
bx.set_axisbelow(True)
bx.legend(loc="lower right", frameon=False)
bx.set_title("(b) Signed error by message size", fontsize=10.5, color=INK, loc="left")

fig.suptitle("Ring AllReduce, TP=2, A100-PCIe-40GB GPU 2↔3 (PHB), fp32 sum, NCCL 2.27.5 P2P/CUMEM", fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(f"{D}/fig_allreduce_tp2{TAG}.png", dpi=160)
print(f"wMAPE {wmape:.2f}%  MAPE {mape:.2f}%")
for n, a, b, e in zip(sizes, g, p, err):
    print(f"{fmt(n):>8}  gt {a:10.2f}  pred {b:10.2f}  err {e:+6.1f}%")
