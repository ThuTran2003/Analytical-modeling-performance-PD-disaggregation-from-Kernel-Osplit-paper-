"""ICML figure: predicted vs ground truth for the PD 1P1D bench, one row per model (default Qwen3-8B, Llama-3.1-8B).

Each row: output throughput, TTFT, TPOT, linear axes. TTFT is in s with broken x/y axes: the same breaks on both axes
and in every row, found from the gaps in the data (ttft_segments). x = GT (bench), y = prediction (predict_pd_e2e.py).
One symbol per (OSL, concurrency): colour = concurrency c, marker = OSL (filled circle 1024, open triangle 2048).
One shared legend at the bottom. Each entry gives the number of points (one per ISL) of that symbol in each model.

  python tilesight/modeling/program/examples/Throughput_layer/pd_e2e/plot_pred_vs_gt.py [--out STEM] [NAME=pred.csv ...]
default: Qwen3-8B=qwen3_8b/pred_strict_P2D3_kv_host194.csv Llama-3.1-8B=llama31_8b/pred_strict_P2D3_kv_host194.csv,
out = figures/fig_pd_e2e_pred_vs_gt_icml.{pdf,png}
"""
import argparse
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.lines import Line2D                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = [("Qwen3-8B", os.path.join(HERE, "qwen3_8b", "pred_strict_P2D3_kv_host194.csv")),
           ("Llama-3.1-8B", os.path.join(HERE, "llama31_8b", "pred_strict_P2D3_kv_host194.csv"))]
ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="*", help="NAME=pred.csv, one row each")
ap.add_argument("--out", default=os.path.join(HERE, "figures", "fig_pd_e2e_pred_vs_gt_icml"))
a = ap.parse_args()
MODELS = [tuple(m.split("=", 1)) for m in a.models] or DEFAULT
OUT = a.out
os.makedirs(os.path.dirname(OUT), exist_ok=True)

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.3, "ytick.minor.size": 1.3, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load(path):
    rows = [r for r in csv.DictReader(open(path)) if r["status"] == "ok"]
    for r in rows:
        for k in ("isl", "osl", "c"):
            r[k] = int(r[k])
    return rows


DATA = [(name, load(p)) for name, p in MODELS]
ALL = [r for _, rows in DATA for r in rows]
CS = sorted({r["c"] for r in ALL})
OSLS = sorted({r["osl"] for r in ALL})
# tab10 + navy for an 11th concurrency value; colour follows c in every row
TAB = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
       "#393b79"]
assert len(CS) <= len(TAB), f"{len(CS)} concurrency values > {len(TAB)} colours"
COLOR = {c: TAB[i] for i, c in enumerate(CS)}
MARK = {OSLS[0]: dict(marker="o", filled=True), OSLS[-1]: dict(marker="^", filled=False)}

PANELS = [  # key, label, unit, scale (display unit = csv unit x scale), axes start at 0
    ("thr", "Output throughput", "tok/s", 1.0, True),
    ("ttft_ms", "TTFT", "s", 1e-3, True),
    ("tpot_ms", "TPOT", "ms", 1.0, False),
]


def style(osl, c):
    m = MARK[osl]
    col = COLOR[c]
    return dict(marker=m["marker"], s=16 if m["filled"] else 18, linewidths=0.5 if m["filled"] else 0.8,
                facecolors=col if m["filled"] else "white", edgecolors="white" if m["filled"] else col)


def nice_ticks(lo, hi, n=3):
    step = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(step))
    step = min((s * mag for s in (1, 2, 5, 10)), key=lambda s: abs(s - step))
    t0 = math.ceil(lo / step) * step
    return [round(t0 + i * step, 6) for i in range(int((hi - t0) / step + 1e-9) + 1)]


def ttft_segments(vals):
    """Split TTFT values (s) at the two widest gaps (> 3 s) into up to 3 segments: [(lim, ticks, weight)]."""
    v = sorted(vals)
    gaps = sorted(((v[i + 1] - v[i], i) for i in range(len(v) - 1) if v[i + 1] - v[i] > 3.0), reverse=True)[:2]
    cuts = sorted(i for _, i in gaps)
    groups, s0 = [], 0
    for i in cuts + [len(v) - 1]:
        groups.append(v[s0:i + 1])
        s0 = i + 1
    segs = []
    for gi, g in enumerate(groups):
        if gi == 0:
            lo, hi = 0.0, math.ceil(g[-1] * 1.08)
        else:
            span = max(g[-1] - g[0], 2.0)
            lo, hi = math.floor((g[0] - 0.15 * span) * 2) / 2, math.ceil((g[-1] + 0.15 * span) * 2) / 2
        tk = nice_ticks(lo, hi, 3 if gi == 0 else 2)
        if gi < len(groups) - 1:                     # no tick right at a break (labels of both sides collide)
            tk = [t for t in tk if t < hi - 0.2 * (hi - lo)]
        if gi > 0:
            tk = [t for t in tk if t > lo + 0.1 * (hi - lo)]
        segs.append(((lo, hi), [int(t) if float(t).is_integer() else t for t in tk], 3.0 if gi == 0 else 1.0))
    return segs


TTFT_SEGS = ttft_segments([float(r[f"{p}_ttft_ms"]) * 1e-3 for r in ALL for p in ("gt", "pred")])

NR = len(DATA)
W = 6.75
S, L0, RH = 1.55, 0.62, 2.22                   # panel side, first left, row height (inches)
B_LEG = 0.62                                   # space under the last row for its x labels
H = B_LEG + NR * RH - (RH - S - 0.45)
GAPP = (W - L0 - 3 * S - 0.05) / 2
fig = plt.figure(figsize=(W, H))


def rect(l, b, w, h):
    return [l / W, b / H, w / W, h / H]


def draw_cell(ax, rows, key, k, xl, yl):
    xs = list(xl)
    ax.fill_between(xs, [x * 0.8 for x in xs], [x * 1.2 for x in xs], color=GRID, alpha=0.7, lw=0, zorder=0)
    ax.plot(xs, xs, color=INK, lw=0.8, zorder=1)
    for f in (1.2, 0.8):
        ax.plot(xs, [x * f for x in xs], color=MUTED, lw=0.5, ls="--", zorder=1)
    for osl in OSLS:
        for c in CS:
            sel = [r for r in rows if r["osl"] == osl and r["c"] == c]
            if sel:
                ax.scatter([float(r[f"gt_{key}"]) * k for r in sel], [float(r[f"pred_{key}"]) * k for r in sel],
                           zorder=3, clip_on=True, **style(osl, c))
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)


def stats_text(x, y, gt, pr, tr=None):
    ape = [abs(p - g) / g * 100 for p, g in zip(pr, gt)]
    sgn = sum((p - g) / g * 100 for p, g in zip(pr, gt)) / len(gt)
    wm = sum(abs(p - g) for p, g in zip(pr, gt)) / sum(gt) * 100
    fig.text(x, y, f"MAPE {sum(ape) / len(ape):.1f}%\nwMAPE {wm:.1f}%\nbias {sgn:+.1f}%", transform=tr,
             ha="left", va="top", fontsize=6.5, color=INK, linespacing=1.25)


def broken_panel(rows, key, k, L, B):
    g = 0.05
    n = len(TTFT_SEGS)
    tot = sum(w for _, _, w in TTFT_SEGS)
    sz = [(S - (n - 1) * g) * w / tot for _, _, w in TTFT_SEGS]
    off = [sum(sz[:i]) + i * g for i in range(n)]
    for i, (xl, xt, _) in enumerate(TTFT_SEGS):
        for j, (yl, yt, _) in enumerate(TTFT_SEGS):
            ax = fig.add_axes(rect(L + off[i], B + off[j], sz[i], sz[j]))
            draw_cell(ax, rows, key, k, xl, yl)
            ax.spines["left"].set_visible(i == 0)
            ax.spines["right"].set_visible(i == n - 1)
            ax.spines["bottom"].set_visible(j == 0)
            ax.spines["top"].set_visible(j == n - 1)
            ax.set_xticks(xt if j == 0 else [])
            ax.set_yticks(yt if i == 0 else [])
            ax.tick_params(which="minor", bottom=False, left=False, top=False, right=False)
    d = 0.035                                          # break marks "//" on the outer frame at each gap
    for i in range(1, n):
        x = L + off[i] - g / 2
        for y in (B, B + S):
            for dx in (-g / 2, g / 2):
                fig.add_artist(Line2D([(x + dx - d * 0.6) / W, (x + dx + d * 0.6) / W],
                                      [(y - d) / H, (y + d) / H], color=INK, lw=0.6))
        y = B + off[i] - g / 2
        for x in (L, L + S):
            for dy in (-g / 2, g / 2):
                fig.add_artist(Line2D([(x - d) / W, (x + d) / W],
                                      [(y + dy - d * 0.6) / H, (y + dy + d * 0.6) / H], color=INK, lw=0.6))


for ri, (mname, rows) in enumerate(DATA):
    B = B_LEG + (NR - 1 - ri) * RH
    fig.text(0.02 / W, (B + S / 2) / H, mname, rotation=90, ha="left", va="center", fontsize=9, fontweight="bold")
    for pi, (key, name, unit, k, zero) in enumerate(PANELS):
        L = L0 + pi * (S + GAPP)
        gt = [float(r[f"gt_{key}"]) * k for r in rows]
        pr = [float(r[f"pred_{key}"]) * k for r in rows]
        if key == "ttft_ms":
            broken_panel(rows, key, k, L, B)
            fig.text((L + S / 2) / W, (B + S + 0.03) / H, name, ha="center", va="bottom",
                     fontsize=plt.rcParams["axes.titlesize"])
            fig.text((L + S / 2) / W, (B - 0.165) / H, f"Ground truth ({unit})", ha="center", va="top",
                     fontsize=plt.rcParams["axes.labelsize"])
            fig.text((L - 0.20) / W, (B + S / 2) / H, f"Predicted ({unit})", ha="right", va="center", rotation=90,
                     fontsize=plt.rcParams["axes.labelsize"])
            stats_text((L + 0.065) / W, (B + S - 0.065) / H, gt, pr)
            fig.text((L + S - 0.065) / W, (B + 0.065) / H, "shaded: ±20%", ha="right", va="bottom", fontsize=6,
                     color=MUTED)
            continue
        ax = fig.add_axes(rect(L, B, S, S))
        lo, hi = min(gt + pr), max(gt + pr)
        pad = 0.06 * (hi - lo)
        lo, hi = (0.0 if zero else lo - pad), hi + pad
        draw_cell(ax, rows, key, k, (lo, hi), (lo, hi))
        ax.set_xlabel(f"Ground truth ({unit})")
        ax.set_ylabel(f"Predicted ({unit})")
        ax.set_title(name, pad=3)
        stats_text(0.04, 0.96, gt, pr, tr=ax.transAxes)
        ax.text(0.96, 0.04, "shaded: ±20%", transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
                color=MUTED)

# shared legend: one entry per (OSL, c) present in any model; top row OSL 1024, bottom row OSL 2048
names = [m for m, _ in DATA]
slot = {}
for osl in OSLS:
    for c in CS:
        cnt = [sum(1 for r in rows if r["osl"] == osl and r["c"] == c) for _, rows in DATA]
        if not any(cnt):
            continue
        st = style(osl, c)
        h = Line2D([], [], ls="none", marker=st["marker"], markersize=4.6,
                   markerfacecolor=st["facecolors"], markeredgecolor=st["edgecolors"], markeredgewidth=0.8)
        slot[(osl, c)] = (h, f"c={c}: " + " / ".join(str(x) if x else "–" for x in cnt))
per_row = {osl: [slot[k] for k in sorted(slot) if k[0] == osl] for osl in OSLS}
ncol = max(len(v) for v in per_row.values())
handles, labels = [], []
for i in range(ncol):                                   # legend fills column-major -> interleave the two rows
    for osl in OSLS:
        h, lab = per_row[osl][i] if i < len(per_row[osl]) else (Line2D([], [], ls="none"), "")
        handles.append(h)
        labels.append(lab)
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.06 / H), ncol=ncol, frameon=False,
           handletextpad=0.15, columnspacing=0.8, borderaxespad=0.0, fontsize=6.0)
fig.text(0.5, -0.32 / H, f"Filled circle: OSL {OSLS[0]} (top legend row); open triangle: OSL {OSLS[-1]} (bottom legend row); "
         f"colour = concurrency c.\nNumbers = ISL points per symbol in {' / '.join(names)} (– = not in that grid); "
         f"{' + '.join(str(len(rows)) for _, rows in DATA)} cells.",
         ha="center", va="top", fontsize=6.0, color=MUTED)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}.{ext}", dpi=300)
print(f"{OUT}.pdf / .png  ({' + '.join(f'{m} {len(r)}' for m, r in DATA)} cells)")
print("TTFT segments:", [(s[0], s[1]) for s in TTFT_SEGS])
