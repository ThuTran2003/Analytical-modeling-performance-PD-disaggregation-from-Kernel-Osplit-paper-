"""ICML single-column figure: why decode-attention prediction fails for MLA on A100.

    cd /run/user/1015/tile/Osplit && /home/thutd/.venv/bin/python temp/fig_a100_mla_failure.py

(a) Tensor-core active cycles (% of elapsed SM cycles):
      GEMM microbench  = measured fp16 tensor peak / A100 theoretical (2048 FLOP/clk/SM) at 810 MHz
      FA2/GQA decode   = tensor work at microbench peak / measured time per KV tile, sigma 2..16 sweep (timing)
      MLA decode       = ncu sm__pipe_tensor_cycles_active, b1 tile 64x32 s1 t128 (hardware counter)
(b) TileSight error of the main attention kernel, cells split by which term is longer per CTA
    (compute at microbench peak vs KV load at probe bandwidth, Eq. 14 terms):
      FA2/GQA: Qwen2.5-7B layer, b=1, ctx 1K..32K, TileSight with the fixed FA2 setup (pred_fa2fix main)
      MLA    : TileLang example_mla_decode, 720 cells, TileSight with the kernel's setup (matched)
All on A100-PCIE-40GB GPU 2 @ 810 MHz.  Writes temp/fig_a100_mla_failure.{png,pdf}.
"""
import csv
import json
import math
import os
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TS = os.path.join(os.path.dirname(ROOT), "TileSight", "Temp")
sys.path.insert(0, ROOT)
from System_layer.spec import load_spec                                         # noqa: E402
from Operation_layer.decode_attention_latency import DecodeAttention, analyze   # noqa: E402

hw = load_spec("a100_gpu2_810")
spec = json.load(open(os.path.join(ROOT, "System_layer", "specs", "a100_gpu2_810.json")))
PEAK_SM = spec["compute"]["tensor_fp16_tflops"] * 1e12 / spec["device"]["sm_count"]
CLK = spec["device"]["sm_clock_ghz"] * 1e9

# ------------------------------------------------------------------ (a) tensor active
util_bench = 100 * PEAK_SM / CLK / 2048
sw = json.load(open(os.path.join(TS, "attn_gqa", "sweep_sigma.json")))["cases"]
tile_peak_us = 4 * 64 * 128 * 128 / PEAK_SM * 1e6
fa2 = []
for sig in (2, 4, 8, 16):
    pts = [(math.ceil(c["ctx"] / 128 / sig), c["main_us"]) for c in sw.values() if c["sigma"] == sig]
    mx, my = st.mean(p[0] for p in pts), st.mean(p[1] for p in pts)
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    fa2.append(100 * tile_peak_us / slope)
util_fa2 = st.median(fa2)
rep = os.path.join(TS, "decode_gt", "ncu", "b1_64x32s1t128.ncu-rep")
out = subprocess.run(["/usr/local/cuda/bin/ncu", "--import", rep, "--page", "raw", "--csv"],
                     capture_output=True, text=True, timeout=120).stdout
r = list(csv.reader(out.splitlines()))
util_mla = float(dict(zip(r[0], r[2]))["sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"])
print("tensor active: microbench %.1f%%  FA2 %.1f%% (sigma 2-16: %s)  MLA %.1f%% (ncu)" %
      (util_bench, util_fa2, ", ".join("%.1f" % v for v in fa2), util_mla))

# ------------------------------------------------------------------ (b) error by dominant term
gq = {int(x["ctx_len"]): x for x in csv.DictReader(open(os.path.join(TS, "attn_gqa", "pred_vs_gt_attn.csv")))
      if x["phase"] == "decode"}
pred = json.load(open(os.path.join(TS, "attn_gqa", "pred_attn.json")))["pred"]
fa2_pts = {"load": [], "compute": []}
for L in (1024, 2048, 4096, 8192, 16384, 32768):
    e = analyze(DecodeAttention(batch=1, context_len=L, num_q_heads=28, num_kv_heads=4), hw)
    kind = "compute" if e.time_compute_s > e.time_memory_s else "load"
    err = 100 * (pred["decode_%d" % L]["fa2fix"]["launches"]["main"] / float(gq[L]["gt_main_us"]) - 1)
    fa2_pts[kind].append(err)
    print("FA2 ctx %5d  %-7s  TileSight main err %+6.1f%%" % (L, kind, err))

cells = list(csv.DictReader(open(os.path.join(HERE, "mla_eq14_cells.csv"))))
ts = {tuple(x["key"]): x for x in json.load(open(os.path.join(TS, "decode_gt", "model_decode_matched_gpu2_3.json")))
      if x.get("ok")}
mla_pts = {"load": [], "compute": []}
for c in cells:
    tile, stg, thr = c["tile"].split()
    bh, bn = map(int, tile.split("x"))
    key = (int(c["batch"]), 64, int(c["kv"]), bh, bn, int(c["sigma"]), int(stg[1:]), int(thr[1:]))
    kind = "compute" if float(c["t_comp_us"]) > float(c["t_mem_us"]) else "load"
    mla_pts[kind].append(100 * (ts[key]["main_us"] / float(c["gt_main_us"]) - 1))
for k in ("load", "compute"):
    q = st.quantiles(mla_pts[k], n=4)
    print("MLA %-7s n %3d  median %+6.1f%%  IQR %+.1f..%+.1f%%" % (k, len(mla_pts[k]), st.median(mla_pts[k]), q[0], q[2]))

# ------------------------------------------------------------------ figure
import matplotlib                                     # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C_COMP, C_LOAD = "#257de0", "#f47230"                 # categorical slots 1, 2
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(3.25, 1.55), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.55})


def style(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)


# (a)
vals = [util_bench, util_fa2, util_mla]
bars = a.bar(range(3), vals, width=0.62, color=C_COMP)
bars[1].set_hatch("////"); bars[1].set_facecolor("#9fc5f0"); bars[1].set_edgecolor(C_COMP); bars[1].set_linewidth(0)
for i, v in enumerate(vals):
    a.text(i, v + 2.5, "%.0f%%" % v if i < 2 else "%.1f%%" % v, ha="center", va="bottom", color=INK, fontsize=6.5)
a.set_xticks(range(3)); a.set_xticklabels(["GEMM\nbench", "FA2\nGQA", "MLA"], color=INK)
a.set_ylim(0, 112); a.set_yticks([0, 25, 50, 75, 100])
a.set_ylabel("Tensor core active (%)")
a.set_title("(a) Tensor utilisation", pad=3, color=INK)
style(a)

# (b)
groups = [("FA2\nGQA", fa2_pts), ("MLA", mla_pts)]
w = 0.36
for gi, (_, pts) in enumerate(groups):
    for k, off, col in (("load", -w / 2, C_LOAD), ("compute", w / 2, C_COMP)):
        v = pts[k]
        x = gi + off
        b.bar(x, st.median(v), width=w * 0.92, color=col, label=None)
        if len(v) >= 8:
            q = st.quantiles(v, n=4)
            b.plot([x, x], [q[0], q[2]], color=INK, lw=0.8)
        else:
            b.scatter([x] * len(v), v, s=7, color=INK, zorder=3, lw=0)
        med = st.median(v)
        b.text(x, -6 if med > 0 else 3, "n=%d" % len(v) if len(v) < 100 else "n=\n%d" % len(v), ha="center", va="top" if med > 0 else "bottom",
               fontsize=5, color=MUTED)
b.axhline(0, color=MUTED, lw=0.6)
b.set_xticks(range(2)); b.set_xticklabels([g for g, _ in groups], color=INK)
b.set_xlim(-0.55, 1.55); b.set_ylim(-90, 40); b.set_yticks([-80, -60, -40, -20, 0, 20, 40])
b.set_ylabel("TileSight error (%)")
b.set_title("(b) Error by longer term", pad=3, color=INK)
from matplotlib.patches import Patch                  # noqa: E402
b.legend(handles=[Patch(color=C_LOAD, label="load longer"), Patch(color=C_COMP, label="compute longer")],
         loc="lower left", frameon=False, handlelength=1.0, handletextpad=0.4, borderaxespad=0.1)
style(b)

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "fig_a100_mla_failure." + ext), dpi=300)
print("wrote", os.path.join(HERE, "fig_a100_mla_failure.png"))
