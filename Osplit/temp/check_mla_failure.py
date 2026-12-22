"""Check the MLA decode failure claims and draw the report figure.

    cd /run/user/1015/tile/Osplit && /home/thutd/.venv/bin/python temp/check_mla_failure.py

Reads only existing data (no GPU needed):
  temp/mla_eq14_cells.csv                                   GT main time + per-CTA t_comp / t_mem (spec, 810 MHz)
  ../TileSight/Temp/decode_gt/model_decode_matched_gpu2_3.json   TileSight prediction of the same 720 cells
  ../TileSight/Temp/decode_gt/ncu/*.ncu-rep                  hardware counters of the MLA kernel (needs ncu CLI)
  ../TileSight/Temp/attn_gqa/sweep_sigma.json                FA2 GQA decode, fixed-sigma ctx sweep
  temp/gt/gt_attn_w20_n300.json                             FA2 GQA decode GT (Qwen2.5-7B layer)
  ../TileSight/Temp/limitations/fig_limitations.py (L1A)    MLA ablation: loads only / + GEMMs / full kernel
Writes temp/fig_mla_failure.{png,pdf}.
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
SPEC = json.load(open(os.path.join(ROOT, "System_layer", "specs", "a100_gpu2_810.json")))
PEAK_SM = SPEC["compute"]["tensor_fp16_tflops"] * 1e12 / SPEC["device"]["sm_count"]   # FLOP/s per SM, microbench
CLK = SPEC["device"]["sm_clock_ghz"] * 1e9
A100_FLOP_PER_CLK_SM = 2048                      # 312 TFLOP/s dense fp16 / (108 SM x 1.41 GHz)
DQK, DV = 576, 512


def head(t):
    print("\n" + t + "\n" + "-" * len(t))


# ---------------------------------------------------------------- C1 microbench is right
head("C1  microbench tensor peak vs A100 theoretical")
c1 = PEAK_SM / CLK / A100_FLOP_PER_CLK_SM
print("microbench %.1f TFLOP/s @ %.0f MHz = %.0f FLOP/clk/SM = %.0f%% of 2048" %
      (SPEC["compute"]["tensor_fp16_tflops"], CLK / 1e6, PEAK_SM / CLK, 100 * c1))

# ---------------------------------------------------------------- join GT, spec terms, TileSight
cells = list(csv.DictReader(open(os.path.join(HERE, "mla_eq14_cells.csv"))))
ts = {tuple(r["key"]): r for r in json.load(open(os.path.join(TS, "decode_gt", "model_decode_matched_gpu2_3.json")))
      if r.get("ok")}
rows = []
for c in cells:
    tile, stg, thr = c["tile"].split()
    bh, bn = map(int, tile.split("x"))
    key = (int(c["batch"]), 64, int(c["kv"]), bh, bn, int(c["sigma"]), int(stg[1:]), int(thr[1:]))
    if key not in ts:
        continue
    kv, sig, w = key[2], key[5], int(c["waves"])
    tensor_us = 2 * bh * (kv / sig) * (DQK + DV) / PEAK_SM * 1e6          # one CTA's tensor work at microbench peak
    gt, pred = float(c["gt_main_us"]), ts[key]["main_us"]
    rows.append(dict(b=key[0], bh=bh, R=float(c["t_comp_us"]) / float(c["t_mem_us"]), gt=gt, ts=pred,
                     err=100 * (pred / gt - 1), tensor_busy=w * tensor_us / gt,
                     tc=float(c["t_comp_us"]), tm=float(c["t_mem_us"]), w=w))
print("\njoined %d / %d cells (GT GPU 2 @ 810 MHz, TileLang example_mla_decode)" % (len(rows), len(cells)))

# ---------------------------------------------------------------- C2 hardware counters
head("C2  ncu: tensor pipe busy in the MLA kernel (hardware counters)")
NCU = {"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active": "tensor pipe active %",
       "smsp__warps_active.avg.per_cycle_active": "warps per scheduler",
       "smsp__issue_active.avg.pct_of_peak_sustained_active": "scheduler issuing %",
       "smsp__average_warp_latency_per_inst_issued.ratio": "cycles per instruction"}
ncu_tensor = {}
for rep in ("b1_16x32s1t128", "b1_64x32s1t128", "b64_16x32s1t128", "b64_64x32s1t128"):
    path = os.path.join(TS, "decode_gt", "ncu", rep + ".ncu-rep")
    try:
        out = subprocess.run(["/usr/local/cuda/bin/ncu", "--import", path, "--page", "raw", "--csv"],
                             capture_output=True, text=True, timeout=120).stdout
        r = list(csv.reader(out.splitlines()))
        vals = dict(zip(r[0], r[2]))
        print("%-18s " % rep + "  ".join("%s %.1f" % (lab, float(vals[m])) for m, lab in NCU.items()))
        ncu_tensor[rep] = float(vals[list(NCU)[0]])
    except Exception as e:                       # noqa: BLE001
        print("%-18s ncu not readable here (%s)" % (rep, e))

# ---------------------------------------------------------------- C3 tensor busy from timing
head("C3  MLA: tensor busy from timing = tensor work at microbench peak / measured time")
for bh in (16, 32, 64):
    x = [r["tensor_busy"] for r in rows if r["bh"] == bh]
    print("block_H %2d: median %4.1f%%  (IQR %4.1f-%4.1f%%)" %
          (bh, 100 * st.median(x), 100 * st.quantiles(x, n=4)[0], 100 * st.quantiles(x, n=4)[2]))
print("all       : median %4.1f%%" % (100 * st.median(r["tensor_busy"] for r in rows)))

# ---------------------------------------------------------------- C4 error vs compute/memory balance
head("C4  TileSight error vs R = compute at peak / HBM load (per CTA)")
BINS = [(0, 0.5, "R<0.5"), (0.5, 1, "0.5-1"), (1, 2, "1-2"), (2, 1e9, "R>=2")]
binned = []
for lo, hi, lab in BINS:
    x = [r for r in rows if lo <= r["R"] < hi]
    e = st.mean(r["err"] for r in x)
    binned.append((lab, st.median(r["R"] for r in x), st.median(r["err"] for r in x)))
    print("%-6s n %3d  TileSight signed err %+6.1f%%  GT/TS median %.2fx" %
          (lab, len(x), e, st.median(r["gt"] / r["ts"] for r in x)))
print("all    n %3d  TileSight signed err %+6.1f%%  mean|err| %.1f%%" %
      (len(rows), st.mean(r["err"] for r in rows), st.mean(abs(r["err"]) for r in rows)))
mono = all(binned[i][2] > binned[i + 1][2] for i in range(len(binned) - 1))
print("monotone (more compute-heavy -> more under-predicted): %s" % mono)
print("same batch, by block_H (GT/TS median):")
for b in (1, 4, 16, 64):
    print("  b=%-2d " % b + "  ".join("bh%d %.2fx" % (bh, st.median(r["gt"] / r["ts"] for r in rows
                                       if r["b"] == b and r["bh"] == bh)) for bh in (16, 32, 64)))

# ---------------------------------------------------------------- C5 derated compute
head("C5  in-sample check: compute rate derated to 20% of peak (one constant fitted on this data)")
for lab, f in (("max(compute@100%, HBM)", lambda r: r["w"] * max(r["tc"], r["tm"])),
               ("max(compute@20%,  HBM)", lambda r: r["w"] * max(r["tc"] / 0.2, r["tm"]))):
    wm = 100 * sum(abs(f(r) - r["gt"]) for r in rows) / sum(r["gt"] for r in rows)
    print("%-24s wMAPE %5.1f%%" % (lab, wm))

# ---------------------------------------------------------------- C6 ablation
head("C6  MLA ablation (b4, 128 heads, kv 1024, tile 32x32 s2 t128, 32 KV tiles): where the time goes")
abl = {}
for line in open(os.path.join(TS, "limitations", "fig_limitations.py")):
    if line.startswith("L1A ="):
        abl = eval(line.split("=", 1)[1])         # noqa: S307  (literal dict in our own file)
abl["tensor_peak_us"] = 2 * 32 * 1024 * (DQK + DV) / PEAK_SM * 1e6
for k in ("model_us", "tensor_peak_us", "load_us", "gemm_us", "full_us"):
    print("%-15s %7.1f us" % (k, abl[k]))
print("loads = %.0f%% of the full kernel; GEMMs alone = %.1fx the tensor peak" %
      (100 * abl["load_us"] / abl["full_us"], abl["gemm_us"] / abl["tensor_peak_us"]))

# ---------------------------------------------------------------- C7 FA2 GQA
head("C7  FA2 GQA decode (Qwen2.5-7B layer): tensor busy and max vs sum")
sw = json.load(open(os.path.join(TS, "attn_gqa", "sweep_sigma.json")))["cases"]
fa2_tile_peak_us = 4 * 64 * 128 * 128 / PEAK_SM * 1e6   # QK + PV on the 64-row tile, 128 keys
fa2_busy = {}
for sig in sorted({c["sigma"] for c in sw.values()}):
    pts = sorted((math.ceil(c["ctx"] / 128 / sig), c["main_us"]) for c in sw.values() if c["sigma"] == sig)
    n = len(pts)
    mx, my = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / sum((p[0] - mx) ** 2 for p in pts)
    fa2_busy[sig] = fa2_tile_peak_us / slope
    print("sigma %2d (%3d CTAs): %.2f us per KV tile -> tensor busy %4.1f%%" %
          (sig, 4 * sig, slope, 100 * fa2_tile_peak_us / slope))
gt = json.load(open(os.path.join(HERE, "gt", "gt_attn_w20_n300.json")))
print("FA2 compute-side busy, sigma 2-16 (1 CTA/SM, not bandwidth-limited): median %.1f%%;"
      " sigma 1 (non-split path) and sigma>=32 (bandwidth-shared) excluded" % (100 * st.median(fa2_busy[s] for s in (2, 4, 8, 16))))
print("ctx    GT main   waves*max   waves*(sum)   (us)")
for L in (1024, 2048, 4096, 8192, 16384, 32768):
    r = analyze(DecodeAttention(batch=1, context_len=L, num_q_heads=28, num_kv_heads=4), hw)
    print("%5d  %7.2f   %9.2f   %11.2f" % (L, gt["decode_%d" % L]["main_us"], r.time_main_s * 1e6,
                                            r.num_waves * (r.time_compute_s + r.time_memory_s) * 1e6))

# ---------------------------------------------------------------- figure: compute line, load line, measured
# Left : FA2 GQA decode, one Qwen2.5-7B layer, b=1, ctx 1K..32K (vLLM FA2 split-KV, sigma from FA2 heuristic).
# Right: MLA decode (TileLang), b=64, kv=4096, sigma=4, tiles 16x32 / 32x32 / 64x32, 1 stage, 128 threads.
# compute = waves x (tensor + SFU + CUDA-core work at the microbench peak); load = waves x (KV bytes / probe bandwidth);
# measured = GT main kernel (GPU 2 @ 810 MHz).  TileSight / Eq. 14 predict roughly the upper of the two lines.
import matplotlib                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter   # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C_COMP, C_LOAD = "#257de0", "#f47230"               # categorical slots 1, 2
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "savefig.bbox": "tight", "pdf.fonttype": 42})

CTX = (1024, 2048, 4096, 8192, 16384, 32768)
fa2 = [analyze(DecodeAttention(batch=1, context_len=L, num_q_heads=28, num_kv_heads=4), hw) for L in CTX]
fa2_comp = [r.num_waves * r.time_compute_s * 1e6 for r in fa2]
fa2_load = [r.num_waves * r.time_memory_s * 1e6 for r in fa2]
fa2_meas = [gt["decode_%d" % L]["main_us"] for L in CTX]

BH = (16, 32, 64)
mla = {int(c["tile"].split("x")[0]): c for c in cells
       if c["batch"] == "64" and c["kv"] == "4096" and c["sigma"] == "4" and c["tile"].endswith("x32 s1 t128")}
mla_comp = [int(mla[h]["waves"]) * float(mla[h]["t_comp_us"]) for h in BH]
mla_load = [int(mla[h]["waves"]) * float(mla[h]["t_mem_us"]) for h in BH]
mla_meas = [float(mla[h]["gt_main_us"]) for h in BH]

head("Figure data (us)")
for L, a_, b_, m_ in zip(CTX, fa2_comp, fa2_load, fa2_meas):
    print("FA2 ctx %5d  compute %6.1f  load %6.1f  measured %6.1f" % (L, a_, b_, m_))
for h, a_, b_, m_ in zip(BH, mla_comp, mla_load, mla_meas):
    print("MLA bH  %5d  compute %6.1f  load %6.1f  measured %6.1f  measured/max %.2fx" %
          (h, a_, b_, m_, m_ / max(a_, b_)))


def panel(ax, x, comp, load, meas, xlabels, xlabel, title, note, yticks, dy=(0, 0, 0), note_at=(0.02, 0.98, "left", "top")):
    ax.plot(x, comp, "-o", color=C_COMP, lw=2, ms=4, mec="white", mew=0.8)
    ax.plot(x, load, "-s", color=C_LOAD, lw=2, ms=4, mec="white", mew=0.8)
    ax.plot(x, meas, "-o", color=INK, lw=1.2, ms=5, mec="white", mew=0.8, ls=(0, (4, 2)))
    for (vals, lab), d in zip(((comp, "compute (at peak)"), (load, "load from HBM"), (meas, "measured")), dy):
        ax.annotate(lab, (x[-1], vals[-1]), xytext=(6, d), textcoords="offset points", va="center",
                    fontsize=7, color=INK)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(x)); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels(xlabels); ax.set_xlabel(xlabel)
    ax.yaxis.set_major_locator(FixedLocator(yticks)); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticklabels([str(v) for v in yticks]); ax.set_ylim(yticks[0] * 0.85, yticks[-1] * 1.15)
    ax.set_ylabel(r"Main kernel time ($\mu$s)")
    ax.grid(True, which="major", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title, pad=4, color=INK)
    ax.text(note_at[0], note_at[1], note, transform=ax.transAxes, ha=note_at[2], va=note_at[3], fontsize=6.8, color=MUTED)


fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.75})
panel(left, list(CTX), fa2_comp, fa2_load, fa2_meas, ["%dK" % (L // 1024) for L in CTX], "Context length",
      "(a) FA2 GQA decode (Qwen2.5-7B, b=1)",
      "load is the longer line;\nmeasured follows it (+~8 us fixed cost)", [2, 5, 10, 20, 50, 100], note_at=(0.98, 0.04, "right", "bottom"))
panel(right, list(BH), mla_comp, mla_load, mla_meas, [str(h) for h in BH], "block_H (heads per CTA)",
      "(b) MLA decode (TileLang, b=64, kv=4K)",
      "bigger block_H: less KV re-read, same compute;\nmeasured runs away from both lines",
      [200, 300, 500, 1000, 2000], dy=(5, -5, 0))
right.set_xlim(13, 80); left.set_xlim(900, 37000)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "fig_mla_failure." + ext), dpi=300)
print("\nwrote", os.path.join(HERE, "fig_mla_failure.png"))
