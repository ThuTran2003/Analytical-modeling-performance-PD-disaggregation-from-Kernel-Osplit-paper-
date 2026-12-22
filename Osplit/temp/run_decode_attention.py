"""Check Operation_layer/decode_attention_latency.py (Eq. 14) against measured FA2 decode attention.

    cd /run/user/1015/tile/Osplit/temp && python3 run_decode_attention.py [spec name]

Case: one Qwen2.5-7B layer (28 q heads, 4 kv heads, d 128, bf16), batch 1, vLLM 0.19 FA2 split-KV, ctx 1K..32K,
A100-PCIE-40GB GPU 2 @ 810 MHz.  GT: gt/gt_attn_w20_n300.json (nsys, 20 warmup + 300 timed calls, median of
main + combine kernel time).

HARD-CODED HERE, NOT IN THE MODEL (temporary, until t_merge is modelled in the operation layer):
  T_MERGE_US  measured combine-kernel time per sigma: median over the sigma sweeps and the GT runs
              (TileSight/Temp/decode_attn_eq14/tmerge_table.csv).  It includes the GT points themselves.
  C0_US       constant per call for the "Eq. 14 + c0" variant: ~8 us, the intercept of main-kernel time vs KV
              tiles per CTA on the sigma sweep (6.9 / 7.8 / 7.9 us at sigma 4 / 8 / 16, c0_intercepts.csv).
Writes fig_decode_attention.{png,pdf} next to this file.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from System_layer.spec import load_spec                                         # noqa: E402
from Operation_layer.decode_attention_latency import DecodeAttention, analyze, report   # noqa: E402

T_MERGE_US = {2: 10.27, 3: 10.62, 4: 11.13, 6: 11.65, 8: 12.96, 12: 13.89, 16: 15.62, 20: 16.77, 24: 18.21,
              26: 18.88, 27: 19.58, 28: 19.78, 32: 21.41, 40: 23.61, 43: 25.89, 52: 29.17, 54: 28.26, 56: 29.95,
              64: 34.08}
C0_US = 8.0
CTX = (1024, 2048, 4096, 8192, 16384, 32768)
HQ, HKV, D = 28, 4, 128


def main():
    hw = load_spec(sys.argv[1] if len(sys.argv) > 1 else "a100_gpu2_810")
    gt = json.load(open(os.path.join(HERE, "gt", "gt_attn_w20_n300.json")))
    res = [analyze(DecodeAttention(batch=1, context_len=L, num_q_heads=HQ, num_kv_heads=HKV, head_dim=D), hw,
                   merge_time_s=lambda splits: T_MERGE_US[splits] * 1e-6) for L in CTX]
    for r in res:
        g = gt["decode_%d" % r.op.context_len]
        assert g["grid"][1] == r.num_splits, "num_splits %d != measured grid %s" % (r.num_splits, g["grid"])

    print("spec : %s\n" % hw.name)
    report(res)
    g_us = [gt["decode_%d" % L]["main_us"] + gt["decode_%d" % L]["combine_us"] for L in CTX]
    p_us = [r.total_s * 1e6 for r in res]
    c_us = [p + C0_US for p in p_us]
    err = lambda p: [100 * (a / b - 1) for a, b in zip(p, g_us)]
    wm = lambda p: 100 * sum(abs(a - b) for a, b in zip(p, g_us)) / sum(g_us)

    print("\n%-18s" % "ctx len" + "".join("%10s" % ("%dK" % (L // 1024)) for L in CTX))
    for label, v in (("predict Eq.14", p_us), ("GT (us)", g_us), ("error", err(p_us)),
                     ("predict + c0", c_us), ("error + c0", err(c_us))):
        fmt = "%+.1f%%" if label.startswith("error") else "%.2f"
        print("%-18s" % label + "".join("%10s" % (fmt % x) for x in v))
    print("\nwMAPE Eq.14 = %.1f%%   Eq.14 + c0 (%.0f us) = %.1f%%" % (wm(p_us), C0_US, wm(c_us)))
    print("main only : Eq.14 %s  vs GT %s" % (
        " ".join("%.2f" % (r.time_main_s * 1e6) for r in res),
        " ".join("%.2f" % gt["decode_%d" % L]["main_us"] for L in CTX)))
    plot(p_us, g_us, err(p_us), err(c_us), wm(p_us), wm(c_us))


def plot(pr, gt, e, ec0, wm, wmc0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter
    INK, MUTED, GRID, BLUE, ORANGE = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#2370cd", "#f47230"
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.direction": "in",
                         "ytick.direction": "in", "savefig.bbox": "tight", "pdf.fonttype": 42})
    L = list(CTX)

    def xaxis(ax):
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(L)); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticklabels(["%dK" % (l // 1024) for l in L]); ax.set_xlabel("Context length")
        ax.grid(True, which="major", color=GRID, lw=0.5); ax.set_axisbelow(True)

    fig, (a, b) = plt.subplots(1, 2, figsize=(3.25, 1.6), gridspec_kw={"wspace": 0.45})
    a.fill_between(L, pr, gt, color=BLUE, alpha=0.10, lw=0)
    a.plot(L, pr, "-", color=BLUE, lw=1.2, label="Eq. 14")
    a.plot(L, gt, "o", ms=3.6, mfc=INK, mec="white", mew=0.5, label="Measured")
    xaxis(a); a.set_yscale("log"); a.set_ylim(12, 120)
    a.yaxis.set_major_locator(FixedLocator([20, 30, 50, 100])); a.yaxis.set_minor_formatter(NullFormatter())
    a.set_yticklabels(["20", "30", "50", "100"]); a.set_ylabel(r"Time ($\mu$s)")
    a.set_title("(a) Decode attention time", pad=3); a.legend(loc="upper left", frameon=False)
    b.axhline(0, color=MUTED, lw=0.6)
    b.plot(L, e, "-o", color=BLUE, lw=1.2, ms=3.2, mec="white", mew=0.5, label="Eq. 14 (%.1f%%)" % wm)
    b.plot(L, ec0, "--s", color=ORANGE, lw=1.0, ms=2.8, mec="white", mew=0.5,
           label="Eq. 14 + $c_0$ (%.1f%%)" % wmc0)
    xaxis(b); b.set_ylim(-40, 16); b.set_yticks([-40, -30, -20, -10, 0, 10])
    b.set_ylabel("Error vs. measured (%)"); b.set_title("(b) Relative error", pad=3)
    b.legend(loc="upper left", frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, "fig_decode_attention." + ext), dpi=300)
    print("wrote", os.path.join(HERE, "fig_decode_attention.png"))


if __name__ == "__main__":
    main()
