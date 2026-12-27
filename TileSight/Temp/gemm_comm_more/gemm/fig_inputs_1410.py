"""Input-coverage figure for fig_parity_gpu2_1410_drop4_icml: which (tile, S) pairs were measured.

Rows = 12 forced tile configs (block_m x block_n x block_k / stages), cols = 50 input sizes S.
Cell colour: measured by cuBLAS and TileLang | TileLang only (no cuBLAS kernel for that tile at that S) |
tile dropped from the figure.  Fixed parameters are printed in the header.
Usage: python3 fig_inputs_1410.py   ->  fig_inputs_gpu2_1410_icml.{pdf,png}
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

D = os.path.dirname(os.path.abspath(__file__))
INK, MUTED = "#191919", "#666666"
C_BOTH, C_TL, C_DROP = "#1a66bd", "#a9cdf5", "#e4e4e4"
DROP = {(128, 64, 64, 3), (128, 64, 32, 6), (128, 128, 32, 4), (64, 128, 64, 3)}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8.5})

d = json.load(open(f"{D}/tile_table_gpu2_qk_1410_both.json"))
S = [s["m"] for s in d["shapes"]]
tiles = [tuple(c["tile"]) for c in d["shapes"][0]["cells"]]
tiles = [t for t in tiles if t not in DROP] + [t for t in tiles if t in DROP]   # kept first, dropped at bottom
cell = {(s["m"], tuple(c["tile"])): c for s in d["shapes"] for c in s["cells"]}

fig, ax = plt.subplots(figsize=(7.2, 3.6))
n_cb = n_tl = 0
for i, t in enumerate(tiles):
    for j, m in enumerate(S):
        c = cell[(m, t)]
        if t in DROP:
            col = C_DROP
        elif c["cublas_us"]:
            col = C_BOTH; n_cb += 1; n_tl += 1
        else:
            col = C_TL; n_tl += 1
        ax.add_patch(plt.Rectangle((j + 0.06, i + 0.08), 0.88, 0.84, color=col, lw=0))
    kept = sum(1 for m in S if t not in DROP and cell[(m, t)]["cublas_us"])
    lab = f"{t[0]}×{t[1]}×{t[2]} / s{t[3]}"
    ax.text(-0.6, i + 0.5, lab, ha="right", va="center", color=MUTED if t in DROP else INK, fontsize=7.5)
    ax.text(len(S) + 0.6, i + 0.5, "dropped" if t in DROP else f"{kept} / 50", ha="left", va="center",
            color=MUTED, fontsize=7)
ax.axhline(8, color=INK, lw=0.6)
ax.set_xlim(-0.2, len(S) + 0.2); ax.set_ylim(len(tiles), 0)
ticks = [j for j, m in enumerate(S) if m & (m - 1) == 0]          # powers of two
ax.set_xticks([j + 0.5 for j in ticks]); ax.set_xticklabels([f"{S[j]//1024}K" for j in ticks])
ax.set_yticks([]); ax.tick_params(axis="x", length=0, pad=2)
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_xlabel(f"Input size $S$ ({len(S)} values, ~8 per octave, multiples of 128)", color=INK)
ax.text(len(S) + 0.6, -0.4, "cuBLAS pts", ha="left", va="bottom", color=MUTED, fontsize=7)
ax.text(-0.6, -0.4, "Tile (bm×bn×bk / stages)", ha="right", va="bottom", color=MUTED, fontsize=7)

fig.suptitle("Inputs: GEMM $C = QK^{\\top}$,  $M = N = S$,  $K = 128$,  fp16 in / fp32 accumulate,  "
             "A100-PCIe-40GB @ 1410 MHz", y=0.985, fontsize=9.5, color=INK)
ax.legend(handles=[Patch(color=C_BOTH, label=f"cuBLAS + TileLang measured ({n_cb} pts)"),
                   Patch(color=C_TL, label=f"TileLang only, no cuBLAS kernel ({n_tl - n_cb} pts)"),
                   Patch(color=C_DROP, label="tile dropped (4 × 50)")],
          loc="upper center", bbox_to_anchor=(0.5, 1.21), ncol=3, frameon=False, fontsize=7.5, handlelength=1.2)
fig.text(0.5, 0.005, f"Total in figure: cuBLAS {n_cb} points, TileLang {n_tl} points  (8 tiles × 50 sizes, "
         "nsys-measured; prediction = TileSight, arch from microbench calib_gpu2_1410_1223)",
         ha="center", va="bottom", fontsize=7, color=MUTED)
fig.subplots_adjust(left=0.17, right=0.91, top=0.79, bottom=0.17)
for ext in ("pdf", "png"):
    fig.savefig(f"{D}/fig_inputs_gpu2_1410_icml.{ext}", dpi=300)
print(f"{D}/fig_inputs_gpu2_1410_icml.png", n_cb, n_tl)
