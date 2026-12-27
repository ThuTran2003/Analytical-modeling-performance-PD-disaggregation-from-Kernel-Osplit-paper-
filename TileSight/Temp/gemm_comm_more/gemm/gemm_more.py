"""More GEMM points with the 12 forced cuBLASLt tiles of Temp/tile_table.py (cuBLAS only, GPU 2, nsys):

  qk_d128   M = N = S, K = 128      S ~8-10 points per octave, 1K-16K (multiples of 128)       42 shapes
  square    M = N = K = S           same S                                                     42 shapes
  qwen3_*   the 5 GEMMs of Qwen3-8B (TP 1): qkv (n 6144, k 4096), o (4096, 4096), gate_up (24576, 4096),
            down (4096, 12288), lm_head (151936, 4096); M = 16, 32, ..., 16384                55 shapes

Model: locked_sweep.model_us (TileSight gemm_program, fp16, same tile/stages) with the arch calibrated on GPU 2 at
1410 MHz (calib_gpu2_1410_1222): the GPU runs at its default 1395-1410 MHz now. The 12-15 figure was measured with
GPU 2 locked at 810 MHz and modelled with calib_gpu2_1612 (810 MHz); those numbers are not mixed in here.
Shapes already measured by gemm_dense.py (same GPU/clock/code) reuse its cuBLAS times.

Usage (tilesight env): ~/miniconda3/envs/tilesight/bin/python gemm_more.py 2
Output: tile_table_gpu2_more.json (resumable), runs/
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEMP = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, TEMP)
import calib_arch  # noqa: E402
import locked_sweep  # noqa: E402
import tile_table  # noqa: E402  (cublas(), COLUMNS)

CALIB = "calib_gpu2_1410_1222"
OUT = os.path.join(HERE, "tile_table_gpu2_more.json")
DENSE = os.path.join(HERE, "tile_table_gpu2_dense.json")
S8 = sorted({int(round(1024 * 2 ** (i / 8) / 128)) * 128 for i in range(33)}
            | {1792, 2560, 3072, 3584, 5120, 6144, 7168, 10240, 12288, 14336})    # + every size of gemm_dense.py
M_LIST = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
QWEN = {"qkv": (6144, 4096), "o": (4096, 4096), "gate_up": (24576, 4096), "down": (4096, 12288),
        "lm_head": (151936, 4096)}
SHAPES = ([("qk_d128", s, s, 128) for s in S8] + [("square", s, s, s) for s in S8]
          + [("qwen3_" + nm, m, n, k) for nm, (n, k) in QWEN.items() for m in M_LIST])


def clock():
    r = subprocess.run(["nvidia-smi", "-i", "2", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def main():
    assert tile_table.GPU == "2", "run as: python gemm_more.py 2"
    locked_sweep.ARCH = calib_arch.arch_from_metrics(os.path.join(TEMP, CALIB))
    tile_table.RUNS = os.path.join(HERE, "runs")
    os.makedirs(tile_table.RUNS, exist_ok=True)
    out = json.load(open(OUT)) if os.path.exists(OUT) else {"gpu": 2, "calib": CALIB, "columns": tile_table.COLUMNS,
                                                             "shapes": []}
    done = {s["shape"] for s in out["shapes"]}
    reuse = {}
    if os.path.exists(DENSE):
        reuse = {s["shape"]: {tuple(c["tile"]): c for c in s["cells"]} for s in json.load(open(DENSE))["shapes"]}
    for kind, m, n, k in SHAPES:
        tag = "%s_M%d_N%d_K%d" % (kind, m, n, k)
        if tag in done:
            continue
        clk0 = clock()
        if tag in reuse:
            cb = {t: {"us": c["cublas_us"], "kernel": c["cublas_kernel"]} for t, c in reuse[tag].items()}
            src = "gemm_dense"
        else:
            try:
                cb = tile_table.cublas(tag, m, n, k)
            except Exception as e:                                   # keep going, record the failure
                print(tag, "FAILED", str(e)[-300:], flush=True)
                cb = {}
            src = "measured"
        cells = []
        for col in tile_table.COLUMNS:
            model = locked_sweep.model_us(m, n, k, col)
            c = cb.get(tuple(col))
            meas = c and c["us"]
            cells.append({"tile": col, "model_us": model, "cublas_us": meas, "cublas_kernel": c and c["kernel"],
                          "cublas_err_pct": None if not meas else (model - meas) / meas * 100})
        out["shapes"].append({"shape": tag, "kind": kind, "m": m, "n": n, "k": k, "cells": cells, "source": src,
                              "clock_before": clk0, "clock_after": clock()})
        json.dump(out, open(OUT, "w"), indent=1)
        print(tag, src, clk0, " ".join("-" if x["cublas_err_pct"] is None else "%+.0f" % x["cublas_err_pct"]
                                       for x in cells), flush=True)


if __name__ == "__main__":
    main()
