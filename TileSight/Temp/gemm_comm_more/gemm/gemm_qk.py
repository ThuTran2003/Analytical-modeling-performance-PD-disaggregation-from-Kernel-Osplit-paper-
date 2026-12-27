"""Q.K^T GEMM (M = N = S, K = 128, fp16) with the 12 forced cuBLASLt tiles of Temp/tile_table.py, the same shape and
measurement code as the 12-15 figure (Temp/tile_table_gpu2.py), only with more sizes:
S at 8 points per octave from 1K to 32K, plus the 17 sizes of gemm_dense.py (multiples of 128).

Run on GPU 2 at its default clock (1410 MHz). Model = locked_sweep.model_us with the arch from a fresh microbench
of GPU 2 at the same clock (argv[2], e.g. calib_gpu2_1410_1223, a directory under Temp/).

Usage (tilesight env): ~/miniconda3/envs/tilesight/bin/python gemm_qk.py 2 <calib dir>
Output: tile_table_gpu2_qk_<calib>.json (resumable), runs_qk/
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

CALIB = sys.argv[2]
OUT = os.path.join(HERE, f"tile_table_gpu2_qk_{os.path.basename(CALIB.rstrip('/'))}.json")
SIZES = sorted({int(round(1024 * 2 ** (i / 8) / 128)) * 128 for i in range(41)}
               | {1280, 1536, 1792, 2560, 3072, 3584, 5120, 6144, 7168, 10240, 12288, 14336})


def clock():
    r = subprocess.run(["nvidia-smi", "-i", "2", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def main():
    assert tile_table.GPU == "2", "run as: python gemm_qk.py 2 <calib dir>"
    locked_sweep.ARCH = calib_arch.arch_from_metrics(os.path.join(TEMP, CALIB))
    tile_table.RUNS = os.path.join(HERE, "runs_qk")
    os.makedirs(tile_table.RUNS, exist_ok=True)
    out = json.load(open(OUT)) if os.path.exists(OUT) else {"gpu": 2, "calib": CALIB, "columns": tile_table.COLUMNS,
                                                             "shapes": []}
    done = {s["m"] for s in out["shapes"]}
    print(f"{len(SIZES)} sizes: {SIZES}", flush=True)
    for s in SIZES:
        if s in done:
            continue
        m, n, k = s, s, 128
        tag = "qk_d128_M%d_N%d_K%d" % (m, n, k)
        clk0 = clock()
        cb = tile_table.cublas(tag, m, n, k)
        cells = []
        for col in tile_table.COLUMNS:
            model = locked_sweep.model_us(m, n, k, col)
            c = cb.get(tuple(col))
            meas = c and c["us"]
            cells.append({"tile": col, "model_us": model, "cublas_us": meas, "cublas_kernel": c and c["kernel"],
                          "cublas_err_pct": None if not meas else (model - meas) / meas * 100})
        out["shapes"].append({"shape": tag, "kind": "qk_d128", "m": m, "n": n, "k": k, "cells": cells,
                              "clock_before": clk0, "clock_after": clock()})
        out["shapes"].sort(key=lambda x: x["m"])
        json.dump(out, open(OUT, "w"), indent=1)
        print(tag, clk0, " ".join("-" if x["cublas_err_pct"] is None else "%+.0f" % x["cublas_err_pct"]
                                  for x in cells), flush=True)


if __name__ == "__main__":
    main()
