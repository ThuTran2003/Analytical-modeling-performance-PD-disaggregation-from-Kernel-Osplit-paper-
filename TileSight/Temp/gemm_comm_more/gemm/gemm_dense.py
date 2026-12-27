"""Denser version of Temp/tile_table_gpu2.py, cuBLAS only: Q.K^T GEMM (M = N = S, K = 128, fp16), the same 12 forced
cuBLASLt tiles, S at 4 points per octave from 1K to 16K (multiples of 256) -> 17 x 12 = 204 points.
Same measurement code (tile_table.cublas: nsys, every algo id that supports the tile, fastest kept) and the same
model arch as the 12-15 figure (calib_arch.arch_from_metrics("calib_gpu2_1612")).

Usage (tilesight env): ~/miniconda3/envs/tilesight/bin/python gemm_dense.py 2
Outputs: tile_table_gpu2_dense.json, runs/ (nsys reports)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEMP = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, TEMP)
import calib_arch  # noqa: E402
import locked_sweep  # noqa: E402
import tile_table  # noqa: E402  (cublas(), COLUMNS)

CALIB = "calib_gpu2_1612"
SIZES = [1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 14336, 16384]
OUT = os.path.join(HERE, "tile_table_gpu2_dense.json")


def main():
    assert tile_table.GPU == "2", "run as: python gemm_dense.py 2"
    locked_sweep.ARCH = calib_arch.arch_from_metrics(os.path.join(TEMP, CALIB))
    tile_table.RUNS = os.path.join(HERE, "runs")
    os.makedirs(tile_table.RUNS, exist_ok=True)
    out = {"gpu": 2, "calib": CALIB, "columns": tile_table.COLUMNS, "shapes": []}
    if os.path.exists(OUT):                                   # resume
        out = json.load(open(OUT))
    done = {s["m"] for s in out["shapes"]}
    for s in SIZES:
        if s in done:
            continue
        m, n, k = s, s, 128
        tag = "qk_d128_M%d_N%d_K%d" % (m, n, k)
        cb = tile_table.cublas(tag, m, n, k)
        cells = []
        for col in tile_table.COLUMNS:
            model = locked_sweep.model_us(m, n, k, col)
            c = cb.get(col)
            meas = c and c["us"]
            cells.append({"tile": col, "model_us": model, "cublas_us": meas, "cublas_kernel": c and c["kernel"],
                          "cublas_err_pct": None if not meas else (model - meas) / meas * 100})
        out["shapes"].append({"shape": tag, "kind": "qk_d128", "m": m, "n": n, "k": k, "cells": cells})
        out["shapes"].sort(key=lambda x: x["m"])
        json.dump(out, open(OUT, "w"), indent=1)
        print(tag, " ".join("-" if x["cublas_err_pct"] is None else "%+.0f" % x["cublas_err_pct"] for x in cells),
              flush=True)


if __name__ == "__main__":
    main()
