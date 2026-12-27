"""TileLang GT for the same 50 sizes x 12 tiles as gemm_qk.py (Q.K^T, M = N = S, K = 128, fp16), GPU 2 at its
default clock (1410 MHz), measured with nsys exactly as Temp/tile_table.py (tile_sweep.precompile + measure,
tl_tile_kernel = example_gemm.py with stages/threads as parameters, NVTX ranges per config).

Reads  tile_table_gpu2_qk_calib_gpu2_1410_1223.json (cuBLAS GT + model, from gemm_qk.py)
Writes tile_table_gpu2_qk_1410_both.json: the same cells with tilelang_us / tilelang_threads / tilelang_err_pct added
(resumable).  Usage (tilesight env): ~/miniconda3/envs/tilesight/bin/python gemm_qk_tl.py 2
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEMP = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, TEMP)
import tile_sweep  # noqa: E402
import tile_table  # noqa: E402  (tilelang(), COLUMNS, threads_for)

SRC = os.path.join(HERE, "tile_table_gpu2_qk_calib_gpu2_1410_1223.json")
OUT = os.path.join(HERE, "tile_table_gpu2_qk_1410_both.json")


def clock():
    r = subprocess.run(["nvidia-smi", "-i", "2", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def main():
    assert tile_table.GPU == "2" and tile_sweep.GPU == "2", "run as: python gemm_qk_tl.py 2"
    data = json.load(open(OUT if os.path.exists(OUT) else SRC))
    tile_table.RUNS = os.path.join(HERE, "runs_qk_tl")
    os.makedirs(tile_table.RUNS, exist_ok=True)
    todo = [s for s in data["shapes"] if "tl_clock_before" not in s]
    tile_sweep.SHAPES = [(s["kind"], s["m"], s["n"], s["k"]) for s in todo]
    cfgs = [(bm, bn, bk, st, tile_table.threads_for(bm, bn)) for bm, bn, bk, st in tile_table.COLUMNS]
    bad = tile_sweep.precompile(cfgs)
    if bad:
        print("compile failures:", [(list(j[0]), list(j[1])) for j, _ in bad][:20], flush=True)
    for s in todo:
        clk0 = clock()
        tl = tile_table.tilelang(s["shape"], s["m"], s["n"], s["k"])
        for c in s["cells"]:
            t = tl.get(tuple(c["tile"]))
            us = t and t["us"]
            c["tilelang_us"], c["tilelang_threads"] = us, t and t["threads"]
            c["tilelang_spread_pct"] = t and t.get("spread_pct")
            c["tilelang_err_pct"] = None if not us else (c["model_us"] - us) / us * 100
        s["tl_clock_before"], s["tl_clock_after"] = clk0, clock()
        json.dump(data, open(OUT, "w"), indent=1)
        print(s["shape"], clk0, " ".join("-" if c["tilelang_err_pct"] is None else "%+.0f" % c["tilelang_err_pct"]
                                         for c in s["cells"]), flush=True)


if __name__ == "__main__":
    main()
