"""Build the system spec sheet (the single hardware input of OSplit) from micro-benchmark output.

    python make_spec.py <run.py output dir> <eq14_probe output> <out.json>
    python make_spec.py ../micro_benchmark/results/a100_gpu2_810 \
                        ../micro_benchmark/results/a100_gpu2_810/eq14_probe_recorded.txt  specs/a100_gpu2_810.json

<run.py output dir>  : micro_benchmark/run.py output (metrics.csv + device.json): compute rates, DRAM / L2 bandwidth,
                       clock, launch cost.
<eq14_probe output>  : micro_benchmark/osplit_probes/eq14_probe.cu stdout: dependent-load latency (L2, DRAM) and read
                       bandwidth of one block vs number of concurrent blocks (beta_H of Eq. 14).
Lines starting with '#' in the probe file are ignored.  Every value written comes from one of these two files.
"""
import csv
import json
import os
import re
import statistics
import sys


def read_microbench(d):
    rows = list(csv.DictReader(open(os.path.join(d, "metrics.csv"))))
    one = {r["name"]: float(r["value"]) for r in rows if r["benchmark"] != "dram"}
    dram = {}
    for r in rows:
        if r["benchmark"] == "dram" and r["name"] == "dram_read_cg":
            dram.setdefault(int(r["blocks"]), []).append(float(r["value"]))
    dram_med = {b: statistics.median(v) for b, v in dram.items()}
    dev = json.load(open(os.path.join(d, "device.json")))
    return one, dram_med, dev


def read_probe(path):
    lat, bw = {}, []
    for line in open(path):
        if line.startswith("#"):
            continue
        m = re.match(r"LAT (\w+) ns_per_load=([\d.]+)", line)
        if m:
            lat[m.group(1)] = float(m.group(2))
        m = re.match(r"BW blocks=(\d+) per_block_GBps=([\d.]+)", line)
        if m:
            bw.append((int(m.group(1)), float(m.group(2))))
    assert {"l2", "dram"} <= set(lat) and bw, "probe file must have LAT l2, LAT dram and BW lines"
    return lat, sorted(bw)


def main(mb_dir, probe, out):
    one, dram_med, dev = read_microbench(mb_dir)
    lat, bw = read_probe(probe)
    best_blocks = max(dram_med, key=dram_med.get)
    spec = {
        "name": "%s @ %.0f MHz" % (dev["name"], one["sm_clock_ghz_single_cta"] * 1e3),
        "device": {
            "sm_count": dev["sm_count"],
            "l2_bytes": dev["l2_bytes"],
            "hbm_bytes": dev["total_memory_bytes"],
            "sm_clock_ghz": one["sm_clock_ghz_single_cta"],
        },
        "compute": {
            "tensor_fp16_tflops": one["tensor_gemm_fp16"],
            "cuda_fp32_tflops": one["fp32_cuda_tflops"],
            "cuda_fp16_tflops": one["fp16_cuda_tflops"],
            "cuda_fp64_tflops": one["fp64_cuda_tflops"],
            "sfu_exp2_tops": one["sfu_exp2_tops"],
        },
        "memory": {
            "dram_gbps": dram_med[best_blocks],
            "dram_gbps_blocks": best_blocks,
            "l2_gbps": one["l2_read_gbps"],
            "smem_bytes_per_cycle_per_sm": one["shared_read_bytes_per_cycle_per_sm"],
        },
        "latency": {
            "l2_load_ns": lat["l2"],
            "dram_load_ns": lat["dram"],
            "l2_load_cycles_microbench": one["l2_dependent_load_cycles"],
            "launch_host_submit_us": one["host_submit_us"],
            "launch_empty_kernel_us": one["empty_kernel_event_us"],
        },
        "beta_block": {
            "concurrent_blocks": [b for b, _ in bw],
            "gbps_per_block": [g for _, g in bw],
        },
        "sources": {
            "microbench_dir": os.path.relpath(os.path.abspath(mb_dir), os.path.dirname(os.path.abspath(out))),
            "probe_file": os.path.relpath(os.path.abspath(probe), os.path.dirname(os.path.abspath(out))),
            "dram_gbps": "median of dram_read_cg samples at the block count with the highest median",
        },
    }
    with open(out, "w") as f:
        json.dump(spec, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
