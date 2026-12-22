"""A100_40G arch built from one micro_benchmark/run.py output directory (metrics.csv), no hand-copied numbers.

  from calib_arch import arch_from_metrics;  arch = arch_from_metrics("calib_gpu2_1612")
  python calib_arch.py calib_gpu2_1612        # prints the mapping probe -> arch field

Mapping (probe metric -> arch field):
  clock        sm_clock_ghz_single_cta              -> base_freq, max_freq
  tensor_gemm  tensor_gemm_fp16 (cuBLASLt 8192^3)   -> fp16_tensor_flops
  l2           l2_read_gbps                          -> l2_bandwidth
  dram         dram_read_cg, max over block counts of the per-count median -> ddr_bandwidth
  fp32/fp16/fp64 *_cuda_tflops                       -> fp32/fp16/fp64_cuda_core_flops
  sfu          sfu_exp2_tops                         -> sfu_flops
Not used:
  smem shared_read_bytes_per_cycle_per_sm: the probe reports > 128 B/cycle/SM, above the A100 shared-memory
       port limit (32 banks x 4 B), so smem_bandwidth stays at 128 B/cycle/SM x SMs x measured clock.
  l2_latency, launch: the A100 arch has no field that consumes them.
"""
import collections
import csv
import os
import statistics
import sys

S = os.path.dirname(os.path.abspath(__file__))


def read_metrics(d):
    one, dram = {}, collections.defaultdict(list)
    for r in csv.DictReader(open(os.path.join(S, d, "metrics.csv"))):
        if r["benchmark"] == "dram":
            dram[(r["name"], int(r["blocks"]))].append(float(r["value"]))
        else:
            one[r["name"]] = float(r["value"])
    med = {k: statistics.median(v) for k, v in dram.items()}
    ddr_blocks, ddr = max(((b, v) for (n, b), v in med.items() if n == "dram_read_cg"), key=lambda x: x[1])
    return one, ddr, ddr_blocks


def arch_from_metrics(d):
    from tilesight.arch.a100_40g import A100_40G
    one, ddr, _ = read_metrics(d)
    a = A100_40G().set_to_microbench()
    f = one["sm_clock_ghz_single_cta"] * 1e9
    a.base_freq = a.max_freq = f
    a.fp16_tensor_flops = one["tensor_gemm_fp16"] * 1e12
    a.l2_bandwidth = one["l2_read_gbps"] * 1e9
    a.ddr_bandwidth = ddr * 1e9
    a.fp32_cuda_core_flops = one["fp32_cuda_tflops"] * 1e12
    a.fp16_cuda_core_flops = one["fp16_cuda_tflops"] * 1e12
    a.fp64_cuda_core_flops = one["fp64_cuda_tflops"] * 1e12
    a.sfu_flops = one["sfu_exp2_tops"] * 1e12
    a.smem_bandwidth = a.l1_smem_throughput_per_cycle * a.sm_count * f
    return a


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "calib_gpu2_1612"
    one, ddr, blocks = read_metrics(d)
    a = arch_from_metrics(d)
    print(f"{d}: clock {a.max_freq / 1e9:.4f} GHz | tensor {a.fp16_tensor_flops / 1e12:.2f} TFLOP/s | "
          f"L2 {a.l2_bandwidth / 1e9:.1f} GB/s | DDR {a.ddr_bandwidth / 1e9:.1f} GB/s ({blocks} blocks) | "
          f"SMEM {a.smem_bandwidth / 1e12:.2f} TB/s (probe said {one['shared_read_bytes_per_cycle_per_sm']:.0f} "
          f"B/cyc/SM, not used) | fp32 {a.fp32_cuda_core_flops / 1e12:.2f} fp16 {a.fp16_cuda_core_flops / 1e12:.2f} "
          f"fp64 {a.fp64_cuda_core_flops / 1e12:.2f} TFLOP/s | SFU {a.sfu_flops / 1e12:.3f} TOP/s")
