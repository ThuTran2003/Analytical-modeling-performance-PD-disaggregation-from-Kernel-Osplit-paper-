"""Load a spec sheet (System_layer/specs/*.json, written by make_spec.py) into one object every layer reads.

    from System_layer.spec import load_spec
    hw = load_spec("a100_gpu2_810")          # name under specs/, or a path to a .json
    hw.tensor_flops_per_sm, hw.beta_block(64), hw.lat_dram_s ...
    hw.p2p_links                             # {(src, dst): (alpha_s, beta_s_per_byte)} for communication.py
All rates are in SI units (FLOP/s, B/s, s).
"""
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

SPECS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "specs")


class A100_GPU23_P2P:
    """P2P links between GPU 2 and GPU 3 (A100-PCIE-40GB, CUDA_VISIBLE_DEVICES=2,3 -> local ids 0, 1).

    Measured 2026-12-15 with micro_benchmark/src/common/p2p.cu (cudaMemcpyPeerAsync, CUDA-event mean per copy),
    Temp/allreduce_tp2/p2p_gpu23.csv. Fit per directed link (Operation_layer/communication.py):
    alpha = mean time at bytes <= 1 KiB, beta = least-squares slope of (t - alpha) vs bytes at bytes >= 4 MiB.
    """

    def __init__(self):
        self.alpha_0_1 = 2.57468004 * 1e-6           # s
        self.alpha_1_0 = 2.68392 * 1e-6              # s
        self.beta_0_1 = 7.01112321e-11               # s/byte  (1/beta = 14.26 GB/s)
        self.beta_1_0 = 6.87951191e-11               # s/byte  (1/beta = 14.54 GB/s)

    def links(self):
        return {(0, 1): (self.alpha_0_1, self.beta_0_1), (1, 0): (self.alpha_1_0, self.beta_1_0)}


class A100_GPU23_P2P_20261221:
    """P2P links GPU 2 <-> GPU 3 after the 2026-12-21 GPU re-setup (PCIe Gen4 x16, PHB, app clock 1410 MHz).

    Measured 2026-12-21 with micro_benchmark/multi_gpu.py --backend p2p (p2p.cu), 8 B .. 512 MiB, 3 runs:
    Osplit/micro_benchmark/results/a100_gpu2_20261221/{p2p,p2p_rerun2,p2p_rerun3}; per size the median of the
    3 runs (p2p_median3.csv; run 1 has one 51 us outlier at 1 KiB on 0->1), then the same fit as A100_GPU23_P2P.
    """

    def __init__(self):
        self.alpha_0_1 = 1.92724003 * 1e-6           # s
        self.alpha_1_0 = 1.92919999 * 1e-6           # s
        self.beta_0_1 = 3.96339407e-11               # s/byte  (1/beta = 25.23 GB/s)
        self.beta_1_0 = 3.96328733e-11               # s/byte  (1/beta = 25.23 GB/s)

    def links(self):
        return {(0, 1): (self.alpha_0_1, self.beta_0_1), (1, 0): (self.alpha_1_0, self.beta_1_0)}


P2P = {                                          # spec name under specs/ -> its P2P link class
    "a100_gpu2_810": A100_GPU23_P2P,
    "a100_gpu2_1410": A100_GPU23_P2P_20261221,
    "a100_gpu2_1410_1222": A100_GPU23_P2P_20261221,   # Throughput_layer/pd_e2e/calib/calib_gpu2_1410_1222 + 12-21 eq14 probe
    "a100_gpu3_1410_1222": A100_GPU23_P2P_20261221,   # Throughput_layer/pd_e2e/calib/calib_gpu3_1410_1222 + its eq14 probe (decode worker)
}


@dataclass(frozen=True)
class Spec:
    name: str
    sm_count: int
    l2_bytes: int
    hbm_bytes: int
    clock_hz: float
    tensor_flops: float          # fp16 tensor core, whole GPU
    cuda_fp32_flops: float
    cuda_fp16_flops: float
    sfu_ops: float               # exp2 per second, whole GPU
    dram_bw: float
    l2_bw: float
    lat_l2_s: float              # one dependent load that hits L2
    lat_dram_s: float            # one dependent load that misses to DRAM
    launch_s: float              # empty kernel, event to event
    beta_curve: Tuple[Tuple[int, float], ...]   # (concurrent blocks, B/s achieved by ONE block)
    p2p_links: Optional[Dict[Tuple[int, int], Tuple[float, float]]] = field(default=None, compare=False, hash=False)
    host_step_s: Optional[float] = None   # vLLM CPU time per decode step not hidden by the GPU (json latency.host_step_us)

    @property
    def tensor_flops_per_sm(self):
        return self.tensor_flops / self.sm_count

    @property
    def cuda_fp32_flops_per_sm(self):
        return self.cuda_fp32_flops / self.sm_count

    @property
    def sfu_ops_per_sm(self):
        return self.sfu_ops / self.sm_count

    def beta_block(self, p):
        """Read bandwidth one block gets when p blocks stream at once: log-p interpolation of the probe curve,
        clamped to the last measured point."""
        c = self.beta_curve
        if p <= c[0][0]:
            return c[0][1]
        for (n0, b0), (n1, b1) in zip(c, c[1:]):
            if p <= n1:
                f = math.log(p / n0) / math.log(n1 / n0)
                return b0 + f * (b1 - b0)
        return c[-1][1]


def load_spec(name_or_path):
    path = name_or_path if name_or_path.endswith(".json") else os.path.join(SPECS, name_or_path + ".json")
    p2p = P2P.get(os.path.splitext(os.path.basename(path))[0])
    s = json.load(open(path))
    d, c, m, l, b = s["device"], s["compute"], s["memory"], s["latency"], s["beta_block"]
    return Spec(
        name=s["name"], sm_count=d["sm_count"], l2_bytes=d["l2_bytes"], hbm_bytes=d["hbm_bytes"],
        clock_hz=d["sm_clock_ghz"] * 1e9,
        tensor_flops=c["tensor_fp16_tflops"] * 1e12, cuda_fp32_flops=c["cuda_fp32_tflops"] * 1e12,
        cuda_fp16_flops=c["cuda_fp16_tflops"] * 1e12, sfu_ops=c["sfu_exp2_tops"] * 1e12,
        dram_bw=m["dram_gbps"] * 1e9, l2_bw=m["l2_gbps"] * 1e9,
        lat_l2_s=l["l2_load_ns"] * 1e-9, lat_dram_s=l["dram_load_ns"] * 1e-9,
        launch_s=l["launch_empty_kernel_us"] * 1e-6,
        beta_curve=tuple((n, g * 1e9) for n, g in zip(b["concurrent_blocks"], b["gbps_per_block"])),
        p2p_links=p2p().links() if p2p else None,
        host_step_s=l["host_step_us"] * 1e-6 if l.get("host_step_us") is not None else None,
    )
