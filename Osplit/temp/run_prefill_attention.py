"""Check Operation_layer/prefill_attention_latency.py (Eq. 15) against measured FA2 prefill attention.

    cd /run/user/1015/tile/Osplit && python3 temp/run_prefill_attention.py [spec name]

Case: one Qwen2.5-7B layer (28 q heads, 4 kv heads, d 128, bf16), batch 1, causal, vLLM 0.19 FA2
(flash_fwd_splitkv_kernel, tile 64 x 128, 128 threads), prompt 1K..32K, A100 GPU 2 @ 810 MHz.
GT: gt/gt_attn_w20_n300.json, prefill_<I>.main_us (nsys, median).  Nothing hard-coded here.
Tile = the one the kernel launches (fa2_tile: 64 x 128), checked below against the measured grid.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from System_layer.spec import load_spec                                                     # noqa: E402
from Operation_layer.prefill_attention_latency import PrefillAttention, analyze, report    # noqa: E402
import math                                                                                  # noqa: E402

CTX = (1024, 2048, 4096, 8192, 16384, 32768)


def main():
    hw = load_spec(sys.argv[1] if len(sys.argv) > 1 else "a100_gpu2_810")
    gt = json.load(open(os.path.join(HERE, "gt", "gt_attn_w20_n300.json")))
    g = [gt["prefill_%d" % L]["main_us"] for L in CTX]
    res = [analyze(PrefillAttention(batch=1, prompt_len=L, num_q_heads=28, num_kv_heads=4), hw) for L in CTX]
    for L, r in zip(CTX, res):
        grid = gt["prefill_%d" % L]["grid"]
        assert grid[0] == math.ceil(L / r.block_m), "block_m %d does not match measured grid %s" % (r.block_m, grid)
    print("spec : %s\n" % hw.name)
    report(res)
    p = [r.total_s * 1e6 for r in res]
    print("\n%-16s" % "ctx len" + "".join("%11s" % ("%dK" % (L // 1024)) for L in CTX))
    print("%-16s" % "predict (us)" + "".join("%11.1f" % x for x in p))
    print("%-16s" % "GT (us)" + "".join("%11.1f" % x for x in g))
    print("%-16s" % "error" + "".join("%11s" % ("%+.1f%%" % (100 * (a / b - 1))) for a, b in zip(p, g)))
    print("\nwMAPE Eq.15 = %.1f%%" % (100 * sum(abs(a - b) for a, b in zip(p, g)) / sum(g)))


if __name__ == "__main__":
    main()
