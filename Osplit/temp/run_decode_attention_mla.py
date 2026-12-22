"""Eq. 14 (Operation_layer/decode_attention_latency.py) on the DeepSeek MLA decode ground truth.

    cd /run/user/1015/tile/Osplit && python3 temp/run_decode_attention_mla.py [spec name]

GT: temp/gt/mla_decode_gt_gpu2_810.json, copied from TileSight/Temp/decode_gt/decode_gt_gpu2_3.json:
    TileLang example_mla_decode kernel (main_split / main_no_split + combine), DeepSeek MLA shard of TP = 2:
    64 q heads, 1 latent KV head (512 + 64 rope), fp16; b in {1,4,16,64}, kv in {1K,2K,4K}, sigma in {1..16},
    12 tiles (block_H x block_N x stages x threads); nsys, 20 timed calls; values of GPU 2 @ 810 MHz.
Per cell: Eq. 14 main from the spec sheet; t_merge = the MEASURED combine time of that same cell (allowed here,
temporary); total = Eq. 14 main + measured t_merge.  Eq. 14 has no term for stages or threads.
Writes temp/mla_eq14_cells.csv (every cell).
"""
import csv
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from System_layer.spec import load_spec                                                # noqa: E402
from Operation_layer.decode_attention_latency import DecodeAttention, analyze          # noqa: E402

MLA = dict(num_q_heads=64, num_kv_heads=1, head_dim=512, qk_dim=576, v_dim=512, kv_shared_latent=True,
           loads_per_kv_tile=1, bytes_per_element=2)


def main():
    hw = load_spec(sys.argv[1] if len(sys.argv) > 1 else "a100_gpu2_810")
    gt = json.load(open(os.path.join(HERE, "gt", "mla_decode_gt_gpu2_810.json")))
    rows = []
    for c in gt:
        if c.get("error") or not c.get("ok_gpu2") or c.get("sm_mhz_min_gpu2", 0) < 810:
            continue
        g = c["gpu2"]
        gt_main, gt_merge = g["main_ns"] / 1e3, g["combine_ns"] / 1e3
        op = DecodeAttention(batch=c["b"], context_len=c["kv"], block_m=c["bh"], block_n=c["bn"],
                             num_splits=c["sigma"], **MLA)
        r = analyze(op, hw, merge_time_s=lambda splits, t=gt_merge: t * 1e-6)
        grid = g["main_kernel"]["grid"]
        assert grid[0] * grid[1] * grid[2] == r.num_ctas, (c, grid, r.num_ctas)
        pred_main, pred_total, gt_total = r.time_main_s * 1e6, r.total_s * 1e6, gt_main + gt_merge
        rows.append(dict(batch=c["b"], kv=c["kv"], tile="%dx%d s%d t%d" % (c["bh"], c["bn"], c["stages"], c["threads"]),
                         sigma=r.num_splits, num_ctas=r.num_ctas, waves=r.num_waves, kv_tiles=r.kv_tiles_per_cta,
                         t_comp_us=r.time_compute_s * 1e6, t_mem_us=r.time_memory_s * 1e6,
                         t_lat_us=r.time_latency_s * 1e6, bound=r.bound_by, pred_main_us=pred_main,
                         gt_main_us=gt_main, t_merge_measured_us=gt_merge, pred_total_us=pred_total,
                         gt_total_us=gt_total, err_main_pct=100 * (pred_main / gt_main - 1),
                         err_total_pct=100 * (pred_total / gt_total - 1)))

    rows.sort(key=lambda x: (x["tile"], x["batch"], x["kv"], x["sigma"]))
    hdr = ("%-14s %3s %5s %3s %5s %3s %4s %8s %8s %8s %6s | %9s %9s | %9s | %9s %9s %8s"
           % ("tile", "b", "kv", "sig", "CTAs", "wav", "tile", "t_comp", "t_mem", "t_lat", "bound",
              "pred_main", "GT_main", "t_merge", "pred_tot", "GT_tot", "err_tot"))
    print("spec: %s   (us; t_merge = measured combine of the cell)\n" % hw.name)
    print(hdr)
    for x in rows:
        print("%-14s %3d %5d %3d %5d %3d %4d %8.2f %8.2f %8.2f %6s | %9.2f %9.2f | %9.2f | %9.2f %9.2f %+7.1f%%"
              % (x["tile"], x["batch"], x["kv"], x["sigma"], x["num_ctas"], x["waves"], x["kv_tiles"],
                 x["t_comp_us"], x["t_mem_us"], x["t_lat_us"], x["bound"], x["pred_main_us"], x["gt_main_us"],
                 x["t_merge_measured_us"], x["pred_total_us"], x["gt_total_us"], x["err_total_pct"]))
    with open(os.path.join(HERE, "mla_eq14_cells.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in x.items()} for x in rows)

    def summary(label, sel):
        s = [x for x in rows if sel(x)]
        e = [x["err_total_pct"] for x in s]
        wm = 100 * sum(abs(x["pred_total_us"] - x["gt_total_us"]) for x in s) / sum(x["gt_total_us"] for x in s)
        share = statistics.median(x["t_merge_measured_us"] / x["gt_total_us"] for x in s)
        print("%-16s n %3d | mean|err| %5.1f%% | signed %+6.1f%% | wMAPE %5.1f%% | t_merge share of GT %3.0f%%"
              % (label, len(s), statistics.mean(abs(v) for v in e), statistics.mean(e), wm, 100 * share))

    print("\nSummary (total = Eq. 14 main + measured t_merge)")
    summary("all", lambda x: True)
    for b in sorted({x["batch"] for x in rows}):
        summary("b=%d" % b, lambda x, b=b: x["batch"] == b)
    for s in sorted({x["sigma"] for x in rows}):
        summary("sigma=%d" % s, lambda x, s=s: x["sigma"] == s)
    for t in sorted({x["tile"] for x in rows}):
        summary(t, lambda x, t=t: x["tile"] == t)
    em = [x["err_main_pct"] for x in rows]
    print("\nmain only: mean|err| %.1f%%, signed %+.1f%%;  bound: %s" % (
        statistics.mean(abs(v) for v in em), statistics.mean(em),
        ", ".join("%s %d" % (k, sum(x["bound"] == k for x in rows)) for k in ("t_comp", "t_mem", "t_lat"))))
    print("per-cell table: %s" % os.path.join(HERE, "mla_eq14_cells.csv"))


if __name__ == "__main__":
    main()
