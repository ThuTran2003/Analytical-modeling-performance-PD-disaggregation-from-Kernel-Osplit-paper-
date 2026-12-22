"""TileSight Eq. (11) for AllGather / AllReduce / ReduceScatter / All-to-All on g GPUs, vs nccl-tests ground truth.

Eq. (11): T_k = max_{(s,d,b) in E_k} sum_{l in P_sd} alpha_l + max_l beta_l * B_{l,k};  T = sum_k T_k
Stage decomposition (N = nccl-tests size: AllGather output bytes, ReduceScatter/AllReduce per-rank input bytes,
All-to-All per-rank send bytes):
  AllGather     ring, g-1 stages,     each stage: i -> i+1 sends N/g
  ReduceScatter ring, g-1 stages,     each stage: i -> i+1 sends N/g
  AllReduce     ring, 2(g-1) stages,  each stage: i -> i+1 sends N/g  (reduce-scatter + all-gather)
  All-to-All    point-to-point, 1 stage: every i -> j (j != i) sends N/g, direct routes
alpha_l, beta_l per directed link from p2p.cu (see predict_allreduce.py for the fit).

usage: python3 predict_collectives.py   -> pred_vs_gt_collectives.csv
"""
import collections, csv, json, os, re

D = os.path.dirname(os.path.abspath(__file__))
G = 2
ALPHA_MAX_BYTES, BETA_MIN_BYTES = 1024, 4 << 20

# ---- calibrate alpha_l, beta_l (us, us/byte) per directed link from the p2p probe ----
pts = collections.defaultdict(list)
for r in csv.DictReader(open(f"{D}/p2p_gpu23.csv")):
    pts[(int(r["src"]), int(r["dst"]))].append((int(r["bytes"]), float(r["time_us"])))
LINK = {}
for l, p in pts.items():
    a = sum(t for n, t in p if n <= ALPHA_MAX_BYTES) / sum(1 for n, _ in p if n <= ALPHA_MAX_BYTES)
    big = [(n, t - a) for n, t in p if n >= BETA_MIN_BYTES]
    LINK[l] = (a, sum(n * y for n, y in big) / sum(n * n for n, _ in big))


def stage_time(exchanges):
    """Eq. (11) for one stage; exchanges = [(s, d, bytes)], each routed over the direct link (s, d)."""
    hop = max(LINK[(s, d)][0] for s, d, _ in exchanges)
    load = collections.Counter()
    for s, d, b in exchanges:
        load[(s, d)] += b
    return hop + max(LINK[l][1] * b for l, b in load.items())


def predict(op, n, g=G):
    ring = [(i, (i + 1) % g, n / g) for i in range(g)]
    if op == "all_gather" or op == "reduce_scatter":
        return (g - 1) * stage_time(ring)
    if op == "all_reduce":
        return 2 * (g - 1) * stage_time(ring)
    if op == "alltoall":
        return stage_time([(i, j, n / g) for i in range(g) for j in range(g) if i != j])
    raise ValueError(op)


# ---- ground truth (nccl-tests, out-of-place time) ----
def nccl_txt(path):
    out = {}
    for line in open(path):
        c = line.split()
        if c and c[0].isdigit() and len(c) >= 10:
            out[int(c[0])] = float(c[5])
    return out


GT = {"all_reduce": {m["bytes"]: m["time_us"] for m in json.load(open(f"{D}/nccl_tests_gpu23/results.json"))
                     ["results"][0]["measurements"] if m["placement"] == "out_of_place"}}
for op in ("all_gather", "reduce_scatter", "alltoall"):
    GT[op] = nccl_txt(f"{D}/nccl_tests_coll/{op}.txt")

rows = []
for op in ("all_gather", "all_reduce", "reduce_scatter", "alltoall"):
    for n in sorted(GT[op]):
        p, t = predict(op, n), GT[op][n]
        rows.append(dict(op=op, bytes=n, gt_us=t, pred_us=p, err_pct=100 * (p - t) / t))
with open(f"{D}/pred_vs_gt_collectives.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

for l, (a, b) in sorted(LINK.items()):
    print(f"link {l}: alpha {a:.3f} us, 1/beta {1e-3 / b:.2f} GB/s")
for op in ("all_gather", "all_reduce", "reduce_scatter", "alltoall"):
    r = [x for x in rows if x["op"] == op]
    wm = 100 * sum(abs(x["pred_us"] - x["gt_us"]) for x in r) / sum(x["gt_us"] for x in r)
    big = [x for x in r if x["bytes"] >= 32 << 20]
    wb = 100 * sum(abs(x["pred_us"] - x["gt_us"]) for x in big) / sum(x["gt_us"] for x in big)
    print(f"{op:15s} n={len(r)}  wMAPE {wm:5.1f}%  (>=32MiB {wb:5.1f}%)  err 1KiB {r[0]['err_pct']:+6.1f}%  "
          f"1MiB {[x for x in r if x['bytes'] == 1 << 20][0]['err_pct']:+6.1f}%  512MiB {r[-1]['err_pct']:+6.1f}%")
