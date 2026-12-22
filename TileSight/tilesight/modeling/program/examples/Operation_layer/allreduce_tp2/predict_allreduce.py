"""Predict ring AllReduce time for TP=g with TileSight Eq. (11) (arXiv 2607.22432, Sec. 3.6).

Eq. (11):  T_k = max_{(s,d,b) in E_k} sum_{l in P_sd} alpha_l  +  max_{l in L} beta_l * B_{l,k}
           T_c = sum_k T_k ; repeated (ring) stages: evaluate one stage and multiply by the stage count.

Ring AllReduce on g devices = reduce-scatter (g-1 stages) + all-gather (g-1 stages) = 2(g-1) stages.
In every stage, device i sends one chunk of N/g bytes to device (i+1) mod g, one direct hop per exchange.
Each direction of a PCIe link is its own l (full duplex), calibrated separately by p2p.cu.
Reduction compute is not part of Eq. (11); the paper does not add it, neither does this script.

alpha_l, beta_l from p2p.cu (cudaMemcpyPeerAsync, CUDA-event mean per copy):
  alpha_l = mean time of the latency plateau (bytes <= ALPHA_MAX_BYTES)
  beta_l  = least-squares slope of (t - alpha_l) vs bytes on bandwidth-bound sizes (bytes >= BETA_MIN_BYTES)
The paper names no probe or fit for alpha/beta; this choice is ours.

usage: python3 predict_allreduce.py p2p_gpu23.csv [--g 2] [--out pred_allreduce_tp2.csv]
"""
import argparse, csv, collections

ALPHA_MAX_BYTES = 1024
BETA_MIN_BYTES = 4 << 20

ap = argparse.ArgumentParser()
ap.add_argument("p2p_csv")
ap.add_argument("--g", type=int, default=2)
ap.add_argument("--min-bytes", type=int, default=1024)
ap.add_argument("--max-bytes", type=int, default=512 << 20)
ap.add_argument("--out", default="pred_allreduce_tp2.csv")
args = ap.parse_args()

# ---- calibrate alpha_l, beta_l per directed link ----
pts = collections.defaultdict(list)
for r in csv.DictReader(open(args.p2p_csv)):
    if r["status"] == "measured":
        pts[(int(r["src"]), int(r["dst"]))].append((int(r["bytes"]), float(r["time_us"])))

links = {}
for l, p in sorted(pts.items()):
    small = [t for n, t in p if n <= ALPHA_MAX_BYTES]
    alpha = sum(small) / len(small)
    big = [(n, t - alpha) for n, t in p if n >= BETA_MIN_BYTES]
    beta = sum(n * y for n, y in big) / sum(n * n for n, _ in big)        # us/byte, fit through origin
    links[l] = (alpha, beta)
    print(f"link {l[0]}->{l[1]}: alpha = {alpha:.3f} us, beta = {beta * 1e6:.3f} us/MB  (1/beta = {1e-3 / beta:.2f} GB/s)")
    # how well alpha + beta*n reproduces the probe itself
    errs = [abs(alpha + beta * n - t) / t for n, t in p]
    print(f"   alpha-beta fit vs probe: mean |err| {100 * sum(errs) / len(errs):.1f}%, max {100 * max(errs):.1f}%")

# ---- Eq. (11) for ring AllReduce ----
g = args.g
assert all((i, (i + 1) % g) in links for i in range(g)), "need calibrated link i -> i+1 for every ring hop"
stages = 2 * (g - 1)


def stage_time(nbytes):
    chunk = nbytes / g
    exchanges = [(i, (i + 1) % g, chunk) for i in range(g)]             # E_k: every device sends one chunk
    hop = max(links[(s, d)][0] for s, d, _ in exchanges)                # routes are one direct hop: P_sd = {(s,d)}
    load = collections.Counter()
    for s, d, b in exchanges:
        load[(s, d)] += b                                               # B_{l,k}
    ser = max(links[l][1] * b for l, b in load.items())
    return hop, ser


rows = []
n = args.min_bytes
print(f"\nring AllReduce, g={g}, {stages} stages x chunk N/{g}")
print(f"{'bytes':>11}  {'T_stage us':>10}  {'alpha':>7}  {'beta*B':>10}  {'T_pred us':>10}  {'algbw GB/s':>10}")
while n <= args.max_bytes:
    hop, ser = stage_time(n)
    t = stages * (hop + ser)
    rows.append(dict(bytes=n, g=g, stages=stages, alpha_us=hop, ser_us=ser, stage_us=hop + ser,
                     pred_us=t, algbw_gb_s=n / t / 1e3))
    print(f"{n:>11d}  {hop + ser:>10.2f}  {hop:>7.2f}  {ser:>10.2f}  {t:>10.2f}  {n / t / 1e3:>10.2f}")
    n *= 2

with open(args.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("\nwrote", args.out)
