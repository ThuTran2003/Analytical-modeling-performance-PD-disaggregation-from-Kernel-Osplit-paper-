"""NCCL point-to-point ground truth on 2 ranks, timed like gt_allreduce.py (warmup, loop of iters ops, median of trials).
  --mode uni : rank0 -> rank1 only (one direction, same shape as the p2p.cu probe)
  --mode bi  : rank0 -> rank1 and rank1 -> rank0 at the same time (what one ring stage does)
CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc-per-node 2 gt_sendrecv.py --mode uni --out gt_send_uni.csv
"""
import argparse, csv, os, statistics

import torch
import torch.distributed as dist

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["uni", "bi"], required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--min-bytes", type=int, default=1024)
ap.add_argument("--max-bytes", type=int, default=256 << 20)
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--trials", type=int, default=5)
args = ap.parse_args()

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
peer = 1 - rank
sbuf = torch.full((args.max_bytes // 4,), float(rank + 1), device="cuda")
rbuf = torch.zeros_like(sbuf)
start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def op(s, r):
    if args.mode == "uni":
        ops = [dist.P2POp(dist.isend, s, peer)] if rank == 0 else [dist.P2POp(dist.irecv, r, peer)]
    else:
        ops = [dist.P2POp(dist.isend, s, peer), dist.P2POp(dist.irecv, r, peer)]
    for w in dist.batch_isend_irecv(ops):
        w.wait()


def timed(s, r, iters):
    dist.barrier()
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        op(s, r)
    stop.record()
    stop.synchronize()
    t = torch.tensor([start.elapsed_time(stop) * 1e3 / iters], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


rows = []
n = args.min_bytes
while n <= args.max_bytes:
    s, r = sbuf[: n // 4], rbuf[: n // 4]
    for _ in range(args.warmup):
        op(s, r)
    trials = [timed(s, r, args.iters) for _ in range(args.trials)]
    r.zero_()
    op(s, r)
    torch.cuda.synchronize()
    ok = True if (args.mode == "uni" and rank == 0) else bool((r == peer + 1).all().item())
    okt = torch.tensor([int(ok)], device="cuda")
    dist.all_reduce(okt, op=dist.ReduceOp.MIN)
    t = statistics.median(trials)
    rows.append(dict(bytes=n, mode=args.mode, time_us=t, min_us=min(trials), max_us=max(trials),
                     bw_per_dir_gb_s=n / t / 1e3, correct=bool(okt.item())))
    if rank == 0:
        print(f"{args.mode} {n:>11d} B  {t:10.2f} us  bw/dir {n / t / 1e3:6.2f} GB/s  ok={bool(okt.item())}", flush=True)
    n *= 2

if rank == 0:
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
dist.destroy_process_group()
