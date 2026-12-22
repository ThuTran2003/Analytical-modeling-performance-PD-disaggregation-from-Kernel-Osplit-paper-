"""Ground truth: NCCL AllReduce on g ranks, timed like nccl-tests all_reduce_perf (the repo's multi_gpu.py call:
-d float -o sum -w 10 -n 100): warmup, then `iters` back-to-back ops between two CUDA events, time = elapsed / iters.
Repeated `trials` times; reported = median over trials of the max over ranks.

CUDA_VISIBLE_DEVICES=2,3 NCCL_ALGO=Ring torchrun --nproc-per-node 2 gt_allreduce.py --out gt.csv
"""
import argparse, csv, os, statistics

import torch
import torch.distributed as dist

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--dtype", default="float32")
ap.add_argument("--min-bytes", type=int, default=1024)
ap.add_argument("--max-bytes", type=int, default=512 << 20)
ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--trials", type=int, default=5)
args = ap.parse_args()

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
world = dist.get_world_size()
dtype = getattr(torch, args.dtype)
esize = torch.tensor([], dtype=dtype).element_size()
buf = torch.zeros(args.max_bytes // esize, dtype=dtype, device="cuda")
start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def timed(x, iters):
    dist.barrier()
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        dist.all_reduce(x)
    stop.record()
    stop.synchronize()
    t = torch.tensor([start.elapsed_time(stop) * 1e3 / iters], device="cuda")  # us per op
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


rows = []
n = args.min_bytes
while n <= args.max_bytes:
    x = buf[: n // esize]
    x.zero_()  # sum of zeros stays finite over all timed ops
    for _ in range(args.warmup):
        dist.all_reduce(x)
    trials = [timed(x, args.iters) for _ in range(args.trials)]
    x.fill_(rank + 1)  # correctness: one op -> sum_{r} (r+1)
    dist.all_reduce(x)
    ok = bool((x == world * (world + 1) / 2).all().item())
    t = statistics.median(trials)
    rows.append(dict(bytes=n, dtype=args.dtype, world=world, iters=args.iters, time_us=t,
                     min_us=min(trials), max_us=max(trials), algbw_gb_s=n / t / 1e3, correct=ok))
    if rank == 0:
        print(f"{n:>11d} B  {t:10.2f} us  [{min(trials):.2f}, {max(trials):.2f}]  algbw {n / t / 1e3:6.2f} GB/s  ok={ok}",
              flush=True)
    n *= 2

if rank == 0:
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
dist.destroy_process_group()
