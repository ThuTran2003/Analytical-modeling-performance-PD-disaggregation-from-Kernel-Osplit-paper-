#!/usr/bin/env bash
# Ground truth for AllGather / ReduceScatter / All-to-All on GPU 2,3 with nccl-tests, same arguments that
# micro_benchmark/multi_gpu.py passes to all_reduce_perf (AllReduce itself: nccl_tests_gpu23/, from multi_gpu.py):
#   -b 1K -e 512M -f 2 -g 2 -t 1 -n 100 -w 10 -c 1 -d float (+ -o sum for reductions), NCCL_ALGO=Ring
# nccl-tests size convention: AllGather = total output bytes, ReduceScatter = per-rank input bytes,
# All-to-All = per-rank send bytes (N/g to each rank).
set -euo pipefail
cd "$(dirname "$0")"
NT=/run/user/1015/nccl-tests
export LD_LIBRARY_PATH=$NT/nccl_home/lib CUDA_VISIBLE_DEVICES=2,3 NCCL_ALGO=Ring
mkdir -p nccl_tests_coll
for op in all_gather reduce_scatter alltoall; do
  extra=(); [ $op = reduce_scatter ] && extra=(-o sum)
  echo "== $op"
  $NT/build/${op}_perf -b 1024 -e 536870912 -f 2 -g 2 -t 1 -n 100 -w 10 -c 1 -d float "${extra[@]}" \
    > nccl_tests_coll/$op.txt 2>&1
  grep -E "Out of bounds|Avg bus" nccl_tests_coll/$op.txt
done
