#!/usr/bin/env bash
# 1) fresh microbench of GPU 2 at its default clock (1410 MHz), with a bounded clock logger
# 2) Q.K^T GEMM sweep (gemm_qk.py) on GPU 2, model with that calib
set -euo pipefail
T=/run/user/1015/tile/TileSight
PY=/home/thutd/miniconda3/envs/tilesight/bin/python
CAL=calib_gpu2_1410_1223
cd "$T"
nvidia-smi -i 2 --query-gpu=index,clocks.sm,clocks.mem,clocks.max.sm,power.draw,temperature.gpu,utilization.gpu,memory.used \
  --format=csv,noheader -lms 1000 > "/run/user/1015/tmp/claude-1015/s/877166257193/scratchpad/clock_$CAL.csv" &
LOG=$!
trap 'kill $LOG 2>/dev/null || true' EXIT
echo "microbench start $(date -u +%H:%M:%S)"
CUDA_VISIBLE_DEVICES=2 $PY micro_benchmark/run.py --gpu auto --device 0 --output "Temp/$CAL"
kill $LOG 2>/dev/null || true
cp "/run/user/1015/tmp/claude-1015/s/877166257193/scratchpad/clock_$CAL.csv" "Temp/$CAL/clock_during_run.csv"
echo "microbench done $(date -u +%H:%M:%S)"
(cd Temp && $PY calib_arch.py "$CAL")
cd Temp/gemm_comm_more/gemm
$PY gemm_qk.py 2 "$CAL"
echo "gemm done $(date -u +%H:%M:%S)"
