#!/usr/bin/env bash
set -euo pipefail
while pgrep -u thutd -f "run_p2p_then_nccl.sh" > /dev/null; do sleep 30; done
echo "tl start $(date -u +%H:%M:%S)"
cd /run/user/1015/tile/TileSight/Temp/gemm_comm_more/gemm
/home/thutd/miniconda3/envs/tilesight/bin/python gemm_qk_tl.py 2
echo "tl done $(date -u +%H:%M:%S)"
