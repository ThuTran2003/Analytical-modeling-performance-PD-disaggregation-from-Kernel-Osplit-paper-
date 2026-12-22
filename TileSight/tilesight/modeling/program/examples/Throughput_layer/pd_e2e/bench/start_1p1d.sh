#!/usr/bin/env bash
# 1P1D disaggregated Qwen3-8B on vLLM 0.19 (env vllm019): P2pNcclConnector (PUT_ASYNC) + proxy_p2p.py.
# FLASH_ATTN backend (FA2 on A100), BF16 KV, YaRN x4 (orig 32768) -> max_model_len 131072 for every cell.
#
# Usage:  ./start_1p1d.sh            (defaults below, all overridable by env)
#         ./stop_1p1d.sh
# Logs/pids go to $RUN_DIR (default ./run_<timestamp>); ./current points to the last run.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-/home/thutd/miniconda3/envs/vllm019/bin/python}
VLLM=${VLLM:-/home/thutd/miniconda3/envs/vllm019/bin/vllm}
MODEL=${MODEL:-/dev/shm/Qwen3-8B}
SERVED=${SERVED:-qwen3-8b}

P_GPU=${P_GPU:-2}; D_GPU=${D_GPU:-3}          # GPU2-GPU3 share a PCIe host bridge (PHB)
P_PORT=${P_PORT:-18100}; D_PORT=${D_PORT:-18200}
P_KV_PORT=${P_KV_PORT:-21001}; D_KV_PORT=${D_KV_PORT:-22001}
PROXY_PORT=${PROXY_PORT:-10001}; REG_PORT=${REG_PORT:-30001}

MAX_LEN=${MAX_LEN:-131072}
P_UTIL=${P_UTIL:-0.90}                        # P also holds send-side copies of KV (PUT_ASYNC queue)
D_UTIL=${D_UTIL:-0.90}                        # 0.85 gives 16.9 GiB KV < 18 GiB for one 131072-token request
D_KV_BUF=${D_KV_BUF:-2e9}                     # bytes of received KV kept on GPU; the rest spills to pinned CPU
MEM_POOL_GB=${MEM_POOL_GB:-32}                # pinned host pool for the spill
P_MNBT=${P_MNBT:-8192}; D_MNBT=${D_MNBT:-8192}  # max_num_batched_tokens = prefill chunk size
MAX_SEQS=${MAX_SEQS:-32}
NCCL_CH=${NCCL_CH:-16}
ATTN=${ATTN:-FLASH_ATTN}
EAGER=${EAGER:-0}                             # 1 -> --enforce-eager (frees CUDA-graph memory, slower decode)
HF_OVERRIDES=${HF_OVERRIDES:-'{"rope_parameters":{"rope_type":"yarn","rope_theta":1000000,"factor":4.0,"original_max_position_embeddings":32768}}'}
GPU_FREE_MIB=${GPU_FREE_MIB:-38000}           # refuse to start if a target GPU has less free memory

RUN_DIR=${RUN_DIR:-$HERE/run_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$RUN_DIR"; ln -sfn "$RUN_DIR" "$HERE/current"
export CUDA_DEVICE_ORDER=PCI_BUS_ID           # CUDA index == nvidia-smi index
# vLLM 0.19 appends 8 random chars to each request id, differently on P and D -> P2pNccl tensor ids never
# match and D waits forever. The proxy ids already carry a uuid, so randomization is not needed.
export VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1

for g in $P_GPU $D_GPU; do
  free=$(nvidia-smi -i "$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if (( free < GPU_FREE_MIB )); then
    echo "GPU$g has only ${free} MiB free (< $GPU_FREE_MIB): someone is using it. Abort."; exit 1
  fi
done
for port in $P_PORT $D_PORT $P_KV_PORT $D_KV_PORT $PROXY_PORT $REG_PORT; do
  if ss -ltn "( sport = :$port )" | grep -q LISTEN; then echo "port $port busy. Abort."; exit 1; fi
done

common=(--served-model-name "$SERVED" --dtype bfloat16 --seed 0 --tensor-parallel-size 1
        --max-model-len "$MAX_LEN" --hf-overrides "$HF_OVERRIDES"
        --attention-backend "$ATTN" --kv-cache-dtype auto
        --no-enable-prefix-caching --max-num-seqs "$MAX_SEQS")
[ "$EAGER" = 1 ] && common+=(--enforce-eager)

kvcfg() {  # role kv_port http_port buffer
  printf '{"kv_connector":"P2pNcclConnector","kv_role":"%s","kv_buffer_size":"%s","kv_port":"%s","kv_connector_extra_config":{"proxy_ip":"127.0.0.1","proxy_port":"%s","http_port":"%s","send_type":"PUT_ASYNC","nccl_num_channels":"%s","mem_pool_size_gb":"%s"}}' \
    "$1" "$4" "$2" "$REG_PORT" "$3" "$NCCL_CH" "$MEM_POOL_GB"
}

cat > "$RUN_DIR/config.env" <<EOF
date=$(date -Is) model=$MODEL served=$SERVED vllm=$($PY -c 'import vllm;print(vllm.__version__)')
P_GPU=$P_GPU D_GPU=$D_GPU P_UTIL=$P_UTIL D_UTIL=$D_UTIL D_KV_BUF=$D_KV_BUF MEM_POOL_GB=$MEM_POOL_GB
P_MNBT=$P_MNBT D_MNBT=$D_MNBT MAX_SEQS=$MAX_SEQS MAX_LEN=$MAX_LEN ATTN=$ATTN EAGER=$EAGER NCCL_CH=$NCCL_CH
HF_OVERRIDES=$HF_OVERRIDES
sm_clocks=$(nvidia-smi -i $P_GPU,$D_GPU --query-gpu=index,clocks.sm,clocks.max.sm --format=csv,noheader | tr '\n' ';')
EOF

echo "[1/3] proxy :$PROXY_PORT (register :$REG_PORT)"
setsid "$PY" "$HERE/proxy_p2p.py" --port "$PROXY_PORT" --register-port "$REG_PORT" \
  --timing-csv "$RUN_DIR/proxy_timing.csv" > "$RUN_DIR/proxy.log" 2>&1 &
echo $! > "$RUN_DIR/proxy.pid"

echo "[2/3] P on GPU$P_GPU :$P_PORT  D on GPU$D_GPU :$D_PORT"
CUDA_VISIBLE_DEVICES=$P_GPU setsid "$VLLM" serve "$MODEL" "${common[@]}" --port "$P_PORT" \
  --gpu-memory-utilization "$P_UTIL" --max-num-batched-tokens "$P_MNBT" \
  --kv-transfer-config "$(kvcfg kv_producer "$P_KV_PORT" "$P_PORT" 1e1)" > "$RUN_DIR/prefill.log" 2>&1 &
echo $! > "$RUN_DIR/prefill.pid"
CUDA_VISIBLE_DEVICES=$D_GPU setsid "$VLLM" serve "$MODEL" "${common[@]}" --port "$D_PORT" \
  --gpu-memory-utilization "$D_UTIL" --max-num-batched-tokens "$D_MNBT" \
  --kv-transfer-config "$(kvcfg kv_consumer "$D_KV_PORT" "$D_PORT" "$D_KV_BUF")" > "$RUN_DIR/decode.log" 2>&1 &
echo $! > "$RUN_DIR/decode.pid"

echo "[3/3] waiting for servers (up to 15 min)..."
for i in $(seq 1 180); do
  okp=$(curl -sf "localhost:$P_PORT/health" >/dev/null && echo 1 || echo 0)
  okd=$(curl -sf "localhost:$D_PORT/health" >/dev/null && echo 1 || echo 0)
  okx=$(curl -sf "localhost:$PROXY_PORT/health" >/dev/null && echo 1 || echo 0)
  [ "$okp$okd$okx" = 111 ] && break
  for r in prefill decode proxy; do
    kill -0 "$(cat "$RUN_DIR/$r.pid")" 2>/dev/null || { echo "$r died - tail $RUN_DIR/$r.log:"; tail -25 "$RUN_DIR/$r.log"; "$HERE/stop_1p1d.sh"; exit 1; }
  done
  sleep 5
done
[ "$okp$okd$okx" = 111 ] || { echo "timeout (P=$okp D=$okd proxy=$okx)"; exit 1; }
echo "ready. proxy http://127.0.0.1:$PROXY_PORT  run dir $RUN_DIR"
grep -hE "GPU KV cache size|Maximum concurrency|attention backend|P2pNcclEngine init" "$RUN_DIR/prefill.log" "$RUN_DIR/decode.log" | cut -c1-220 | sed 's/^/  /' || true
