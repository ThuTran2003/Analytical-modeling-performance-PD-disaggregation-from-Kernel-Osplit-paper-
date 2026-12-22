# PD 1P1D e2e predictor: Qwen3-8B and Llama-3.1-8B on A100 (status 2026-12-22)

Predicts the end-to-end throughput, TTFT and TPOT of the 1P1D PD bench (`agentx/pd_1p1d`) from the GPU spec and
TileSight operation times, then compares them with the bench GT (60 cells).

## 1. Setup being predicted

| | |
|---|---|
| Model | Qwen3-8B, BF16 weights + BF16 KV, TP=1 |
| P (prefill) | GPU2, A100-PCIE-40GB, chunked prefill T_b = 8192, max_num_seqs 32 |
| D (decode) | GPU3, A100-PCIE-40GB, continuous batching, FA2, CUDA graph |
| KV transfer | P2pNccl P→D over PCIe (spec P2P 25.2 GB/s) |
| Workload | `vllm bench serve --dataset-name random --random-range-ratio 0 --ignore-eos --seed 0`: synthetic random-token prompts, exactly ISL in / OSL out (no real dataset, no prefix reuse; prefix caching off). Closed loop `--max-concurrency c`, N = max(10, 5c) requests, no warmup besides the bench's initial test request |
| Sampling | no sampling args in the bench → Qwen3 `generation_config.json`: T=0.6, top-k 20, top-p 0.95 |
| Grid | ISL 1k–128k × OSL {1024, 2048} × c {1…16} (c capped by D's KV pool) = 60 cells |
| GT | `/run/user/1015/agentx/pd_1p1d/bench/results/summary.csv` |

## 2. Model (`--strict` = only the user's Step_layer equations)

Two layers (OSplit, Sec. 3):

1. **Iteration time**, composed in `tilesight/modeling/program/examples/Step_layer/` from operation times:
   - GEMM (QKV, O, gate_up, down, lm_head): TileSight gemm_program, best tile, arch at 1410 MHz
   - Decode attention: Eq. 14 (`Operation_layer/decode_attention_latency.py`)
   - Prefill attention: Eq. 15; a chunk of q tokens after p cached tokens costs `T(p+q) − T(p)`
   - Norm: TileSight t_norm
   - **T_kv** (Eq. 7, prefill only): `(K/V bytes read + bytes written) / BW` per layer, in `Operation_layer/kv_cache_latency.py` and `Step_layer/prefill_decode_time.py: t_kv_for()`
   - **T_host** (Eq. 8, decode only): spec `latency.host_step_us` of D = **194 µs (provisional**, mean of 11 nsys cells)
   - T_samp: logits read once at HBM BW (current `t_sample()`)
   - Not included (strict): t_merge, RoPE, q/k norm, SiLU, embedding, per-kernel floor
2. **Closed-loop serving**: discrete-event simulation of the bench (P FCFS chunked prefill with 1-iteration response lag; KV transfer `α + κ·I/β`; D continuous batching; client sends the next request as soon as one finishes).

P uses the GPU2 spec and calib, D uses the GPU3 spec and calib (measured at 1410 MHz):

| | GPU2 (P) | GPU3 (D) |
|---|---|---|
| Tensor BF16 | 284 TF | 281 TF |
| DRAM | 1467 GB/s | 1466 GB/s |
| Launch | 1.75 µs | 2.35 µs |
| spec | `specs/a100_gpu2_1410_1222.json` | `specs/a100_gpu3_1410_1222.json` |
| calib | `calib/calib_gpu2_1410_1222` | `calib/calib_gpu3_1410_1222` |

Note: sustained GEMM runs into the 250 W power cap, so the clock drops to about 1200–1215 MHz.

## 3. Results (60 cells)

![pred vs GT](figures/fig_pd_e2e_pred_vs_gt_icml.png)

| | Thr | TTFT | TPOT |
|---|---|---|---|
| MAPE | 19.5% | 9.5% | 16.8% |
| wMAPE | 20.4% | 10.6% | 16.2% |
| Signed mean | +19.5% (over) | −6.6% | −16.8% (under) |
| Before T_kv + T_host (MAPE) | 21.0% | 9.6% | 17.9% |

- OSL 1024 and 2048 give nearly the same error (thr 19.4% vs 19.6%).
- Error is largest at short ctx (thr +23 to +25% at ISL ≤ 4k) and shrinks at 64k–128k (+9 to +11%).
- Every cell under-predicts TPOT. Since throughput depends mostly on TPOT, throughput is over-predicted in every cell.
- What-if, **not a result**: T_host = 2.8 ms brings thr/TPOT MAPE down to about 2.8%, but that value is fitted to GT (`report_strict_P2D3_kv_host2800.txt`).

### 3b. Llama-3.1-8B (same setup, same specs, same `--strict`)

GT: `agentx/pd_1p1d/bench/results_llama31_8b/summary.csv` (60 ok cells; 16k/2048 c=4 failed once on OOM, then rerun ok).
The model is read from `/dev/shm/Llama-3.1-8B-Instruct/config.json`: L=32, I=14336, V=128256, 32/8 heads, head_dim
128, no q/k norm. Sampling in the bench is T=0.6, top-p 0.9, no top-k. The GEMM cache is recomputed in `llama31_8b/`.

| 60 cells | Thr | TTFT | TPOT |
|---|---|---|---|
| MAPE | 18.1% | 9.4% | 16.5% |
| wMAPE | 19.6% | 8.9% | 15.9% |
| Signed mean | +18.1% | −0.9% | −16.5% |

Same pattern as Qwen3: TPOT under-predicted in every cell. Thr error by ISL is +22% (≤4k), +16% (8–16k), +12% (32k)
and +8% (64–128k).
Output: `llama31_8b/pred_strict_P2D3_kv_host194.csv` (a renamed copy of the predictor output `pred_strict_calib_gpu2_1410_1222__D_calib_gpu3_1410_1222.csv`)
and `llama31_8b/run_strict_P2D3_kv_host194.log`.

Figure: `figures/fig_pd_e2e_pred_vs_gt_icml.{pdf,png}` has one row per model. Colour = c (11 values across both
grids), marker = OSL, and one shared legend gives the ISL point count per symbol as Qwen3 / Llama.

## 4. Where the TPOT gap comes from (nsys on D)

Each decode step is about 2.8 ms shorter in the prediction than in GT:

| Part | GT vs model | Status |
|---|---|---|
| T_host (CPU time that leaves the GPU idle) | real ≈ 0.1–0.2 ms | Matches its definition. Not the source of the gap |
| Graph forward | model short by ≈ 2.2 ms (≈ 60 µs/layer, flat in ctx and b) | cuBLAS slower than TileSight, small per-layer kernels (add+norm, q/k norm, RoPE, SiLU, KV write, t_merge), gaps between kernels. **Accepted as model error** |
| Sampler | model ≈ 1 µs, GT 0.36 ms (b=1) to 0.87 ms (b=6) | **Fixable** (Sec. 5) |
| t_merge (FA2 split-KV combine) | ≈ 0.1 ms/step | Small. Runs on 1 GPU too; unrelated to TP |

## 5. Sampler (proposed, not implemented yet)

- The current `t_sample()` (logits read once at HBM BW) is right for greedy decoding. The bench uses T=0.6 + top-k 20 + top-p 0.95 (Qwen3 generation_config), which takes the expensive path.
- vLLM picks the path per step from b (the number of requests in that step's decode batch, i.e. logits rows):
  - b < 8: PyTorch sort path (sort, cumsum, softmax ×2, … about 20 kernels). GT at b=4: cumsum 277 µs, softmax 190 µs, sort 132 µs.
  - b ≥ 8: one Triton kernel, one program per row. **No GT yet.**
- Online formula: pick the path from b and the sampling params, list the kernels from the vLLM source, and compute each kernel as `t0 + bytes / BW_eff`. This needs 3 constants added to the spec: β_row ≈ 24 GB/s, t_chunk ≈ 2 µs, t0 ≈ 10.6 µs.
  - Constants derived from the spec alone come out 40–60% under GT. Measured by a one-time microbench per GPU, the error is about 5% (b < 8 path).
- Expected TPOT MAPE: about 17% → about 13%.
- **Waiting for the user's OK**: write `Operation_layer/sampler_latency.py` and microbench the 3 constants on GPU3.

## 6. Running / next

- nsys sweep on D (`agentx/pd_1p1d/bench/results_nsys`, log `sweep_nsys.log`): **18/60 cells done at 16:55 VN**, about 2.5 h left. Then `run_node_after_sweep.sh` runs automatically: node-level kernel trace on 9 cells → `results_nsys_node`.
- When it finishes:
  1. Replace the provisional `host_step_us` (194 µs) with the 60-cell mean (`results_nsys/thost_summary.csv`, from `thost_summary.py`), then rerun the predictor.
  2. Take the sampler GT for the b ≥ 8 path.
  3. Break down the ≈ 2.2 ms graph gap per kernel.

## 7. Files

Everything lives in this folder: `tilesight/modeling/program/examples/Throughput_layer/pd_e2e/`. Nothing here depends on `Temp/`.

Git: only the code (`*.py`, `bench/*.sh`), this README and `figures/` are committed. `.gitignore` keeps every `*.csv`, `*.json`, `*.txt`, `*.log` and other `*.md` of this folder local (results, GEMM caches, GT copies, model configs, calib data). A fresh clone therefore needs `calib/`, `gt/` and `models/` restored before `predict_pd_e2e.py` can run.

| Path | What |
|---|---|
| `bench/` | the GT bench, copied unchanged from `agentx/pd_1p1d` (2026-12-22): `sweep.py --model {qwen3-8b,llama31-8b}` drives `start_1p1d.sh` / `stop_1p1d.sh` / `proxy_p2p.py` (P = GPU2, D = GPU3, conda env `vllm019`, models in `/dev/shm`). Outputs go to `bench/bench/results*/`, `bench/run_*/`, `bench/current` (gitignored) |
| `predict_pd_e2e.py` | predictor: iteration model from System/Operation/Step_layer + a discrete-event sim of the closed-loop bench |
| `plot_pred_vs_gt.py` | ICML figure, one row per model, 3 panels per row; TTFT broken axes are found from the data |
| `figures/fig_pd_e2e_pred_vs_gt_icml.{pdf,png}` | the figure (Qwen3-8B + Llama-3.1-8B) |
| `qwen3_8b/`, `llama31_8b/` | `pred_strict_P2D3_kv_host194.csv` (per-cell result, incl. the decode breakdown `dc_*`), its run log, and the GEMM caches `gemm_1410mhz_calib_gpu{2,3}_1410_1222.json` |
| `qwen3_8b/report_strict_P2D3_kv_host194.txt` | per-cell table + MAPE by OSL |
| `qwen3_8b/pred_strict_P2D3_noKV_noHost.csv` | Qwen3 without T_kv / T_host (the "before" row in Sec. 3) |
| `gt/{qwen3_8b,llama31_8b}_summary.csv` | copies of the bench GT (`agentx/pd_1p1d/bench/results*/summary.csv`, 2026-12-22) |
| `models/*/config.json` | HF configs of the two models; the only model input the predictor reads |
| `calib/calib_arch.py` | builds the TileSight A100 arch from `calib/<dir>/metrics.csv` |
| `calib/calib_gpu{2,3}_1410_1222/` | micro_benchmark output at 1410 MHz (metrics, DRAM samples, clocks, sustained GEMM/DRAM, eq14 probe) |

Other files used: `System_layer/spec.py` + `specs/a100_gpu{2,3}_1410_1222.json` (from `System_layer/make_spec.py`),
`Operation_layer/{decode_attention,prefill_attention,kv_cache,lm_head,norm}_latency.py` and
`Step_layer/{layertime,prefill_decode_time}.py`.

## 8. Reproduce

```bash
cd TileSight
D=tilesight/modeling/program/examples/Throughput_layer/pd_e2e
python $D/predict_pd_e2e.py --strict --out $D/qwen3_8b             # defaults: Qwen3-8B, P = GPU2, D = GPU3, gt/
python $D/predict_pd_e2e.py --strict --out $D/llama31_8b \
    --model $D/models/Llama-3.1-8B-Instruct --gt $D/gt/llama31_8b_summary.csv
python $D/plot_pred_vs_gt.py                                       # -> figures/ (both models)
```

Defaults are `--spec a100_gpu2_1410_1222 --spec-d a100_gpu3_1410_1222 --calib-p calib_gpu2_1410_1222 --calib-d calib_gpu3_1410_1222`.
The GEMM caches in the output dir are reused, so a rerun takes about 1 min; without them TileSight analyzes 124 shapes per GPU.
Output: `pred_strict_calib_gpu2_1410_1222__D_calib_gpu3_1410_1222.csv`, kept as `pred_strict_P2D3_kv_host194.csv`.
Check on 2026-12-22: after the move, both models reproduce the committed CSVs byte for byte.

## 9. Pipeline to the inputs

1. **GT**: `bench/sweep.py --model {qwen3-8b,llama31-8b}` (same scripts as the `agentx/pd_1p1d` run that produced `gt/`). Its `bench/bench/<results dir>/summary.csv` is copied to `gt/`.
2. **Microbench** (once per GPU): `micro_benchmark/run.py` + `osplit_probes/eq14_probe.cu` → `calib/calib_gpu{2,3}_1410_1222/`.
3. **Spec**: `System_layer/make_spec.py <calib dir> <eq14 probe> specs/<name>.json`. `host_step_us` is set by hand from the D-side nsys sweep (`agentx/pd_1p1d/bench/results_nsys/thost_summary.csv`; provisional 194 µs).
4. **Prediction + figure**: Sec. 8.

History: this folder used to be `Temp/pd_e2e`. It was moved here on 2026-12-22 together with copies of its inputs (calib, GT, model configs, `calib_arch.py`). `Temp/` is not committed.
