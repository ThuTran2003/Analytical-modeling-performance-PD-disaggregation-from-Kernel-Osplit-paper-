# OSplit

Layers follow the OSplit paper. Input: one spec sheet per machine (System_layer/specs/*.json). Final output (later): throughput and the chosen configuration.

| Folder | Paper | Contents |
|---|---|---|
| `micro_benchmark/` | Table 2 | copy of TileSight/micro_benchmark. Added: `osplit_probes/eq14_probe.cu` (per-block bandwidth, load latency) and `results/a100_gpu2_810/` (run.py output for GPU 2 @ 810 MHz, plus the recorded eq14_probe values) |
| `System_layer/` | input | `make_spec.py` turns micro-benchmark output into `specs/<name>.json`; `spec.py` `load_spec()` loads it for every layer |
| `Operation_layer/` | §3.4, Eq. 10-16 | `decode_attention_latency.py` (Eq. 14), `prefill_attention_latency.py` (Eq. 15). Next: GEMM, collectives |
| `Step_layer/` | Eq. 8-9 | empty |
| `Throughput_layer/` | Eq. 2-6 | empty |
| `Config_layer/` | Eq. 17-18, Alg. 1 | empty |
| `temp/` | none | check scripts and their GT copies; safe to delete |

Each operation file uses the same template as TileSight: an op description (dataclass), then `analyze(op, hw)`, then `report(results)`.

```bash
cd /run/user/1015/tile/Osplit
python3 System_layer/make_spec.py micro_benchmark/results/a100_gpu2_810 \
        micro_benchmark/results/a100_gpu2_810/eq14_probe_recorded.txt System_layer/specs/a100_gpu2_810.json
python3 Operation_layer/decode_attention_latency.py            # Eq. 14 alone, t_merge = 0 (not modelled)
/home/thutd/.venv/bin/python temp/run_decode_attention.py      # vs GT, table + fig (matplotlib)
python3 temp/run_prefill_attention.py                          # Eq. 15 vs GT prefill
```
