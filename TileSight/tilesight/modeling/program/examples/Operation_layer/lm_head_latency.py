"""lm_head latency T_head_computation: TileSight's own gemm_program (Operation_layer/gemm.py), analyzed as is.

    logits (b x V/g) = h_norm (b x H) @ W_lm^T (H x V/g)   ->   gemm_program(m=b, n=V/g, k=H)

Only shapes are needed, no tensor data:
    m = b       sequences in the step: one row per sequence (the last token), in prefill as well as decode
    k = H       config.json hidden_size
    n = V / g   config.json vocab_size split over the TP group g (vLLM ParallelLMHead is vocab-parallel)
    dtype       config.json torch_dtype (bfloat16 -> "bf16")
Tile: the library kernel (cuBLAS) is approximated by the best TileSight tile of a candidate set, and the
residency (CTAs/SM) is estimated from smem and registers, both as in Temp/e2e_decode/predict_e2e.py
(released analyze() has no occupancy derivation).

    python -m tilesight.modeling.program.examples.Operation_layer.lm_head_latency    (from the TileSight root)
"""
import functools
import json
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 5))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import tilesight as sight                                                                  # noqa: E402
from tilesight.arch.a100_40g import A100_40G                                               # noqa: E402
from tilesight.modeling.program.examples.Operation_layer.gemm import gemm_program          # noqa: E402

DTYPES = {"bfloat16": "bf16", "float16": "fp16"}
SMEM_PER_SM, SMEM_PER_CTA_MAX = 167936, 163 * 1024     # A100: 164 KiB/SM usable, 163 KiB per CTA


def model_dims(model_dir):
    """(H, V, dtype) from the model's config.json."""
    c = json.load(open(os.path.join(model_dir, "config.json")))
    return c["hidden_size"], c["vocab_size"], DTYPES[c.get("torch_dtype", "bfloat16")]


@functools.lru_cache(maxsize=None)
def _default_arch():
    return A100_40G().set_to_microbench()     # NOTE: calibrated at 810 MHz (a100_40g.py set_to_microbench)


def _residency(bm, bn, bk, stages, threads=256, esize=2):
    smem = (bm * bk + bk * bn) * esize * stages
    if smem > SMEM_PER_CTA_MAX:
        return 0
    by_smem = SMEM_PER_SM // (smem + 1024)
    regs = min(255, bm * bn // threads + 40)              # fp32 accumulators per thread + ~40 for addresses
    regs_per_warp = (regs * 32 + 255) // 256 * 256
    by_regs = (65536 // regs_per_warp) // (threads // 32)
    return max(1, min(by_smem, by_regs, 2048 // threads, 32))


def _candidates(m):
    for bm in (16, 32, 64, 128):
        if bm > 16 and bm >= 2 * max(m, 16):              # no tile far taller than M
            continue
        for bn in (64, 128, 256):
            for bk in (32, 64):
                for st in (2, 3, 4):
                    r = _residency(bm, bn, bk, st)
                    if r:
                        yield bm, bn, bk, st, r


@functools.lru_cache(maxsize=None)
def _best(m, n, k, dtype, arch_key):
    arch = _default_arch() if arch_key is None else arch_key
    opts = sight.Options(cache="fast", ii_mode="periodic_best")
    best = None
    for bm, bn, bk, st, r in _candidates(m):
        prog = gemm_program(m=m, n=n, k=k, block_m=bm, block_n=bn, block_k=bk, stages=st, dtype=dtype)
        res = sight.analyze(prog, arch, options=opts, context=sight.Context(residency_overrides=(("main", r),)))
        t = res.launches["main"].kernel_body_s
        if best is None or t < best[0]:
            best = (t, (bm, bn, bk, st, r))
    return best


def t_head_computation(batch_size, hidden, vocab, tp=1, arch=None, dtype="bf16"):
    """lm_head GEMM time (s) on one GPU: m = batch_size, n = vocab / tp, k = hidden."""
    if batch_size <= 0:
        return 0.0
    return _best(int(batch_size), -(-int(vocab) // tp), int(hidden), dtype, arch)[0]


def best_tile(batch_size, hidden, vocab, tp=1, arch=None, dtype="bf16"):
    """(block_m, block_n, block_k, stages, residency) chosen for the same call."""
    return _best(int(batch_size), -(-int(vocab) // tp), int(hidden), dtype, arch)[1]


def main():
    for name, d in (("Qwen3-8B", "/dev/shm/Qwen3-8B"), ("Llama-3.1-8B", "/dev/shm/Llama-3.1-8B-Instruct")):
        H, V, dt = model_dims(d)
        print(f"{name}: H={H} V={V} {dt}, A100_40G (810 MHz calibration), weight {H * V * 2 / 1e9:.3f} GB")
        for b in (1, 8, 32):
            t = t_head_computation(b, H, V, dtype=dt)
            print(f"  b={b:3d}  T_lm_head={t * 1e6:8.1f} us  tile={best_tile(b, H, V, dtype=dt)}")


if __name__ == "__main__":
    main()
