"""RMSNorm latency T_norm: TileSight's own rms_norm_program (examples/reductions.py), analyzed as is.

    T_norm(rows) = kernel body of rms_norm_program(rows, hidden)   [+ launch, optional]

rows = token rows that go through the norm in one step:
    decode            rows = b                               (one token per sequence)
    prefill           rows = b * I, or the chunk size with chunked prefill (max_num_batched_tokens)
    final norm (head) same rows as the layer norms: it runs on every token of the step, while lm_head
                      runs only on the last token of each sequence.
Used for the 2 norms of each layer (Eq. 9) and the final norm of T_head.

Kernel as TileSight writes it (not changed here):
    loop k  : read X, sum of squares, rsqrt    -> X read once
    loop k2 : read X again, scale, write Y     -> X read a second time (L2 hit or not: TileSight cache model)
    no residual add, no gamma: vLLM runs fused_add_rms_norm (one pass, reads and writes the residual too).
Tile as in Temp/e2e_decode/predict_e2e.py: one CTA per row (block_rows=1), block_k = min(hidden, 8192);
residency: the highest of 8, 4, 2, 1 CTAs/SM that analyze() accepts.

    python -m tilesight.modeling.program.examples.Operation_layer.norm_latency     (from the TileSight root)
"""
import functools
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 5))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import tilesight as sight                                                                  # noqa: E402
from tilesight.arch.a100_40g import A100_40G                                               # noqa: E402
from tilesight.modeling.program.examples.reductions import rms_norm_program               # noqa: E402

LAUNCH_S = 1.86e-6   # spec a100_gpu2_*: launch_empty_kernel_us (outside a CUDA graph)


@functools.lru_cache(maxsize=None)
def _default_arch():
    return A100_40G().set_to_microbench()     # NOTE: calibrated at 810 MHz (a100_40g.py set_to_microbench)


@functools.lru_cache(maxsize=None)
def _body_s(rows, hidden, dtype, arch_key):
    arch = _default_arch() if arch_key is None else arch_key
    prog = rms_norm_program(rows=rows, hidden=hidden, block_rows=1, block_k=min(hidden, 8192), dtype=dtype)
    err = None
    for res in (8, 4, 2, 1):
        try:
            r = sight.analyze(prog, arch, options=sight.Options(cache="fast"),
                              context=sight.Context(residency_overrides=(("main", res),)))
            return r.launches["main"].kernel_body_s
        except Exception as e:                # residency does not fit -> try a lower one
            err = e
    raise RuntimeError(f"rms_norm_program(rows={rows}, hidden={hidden}) could not be analyzed: {err}")


def t_norm(rows, hidden, arch=None, dtype="bf16", add_launch=False):
    """T_norm in seconds for `rows` token rows of width `hidden`. arch: TileSight arch (default A100_40G@810).

    add_launch: add one kernel launch (LAUNCH_S); leave False for decode under CUDA graphs.
    """
    if rows <= 0:
        return 0.0
    t = _body_s(int(rows), int(hidden), dtype, arch)
    return t + (LAUNCH_S if add_launch else 0.0)


def main():
    hidden = 4096                              # Qwen3-8B and Llama-3.1-8B
    print(f"T_norm, rms_norm_program, hidden={hidden}, bf16, A100_40G (810 MHz calibration)")
    for rows in (1, 8, 32, 2048, 8192):
        print(f"  rows={rows:5d}  body={t_norm(rows, hidden) * 1e6:8.2f} us")


if __name__ == "__main__":
    main()
