"""KV-cache write time T_kv of OSplit Eq. (7), per layer:

    T_kv(R) = (bytes read + bytes written) / B_HBM
            = (R * 2 H_kv d_h * e  +  R * 2 H_kv d_h * e) / spec.dram_bw

R    token rows whose K/V are written in this step (prefill: b * I, or the chunk size with chunked prefill)
2    K and V
H_kv KV heads on this GPU = max(1, H_kv / g_t) (OSplit Eq. 6)
d_h  head dim, e bytes per element of the KV cache (bf16: 2)
vLLM kernel: reshape_and_cache_flash reads the K/V rows produced by the QKV GEMM and writes them into the paged
cache, so each byte is read once and written once.

    python -m tilesight.modeling.program.examples.Operation_layer.kv_cache_latency      (from the TileSight root)
"""
import os
import sys

_EXAMPLES = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EXAMPLES not in sys.path:
    sys.path.insert(0, _EXAMPLES)

from System_layer.spec import load_spec                                                    # noqa: E402

DEFAULT_SPEC = "a100_gpu2_1410"


def kv_bytes(rows, n_kv_heads, head_dim, tp=1, dtype_bytes=2):
    """(bytes read, bytes written) of one layer's KV-cache write for `rows` tokens on one GPU."""
    hkv = max(1, n_kv_heads // tp)
    n = rows * 2 * hkv * head_dim * dtype_bytes
    return n, n


def t_kv(rows, n_kv_heads, head_dim, spec=DEFAULT_SPEC, tp=1, dtype_bytes=2):
    """T_kv (s) of one layer: (bytes read + bytes written) / HBM bandwidth of the spec."""
    hw = load_spec(spec) if isinstance(spec, str) else spec
    rd, wr = kv_bytes(rows, n_kv_heads, head_dim, tp, dtype_bytes)
    return (rd + wr) / hw.dram_bw


def main():
    hw = load_spec(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SPEC)
    for rows in (1, 16, 1024, 8192):            # Qwen3-8B / Llama-3.1-8B: H_kv 8, d_h 128
        print("T_kv(R=%5d, Hkv 8, d 128) = %8.2f us per layer  (%s)" % (rows, t_kv(rows, 8, 128, hw) * 1e6, hw.name))


if __name__ == "__main__":
    main()
