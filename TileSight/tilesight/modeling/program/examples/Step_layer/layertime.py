"""Layer time on one GPU of one data-parallel copy, OSplit Eq. (9).

    T_layer(R)   = 2 T_norm(R) + T_ATT(R) + T_FFN(R)                          (9)
    T_ATT        = T_GEMM^QKV + T_attn + T_GEMM^O + T_AR(g_t)
    T_FFN^dense  = T_GEMM^up + T_GEMM^down + T_AR(g_t)
    T_FFN^MoE    = T_AG(G) + T_RS(G) + Lambda T_exp^up + T_exp^down     (as written in the text; check the brackets)

    R   token rows of the layer: prefill R = b * I, decode R = b
    g_t TP GPUs (all-reduce group), G GPUs of the MoE dispatch (all-gather / reduce-scatter group)
    Lambda expected load of the busiest GPU relative to the mean (paper Sec. 3.4)
Kernels of a layer run one after another on each GPU, so their times add up.

Where the terms come from:
    T_AR, T_AG, T_RS     Operation_layer/communication.py (TileSight Eq. 11, from allreduce_tp2/)
    T_attn               Operation_layer/decode_attention_latency.py, prefill_attention_latency.py
    T_GEMM, T_norm, T_exp not wired yet
All times in seconds; each function takes the operation times already computed for the same R.

Run (hello world):
    python tilesight/modeling/program/examples/Step_layer/layertime.py
    python -m tilesight.modeling.program.examples.Step_layer.layertime      (from the TileSight root)
"""
import os
import sys

_EXAMPLES = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EXAMPLES not in sys.path:
    sys.path.insert(0, _EXAMPLES)

from System_layer.spec import load_spec                                                    # noqa: E402
from Operation_layer.communication import (                                                 # noqa: E402
    t_all_gather, t_all_reduce, t_reduce_scatter,
)

def attn_gemm_shapes(rows, hidden, n_q_heads, n_kv_heads, head_dim, tp=1):
    """(m, n, k) of the two GEMMs of the attention block on one GPU (vLLM llama.py / qwen3.py).

    QKV is ONE fused GEMM (QKVParallelLinear: W_q, W_k, W_v concatenated along N, column-parallel), not three:
        qkv = x @ [W_q | W_k | W_v]      m = R, k = H, n = (H_q + 2 H_kv) d_h / g_t   (Llama-3.1-8B TP1: n = 6144)
        q, k, v = qkv.split(...)          a view, no kernel
    O is row-parallel; its all-reduce over g_t follows (T_AR, none at g_t = 1):
        out = attn @ W_o                  m = R, k = H_q d_h / g_t, n = H
    KV heads per GPU = max(1, H_kv / g_t) (replicated when g_t > H_kv), OSplit Eq. (6).
    """
    hq = n_q_heads // tp
    hkv = max(1, n_kv_heads // tp)
    return {"qkv": (rows, (hq + 2 * hkv) * head_dim, hidden),
            "o": (rows, hidden, hq * head_dim)}


def t_att(t_qkv, t_attn, t_o, t_ar, t_rope=0.0, t_kv_write=0.0, t_qk_norm=0.0):
    """T_ATT on one GPU, kernels in vLLM's order (LlamaAttention.forward / Qwen3Attention.forward):

        t_qkv       fused QKV GEMM (attn_gemm_shapes["qkv"])
        t_qk_norm   Qwen3 only: per-head RMSNorm of q and k (2 kernels); 0 for Llama
        t_rope      rotary embedding, in place on q and k (1 kernel)
        t_kv_write  reshape_and_cache_flash: writes R x 2 H_kv d_h of K/V into the paged cache (inside the
                    attention op). Put it here OR as T_kv of prefill_decode_time.t_prefill, not both.
        t_attn      FlashAttention kernel (FA2 varlen on A100: causal prefill / split-KV decode)
        t_o         O GEMM (attn_gemm_shapes["o"])
        t_ar        all-reduce of R x H after O, g_t > 1 only
    The pre-attention fused_add_rms_norm is one of the 2 T_norm of Eq. (9), not part of T_ATT.
    """
    return t_qkv + t_qk_norm + t_rope + t_kv_write + t_attn + t_o + t_ar


def ffn_gemm_shapes(rows, hidden, intermediate, tp=1):
    """(m, n, k) of the two GEMMs of the dense FFN on one GPU (vLLM LlamaMLP / Qwen3MLP).

    up   = gate_up_proj: ONE fused GEMM (MergedColumnParallelLinear, W_gate | W_up along N)
           m = R, n = 2 I / g_t, k = H        (Llama-3.1-8B TP1: n = 28672; Qwen3-8B: 24576)
    down = down_proj, row-parallel, followed by the all-reduce (g_t > 1)
           m = R, n = H, k = I / g_t          (Llama-3.1-8B TP1: k = 14336)
    """
    i = intermediate // tp
    return {"up": (rows, 2 * i, hidden), "down": (rows, hidden, i)}


def t_ffn_dense(t_up, t_down, t_ar):
    """T_FFN^dense = T_GEMM^up + T_GEMM^down + T_AR(g_t). GEMMs only: the SiLU-and-mul kernel between them
    is not modeled. t_up is the fused gate_up GEMM (ffn_gemm_shapes["up"], n = 2 I / g_t)."""
    return t_up + t_down + t_ar


def t_ffn_moe(t_ag, t_rs, load_imbalance, t_up_exp, t_down_exp):
    """T_FFN^MoE = T_AG(G) + T_RS(G) + Lambda T_exp^up + T_exp^down."""
    return t_ag + t_rs + load_imbalance * t_up_exp + t_down_exp


def t_layer(t_norm, t_att_, t_ffn):
    """Eq. (9): T_layer = 2 T_norm + T_ATT + T_FFN."""
    return 2 * t_norm + t_att_ + t_ffn


def t_layer_fn(t_norm, t_att_, t_ffn):
    """T_layer as a function of (R, S) for Step_layer/prefill_decode_time.py.

    t_norm, t_att_, t_ffn: functions (R, S) -> seconds; R token rows (prefill b*ISL, decode b), S sequence length
    attention works on (prefill: ISL, decode: cache length).
    """
    return lambda R, S: t_layer(t_norm(R, S), t_att_(R, S), t_ffn(R, S))


def main():
    print("hello world")
    hw = load_spec(sys.argv[1] if len(sys.argv) > 1 else "a100_gpu2_1410")
    print("spec:", hw.name)
    links = hw.p2p_links                                   # alpha/beta stored in System_layer/spec.py
    print("p2p links:", {l: ("alpha %.2f us" % (a * 1e6), "1/beta %.2f GB/s" % (1e-9 / b)) for l, (a, b) in links.items()})
    for n in (1 << 20, 32 << 20):
        print("g=2, %3d MiB: T_AR %8.1f us  T_AG %8.1f us  T_RS %8.1f us" % (
            n >> 20, t_all_reduce(n, 2, links) * 1e6, t_all_gather(n, 2, links) * 1e6, t_reduce_scatter(n, 2, links) * 1e6))


if __name__ == "__main__":
    main()
