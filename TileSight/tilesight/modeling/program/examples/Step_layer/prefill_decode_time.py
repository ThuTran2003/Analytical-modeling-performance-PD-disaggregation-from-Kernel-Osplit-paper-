"""Prefill and decode iteration times, OSplit Eq. (7)-(8).

    tau_PF = L * (T_layer(b*I, I) + T_kv) + T_head(rows=b*I, b) + T_samp(b)               (7)
    tau_DC = L *  T_layer(b,   S)         + T_head(rows=b,   b) + T_samp(b) (+) T_host     (8)
    S      = I + O/2 * (1 + c_O^2)                                                         (5a), c_O = 0 -> (5b)

T_kv is the per-layer KV-cache write, so it repeats L times: (bytes read + bytes written of K/V) / HBM bandwidth
(Operation_layer/kv_cache_latency.py). Eq. (8) has no T_kv. T_samp in (7): vLLM's prefill worker also
samples the first token of each prompt (the paper leaves it out; it is tiny next to a prefill).
S is the MEAN KV length over a request's decode (the cache grows I -> I+O), not I: decode attention reads S.

T_host (+): "add" = paper Eq. (8), host time on top of the GPU time; "floor" = with async scheduling the CPU
prepares step n+1 while the GPU runs step n, so the step takes max(GPU, host) (paper's GB300 mode).
T_samp = b x V x logits_bytes / dram_bw: one read of the logits at HBM bandwidth (lower bound; the sampler
makes several fp32 passes and launches eager kernels, to be checked against Temp/sampler_gt).

t_layer is a function (R, S) -> seconds (Step_layer/layertime.py: t_layer_fn): R token rows of the layer,
S the sequence length attention works on (prefill: the prompt I; decode: the mean cache length S).
Prefill and decode pass their own t_layer, since prefill and decode attention are different kernels.
All other t_* arguments are seconds already computed for the same step.
"""
import os
import sys
import warnings

_EXAMPLES = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EXAMPLES not in sys.path:
    sys.path.insert(0, _EXAMPLES)

from Step_layer.layertime import t_layer_fn                                                 # noqa: E402,F401

from Operation_layer.communication import t_all_reduce, t_all_gather, t_reduce_scatter          # noqa: E402,F401
from Operation_layer.norm_latency import t_norm                                                # noqa: E402,F401
from Operation_layer.lm_head_latency import t_head_computation, model_dims                     # noqa: E402,F401
from Operation_layer.kv_cache_latency import t_kv                                              # noqa: E402,F401
from System_layer.spec import load_spec                                                        # noqa: E402,F401

DEFAULT_SPEC = "a100_gpu2_1410"


def t_host(spec=DEFAULT_SPEC):
    """vLLM's CPU time per decode step not hidden by the GPU (s), from the spec (json latency.host_step_us).

    Not measured yet for a spec -> 0.0 with a warning, so a prediction without it is visibly incomplete.
    """
    hw = load_spec(spec) if isinstance(spec, str) else spec
    if hw.host_step_s is None:
        warnings.warn(f"spec {hw.name}: latency.host_step_us not measured, T_host = 0", stacklevel=2)
        return 0.0
    return hw.host_step_s


def mean_cache_len(isl, osl, cv_osl=0.0):
    """Eq. (5a): mean KV length a decode step sees, S = I + O/2 (1 + c_O^2). Fixed-length outputs: c_O = 0."""
    return isl + osl / 2.0 * (1.0 + cv_osl ** 2)


def t_decode(batch_size, S, num_layer, t_layer, t_head, t_samp, t_host_s, host_mode="add"):
    """Eq. (8): one decode step, b sequences of mean cache length S."""
    gpu = num_layer * t_layer(batch_size, S) + t_head + t_samp
    if host_mode == "add":
        return gpu + t_host_s
    if host_mode == "floor":
        return max(gpu, t_host_s)
    raise ValueError(f"host_mode {host_mode!r}: 'add' or 'floor'")


def t_prefill(batch_size, ISL, num_layer, t_layer, t_kv, t_head, t_samp=0.0):
    """Eq. (7): one prefill iteration over b prompts of ISL tokens."""
    return num_layer * (t_layer(batch_size * ISL, ISL) + t_kv) + t_head + t_samp


def t_head_collective(batch_size, vocab, tp, links, dtype_bytes=2):
    """All-gather of the vocab-parallel logits: b x V x dtype_bytes in total (nccl-tests AllGather output size)."""
    return t_all_gather(batch_size * vocab * dtype_bytes, tp, links) if tp > 1 else 0.0


def t_head(t_norm_s, t_comp_s, t_coll_s):
    """T_head = T_norm(final norm) + T_lm_head + T_logits_gather."""
    return t_norm_s + t_comp_s + t_coll_s


def t_head_for(model_dir, batch_size, rows, tp=1, spec=DEFAULT_SPEC):
    """T_head (s) of one step.

    rows       tokens through the final norm: decode b, prefill b * ISL (or the chunk size)
    batch_size sequences in the step: lm_head runs on one row (last token) per sequence
    tp         TP group size g; lm_head is vocab-parallel, so each GPU computes V / g logits
    """
    H, V, dt = model_dims(model_dir)                       # config.json: hidden_size, vocab_size, torch_dtype
    links = load_spec(spec).p2p_links if tp > 1 else None
    return t_head(t_norm(rows, H, dtype=dt),
                  t_head_computation(batch_size, H, V, tp=tp, dtype=dt),
                  t_head_collective(batch_size, V, tp, links))


def t_sample(batch_size, vocab, spec=DEFAULT_SPEC, logits_bytes=2):
    """T_samp (s): read the b x V logits once at HBM bandwidth (bf16 lm_head output -> 2 bytes)."""
    hw = load_spec(spec) if isinstance(spec, str) else spec
    return batch_size * vocab * logits_bytes / hw.dram_bw


def t_kv_for(model_dir, rows, tp=1, spec=DEFAULT_SPEC):
    """T_kv (s) of one layer for `rows` prefill tokens (b * I, or the chunk), from the model's config.json."""
    import json
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    d = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    return t_kv(rows, cfg["num_key_value_heads"], d, spec, tp)


def t_samp_for(model_dir, batch_size, spec=DEFAULT_SPEC):
    """T_samp (s) of one step. The sampler works on the gathered full-vocab logits, so V is not split by TP."""
    _, V, _ = model_dims(model_dir)
    return t_sample(batch_size, V, spec)


def main():
    # smoke test with dummy per-operation times (1 us each), not a prediction
    one = lambda R, S: 1e-6                                                                   # noqa: E731
    layer = t_layer_fn(one, one, one)                                                         # 2*1 + 1 + 1 = 4 us
    S = mean_cache_len(1024, 1024)
    print("tau_PF(b=4, ISL=1024, L=32) = %.1f us" % (t_prefill(4, 1024, 32, layer, 1e-6, 3e-6, 1e-6) * 1e6))
    print("tau_DC(b=4, S=%d, L=32)    = %.1f us" % (S, t_decode(4, S, 32, layer, 3e-6, 1e-6, 1e-6) * 1e6))
    # T_head, T_samp, T_host with the real operation models (A100_40G, TP=1)
    for name, d in (("Qwen3-8B", "/dev/shm/Qwen3-8B"), ("Llama-3.1-8B", "/dev/shm/Llama-3.1-8B-Instruct")):
        print("%s T_head decode b=8: %.1f us | prefill b=1 ISL=8192: %.1f us | T_samp b=1/8/16: %s us" % (
            name, t_head_for(d, 8, 8) * 1e6, t_head_for(d, 1, 8192) * 1e6,
            "/".join("%.2f" % (t_samp_for(d, b) * 1e6) for b in (1, 8, 16))))
    print("T_host = %.1f us" % (t_host() * 1e6))


if __name__ == "__main__":
    main()
