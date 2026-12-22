"""Decode attention latency, OSplit Eq. 14.

    T_attn = ceil(sigma * b * h_kv / N_SM) * max( t_comp , v_blk / beta_H , t_lat ) + t_merge(sigma)

Template (as TileSight): kernel description -> analyze -> report
    op     = DecodeAttention(batch=1, context_len=4096, num_q_heads=28, num_kv_heads=4, head_dim=128)
    result = analyze(op, hw)                       # hw = System_layer.spec.load_spec("a100_gpu2_810")
    report([result])

Paper symbol -> variable name in this file
    sigma        num_splits                  KV splits; one CTA = one (split, kv head, sequence)
    b, h_kv      batch, num_kv_heads
    N_SM         hw.sm_count
    n_CTA        num_ctas = num_splits * batch * num_head_groups
                 num_head_groups = num_kv_heads * ceil((num_q_heads / num_kv_heads) / block_m)
                 (GQA: the q heads of a kv head fit one block_m tile -> num_kv_heads; MLA: num_q_heads / block_m)
    (waves)      num_waves = ceil(num_ctas / N_SM)
    t_comp       time_compute_s = time_tensor_s + time_sfu_s + time_cuda_s
    v_blk        kv_bytes_per_cta            K and V bytes one CTA reads
    beta_H       bandwidth_per_cta           probe bandwidth of one CTA at min(num_ctas, N_SM) concurrent CTAs
    v_blk/beta_H time_memory_s
    t_lat        time_latency_s = kv_tiles_per_cta * loads_per_kv_tile dependent loads * load_latency_s
    t_merge      time_merge_s                combine of the partial outputs: NOT MODELLED YET (0 unless given)

Work of one CTA (FA2 sm80 split-KV by default):
    keys_per_cta     = context_len / num_splits
    kv_tiles_per_cta = ceil(ceil(context_len / block_n) / num_splits)
    tensor FLOP      = 2 * block_m * keys_per_cta * (qk_dim + v_dim)   (QK^T and PV; query rows padded to block_m)
    SFU ops          = block_m * keys_per_cta exp2
    CUDA ops         = cuda_ops_per_score * block_m * keys_per_cta + v_dim * block_m
    KV bytes per key = (qk_dim + v_dim) * bytes, or qk_dim * bytes when K and V are one latent tensor (MLA)
    GQA (default)    : qk_dim = v_dim = head_dim, K and V separate, 2 dependent loads per tile (K, then V)
    MLA (DeepSeek)   : num_kv_heads = 1, qk_dim = 512 + 64 (latent + rope), v_dim = 512, kv_shared_latent = True,
                       1 dependent load round per tile (KV and K_pe issued together)
    load latency     = L2 latency if the whole KV cache fits in L2, else DRAM latency
All hardware numbers come from the spec sheet; nothing here is fitted to a measured time.
"""
import math
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass(frozen=True)
class DecodeAttention:
    """Kernel description: the attention call and the kernel configuration that runs it."""
    batch: int
    context_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int = 128
    bytes_per_element: int = 2
    block_n: int = 128                 # keys per KV tile (FA2 sm80 hdim 128 split-KV: kBlockN = 128)
    block_m: int = 64                  # MMA rows; the num_q_heads / num_kv_heads query rows are padded to it
    num_splits: Optional[int] = None   # None -> FA2 heuristic
    split_slots_per_sm: int = 2        # vLLM FA2 calls the heuristic with 2 x N_SM
    max_splits: int = 128
    cuda_ops_per_score: int = 5
    qk_dim: Optional[int] = None       # None -> head_dim
    v_dim: Optional[int] = None        # None -> head_dim
    kv_shared_latent: bool = False     # MLA: V is the first v_dim columns of the K latent, read once
    loads_per_kv_tile: int = 2


@dataclass
class DecodeAttentionResult:
    op: DecodeAttention
    num_splits: int                    # sigma
    num_ctas: int                      # n_CTA
    num_waves: int
    keys_per_cta: float
    kv_tiles_per_cta: int
    time_tensor_s: float
    time_sfu_s: float
    time_cuda_s: float
    time_compute_s: float              # t_comp
    kv_bytes_per_cta: float            # v_blk
    bandwidth_per_cta: float           # beta_H, B/s
    time_memory_s: float               # v_blk / beta_H
    load_latency_s: float
    time_latency_s: float              # t_lat
    bound_by: str                      # which of the three terms is the max
    time_main_s: float                 # num_waves * max(...)
    time_merge_s: float                # t_merge
    time_merge_source: str
    total_s: float = field(init=False)

    def __post_init__(self):
        self.total_s = self.time_main_s + self.time_merge_s


def fa2_num_splits(batch_x_heads, num_slots, num_kv_blocks, max_splits=128):
    """flash_api.cpp num_splits_heuristic."""
    if batch_x_heads >= 0.8 * num_slots:
        return 1
    max_splits = min(max_splits, num_slots, num_kv_blocks)
    ceil_div = lambda a, b: (a + b - 1) // b
    is_eligible = lambda s: s == 1 or ceil_div(num_kv_blocks, s) != ceil_div(num_kv_blocks, s - 1)
    efficiency = [0.0 if not is_eligible(s) else
                  (batch_x_heads * s / num_slots) / math.ceil(batch_x_heads * s / num_slots)
                  for s in range(1, max_splits + 1)]
    for s in range(1, max_splits + 1):
        if is_eligible(s) and efficiency[s - 1] >= 0.85 * max(efficiency):
            return s
    return 1


def merge_time_model(op, num_splits, hw):
    """t_merge(sigma) of Eq. 14.  Not modelled yet: returns None (analyze then uses 0)."""
    return None


def analyze(op: DecodeAttention, hw, merge_time_s: Optional[Callable[[int], float]] = None):
    """Eq. 14 for one decode attention call.  merge_time_s(num_splits) -> seconds overrides the merge model."""
    num_kv_blocks = math.ceil(op.context_len / op.block_n)
    qk_dim = op.qk_dim or op.head_dim
    v_dim = op.v_dim or op.head_dim
    num_head_groups = op.num_kv_heads * math.ceil(op.num_q_heads / op.num_kv_heads / op.block_m)
    num_splits = op.num_splits or fa2_num_splits(op.batch * num_head_groups, op.split_slots_per_sm * hw.sm_count,
                                                 num_kv_blocks, op.max_splits)
    num_ctas = num_splits * op.batch * num_head_groups
    num_waves = math.ceil(num_ctas / hw.sm_count)
    keys_per_cta = op.context_len / num_splits
    kv_tiles_per_cta = math.ceil(num_kv_blocks / num_splits)

    # t_comp
    tensor_flops = 2 * op.block_m * keys_per_cta * (qk_dim + v_dim)
    sfu_ops = op.block_m * keys_per_cta
    cuda_ops = op.cuda_ops_per_score * op.block_m * keys_per_cta + v_dim * op.block_m
    time_tensor_s = tensor_flops / hw.tensor_flops_per_sm
    time_sfu_s = sfu_ops / hw.sfu_ops_per_sm
    time_cuda_s = cuda_ops / hw.cuda_fp32_flops_per_sm
    time_compute_s = time_tensor_s + time_sfu_s + time_cuda_s

    # v_blk / beta_H
    kv_bytes_per_key = (qk_dim if op.kv_shared_latent else qk_dim + v_dim) * op.bytes_per_element
    kv_bytes_per_cta = keys_per_cta * kv_bytes_per_key
    bandwidth_per_cta = hw.beta_block(min(num_ctas, hw.sm_count))
    time_memory_s = kv_bytes_per_cta / bandwidth_per_cta

    # t_lat
    kv_cache_bytes = op.batch * op.context_len * op.num_kv_heads * kv_bytes_per_key
    load_latency_s = hw.lat_l2_s if kv_cache_bytes <= hw.l2_bytes else hw.lat_dram_s
    time_latency_s = kv_tiles_per_cta * op.loads_per_kv_tile * load_latency_s

    terms = {"t_comp": time_compute_s, "t_mem": time_memory_s, "t_lat": time_latency_s}
    bound_by = max(terms, key=terms.get)
    time_main_s = num_waves * terms[bound_by]

    # t_merge
    if num_splits == 1:
        time_merge_s, source = 0.0, "sigma=1, no merge"
    elif merge_time_s is not None:
        time_merge_s, source = merge_time_s(num_splits), "caller"
    else:
        modelled = merge_time_model(op, num_splits, hw)
        time_merge_s, source = (0.0, "NOT MODELLED (0)") if modelled is None else (modelled, "model")

    return DecodeAttentionResult(
        op=op, num_splits=num_splits, num_ctas=num_ctas, num_waves=num_waves, keys_per_cta=keys_per_cta,
        kv_tiles_per_cta=kv_tiles_per_cta, time_tensor_s=time_tensor_s, time_sfu_s=time_sfu_s,
        time_cuda_s=time_cuda_s, time_compute_s=time_compute_s, kv_bytes_per_cta=kv_bytes_per_cta,
        bandwidth_per_cta=bandwidth_per_cta, time_memory_s=time_memory_s, load_latency_s=load_latency_s,
        time_latency_s=time_latency_s, bound_by=bound_by, time_main_s=time_main_s, time_merge_s=time_merge_s,
        time_merge_source=source)


def report(results):
    """One column per call: the Eq. 14 terms in us."""
    us = lambda seconds: "%.2f" % (seconds * 1e6)
    rows = [
        ("context_len", lambda r: str(r.op.context_len)),
        ("batch", lambda r: str(r.op.batch)),
        ("num_splits (sigma)", lambda r: str(r.num_splits)),
        ("num_ctas / waves", lambda r: "%d/%d" % (r.num_ctas, r.num_waves)),
        ("kv_tiles_per_cta", lambda r: str(r.kv_tiles_per_cta)),
        ("t_comp (us)", lambda r: us(r.time_compute_s)),
        ("  tensor", lambda r: us(r.time_tensor_s)),
        ("  sfu", lambda r: us(r.time_sfu_s)),
        ("  cuda", lambda r: us(r.time_cuda_s)),
        ("v_blk (KiB)", lambda r: "%.1f" % (r.kv_bytes_per_cta / 1024)),
        ("beta_H (GB/s)", lambda r: "%.1f" % (r.bandwidth_per_cta / 1e9)),
        ("t_mem (us)", lambda r: us(r.time_memory_s)),
        ("t_lat (us)", lambda r: us(r.time_latency_s)),
        ("bound_by", lambda r: r.bound_by),
        ("T_main (us)", lambda r: us(r.time_main_s)),
        ("t_merge (us)", lambda r: us(r.time_merge_s)),
        ("T_attn (us)", lambda r: us(r.total_s)),
    ]
    for label, value in rows:
        print("%-20s" % label + "".join("%10s" % value(r) for r in results))
    print("t_merge source: " + ", ".join(sorted({r.time_merge_source for r in results})))


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from System_layer.spec import load_spec
    hw = load_spec(sys.argv[1] if len(sys.argv) > 1 else "a100_gpu2_810")
    print(hw.name)
    report([analyze(DecodeAttention(batch=1, context_len=L, num_q_heads=28, num_kv_heads=4), hw)
            for L in (1024, 2048, 4096, 8192, 16384, 32768)])
