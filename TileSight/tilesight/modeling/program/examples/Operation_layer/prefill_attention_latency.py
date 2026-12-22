"""Prefill attention latency, OSplit Eq. 15.

    T_attn^PF = waves * [ T1 + (J_eff - 1) * max(T2 - T1, u_max) + T_qo ]

Template (as TileSight and decode_attention_latency.py):
    op     = PrefillAttention(batch=1, prompt_len=4096, num_q_heads=28, num_kv_heads=4, head_dim=128)
    result = analyze(op, hw)                       # hw = System_layer.spec.load_spec("a100_gpu2_810")
    report([result])

Paper symbol -> variable name in this file
    t_m, t_n     block_m, block_n            query rows per CTA, keys per update (tile the kernel launches)
    I            prompt_len
    (CTAs)       num_ctas = batch * num_q_heads * ceil(prompt_len / block_m)   one CTA = one query block
    p            concurrent_ctas = min(num_ctas, N_SM)
    (waves)      num_waves = ceil(num_ctas / N_SM)
    J_eff        updates_per_query_block     mean over query blocks; causal: block i visits ceil((i+1) t_m / t_n)
    T1           time_one_update_s           shortest schedule of one update
    T2           time_two_updates_s          shortest schedule of two consecutive updates
    u_max        time_busiest_resource_s     max(load K + load V, QK + PV, softmax) of one update
    T_qo         time_load_q_store_o_s       load Q and write O from / to HBM
    (Eq. 15)     time_per_query_block_s = T1 + (J_eff - 1) max(T2 - T1, u_max) + T_qo

One key-block update j of a query block:
    load K_j (memory) -> Q K_j^T (tensor) -> softmax_j (SFU + CUDA) -> P_j V_j (tensor);   load V_j (memory) -> P_j V_j
    between updates: softmax_{j+1} after softmax_j (running max), P_{j+1} V_{j+1} after P_j V_j (adds to O).
    memory, tensor and SFU+CUDA each run one action at a time; every order the dependencies allow is tried.
Cost of each action (every rate from the spec sheet, nothing fitted to a measured time):
    load K or V block  kv_block_bytes = block_n * head_dim * bytes_per_element, as Eq. 11 with p CTAs:
                       max(p * bytes / L2 bandwidth, p * bytes * hbm_miss_fraction / HBM bandwidth)
                       hbm_miss_fraction = unique K/V bytes / K/V bytes loaded by all updates (each byte leaves HBM once)
    QK^T, PV           2 * block_m * block_n * head_dim FLOP each / tensor rate per SM
    softmax            block_m * block_n exp2 / SFU rate per SM
                       + (cuda_ops_per_score * block_m * block_n + block_m * head_dim rescale of O) / fp32 rate per SM
Eq. 15 is the time of one query block; the kernel time is num_waves times it (one CTA per SM, as Eq. 12 / 14).
Eq. 15's min over t_m, t_n is used only when op.tiles lists candidates (e.g. tiles=FA2_TILES).
Checked: temp/run_prefill_attention.py, Qwen2.5-7B layer b = 1, I = 1K..32K, A100 GPU 2 @ 810 MHz: wMAPE 9.3%.
"""
import itertools
import math
from dataclasses import dataclass
from typing import Optional, Tuple

FA2_TILES = ((64, 32), (64, 64), (64, 128), (128, 32), (128, 64), (128, 128))   # candidates for the min form
SMEM_BYTES_PER_BLOCK = 163 * 1024                                                 # A100 max dynamic smem per block


def fa2_tile(head_dim, paged_kv=True):
    """(block_m, block_n) of vLLM's FA2 forward on sm80.  Paged KV forces flash_fwd_splitkv_kernel
    (flash_api.cpp: run_mha_fwd(..., force_split_kernel=paged_KV)): kBlockM = 64, kBlockN = 256 / 128 / 64 for
    head_dim <= 64 / <= 128 / more.  Checked on GPU 2: nsys grid[0] = prompt_len / 64 for 1K..32K."""
    assert paged_kv, "tiles of the non-paged FA2 forward kernel are not encoded"
    return (64, 256 if head_dim <= 64 else 128 if head_dim <= 128 else 64)


@dataclass(frozen=True)
class PrefillAttention:
    """Kernel description: the attention call and the kernel configuration that runs it."""
    batch: int
    prompt_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int = 128
    bytes_per_element: int = 2
    causal: bool = True
    tiles: Optional[Tuple[Tuple[int, int], ...]] = None    # None -> the launched tile, fa2_tile(head_dim)
    cuda_ops_per_score: int = 5


@dataclass
class PrefillAttentionResult:
    op: PrefillAttention
    block_m: int                        # t_m
    block_n: int                        # t_n
    num_ctas: int
    num_waves: int
    updates_per_query_block: float      # J_eff
    time_load_kv_block_s: float         # one K (or V) block
    time_qk_s: float
    time_softmax_s: float
    time_pv_s: float
    time_one_update_s: float            # T1
    time_two_updates_s: float           # T2
    time_busiest_resource_s: float      # u_max
    time_load_q_store_o_s: float        # T_qo
    time_per_query_block_s: float       # Eq. 15
    total_s: float                      # num_waves * time_per_query_block_s


def _makespan(durations, predecessors):
    finish, pending = {}, set(durations)
    while pending:
        ready = [a for a in pending if predecessors[a] <= finish.keys()]
        if not ready:
            return math.inf             # the resource orders contradict the dependencies
        for action in ready:
            start = max((finish[p] for p in predecessors[action]), default=0.0)
            finish[action] = start + durations[action]
            pending.discard(action)
    return max(finish.values())


def shortest_schedule(num_updates, time_load_k, time_load_v, time_qk, time_softmax, time_pv):
    """Exact shortest time of num_updates consecutive updates (1 -> T1, 2 -> T2)."""
    durations, dependencies, resource = {}, {}, {}
    for j in range(num_updates):
        durations.update({("load_K", j): time_load_k, ("load_V", j): time_load_v, ("QK", j): time_qk,
                          ("softmax", j): time_softmax, ("PV", j): time_pv})
        resource.update({("load_K", j): "memory", ("load_V", j): "memory", ("QK", j): "tensor",
                         ("PV", j): "tensor", ("softmax", j): "sfu_cuda"})
        dependencies[("QK", j)] = [("load_K", j)]
        dependencies[("softmax", j)] = [("QK", j)] + ([("softmax", j - 1)] if j else [])
        dependencies[("PV", j)] = [("softmax", j), ("load_V", j)] + ([("PV", j - 1)] if j else [])
    actions_on = lambda r: [a for a in durations if resource[a] == r]
    best = math.inf
    for memory_order in itertools.permutations(actions_on("memory")):
        for tensor_order in itertools.permutations(actions_on("tensor")):
            predecessors = {a: set(dependencies.get(a, ())) for a in durations}
            for order in (memory_order, tensor_order, sorted(actions_on("sfu_cuda"))):
                for earlier, later in zip(order, order[1:]):
                    predecessors[later].add(earlier)
            best = min(best, _makespan(durations, predecessors))
    return best


def _analyze_tile(op, hw, block_m, block_n):
    num_query_blocks = math.ceil(op.prompt_len / block_m)
    num_ctas = op.batch * op.num_q_heads * num_query_blocks
    concurrent_ctas = min(num_ctas, hw.sm_count)
    num_waves = math.ceil(num_ctas / hw.sm_count)
    if op.causal:
        kv_blocks_visited = [math.ceil(min((i + 1) * block_m, op.prompt_len) / block_n)
                             for i in range(num_query_blocks)]
    else:
        kv_blocks_visited = [math.ceil(op.prompt_len / block_n)] * num_query_blocks
    updates_per_query_block = sum(kv_blocks_visited) / num_query_blocks

    # load one K (or V) block
    kv_block_bytes = block_n * op.head_dim * op.bytes_per_element
    kv_bytes_loaded = op.batch * op.num_q_heads * sum(kv_blocks_visited) * 2 * kv_block_bytes
    kv_bytes_unique = op.batch * op.num_kv_heads * op.prompt_len * op.head_dim * 2 * op.bytes_per_element
    hbm_miss_fraction = min(1.0, kv_bytes_unique / kv_bytes_loaded)
    time_load_kv_block_s = max(concurrent_ctas * kv_block_bytes / hw.l2_bw,
                               concurrent_ctas * kv_block_bytes * hbm_miss_fraction / hw.dram_bw)

    # tensor cores and softmax
    gemm_flops = 2 * block_m * block_n * op.head_dim
    time_qk_s = gemm_flops / hw.tensor_flops_per_sm
    time_pv_s = gemm_flops / hw.tensor_flops_per_sm
    exp_ops = block_m * block_n
    cuda_ops = op.cuda_ops_per_score * block_m * block_n + block_m * op.head_dim
    time_softmax_s = exp_ops / hw.sfu_ops_per_sm + cuda_ops / hw.cuda_fp32_flops_per_sm

    # Eq. 15
    time_one_update_s = shortest_schedule(1, time_load_kv_block_s, time_load_kv_block_s, time_qk_s, time_softmax_s,
                                          time_pv_s)
    time_two_updates_s = shortest_schedule(2, time_load_kv_block_s, time_load_kv_block_s, time_qk_s, time_softmax_s,
                                           time_pv_s)
    time_busiest_resource_s = max(2 * time_load_kv_block_s, time_qk_s + time_pv_s, time_softmax_s)
    q_block_bytes = block_m * op.head_dim * op.bytes_per_element
    time_load_q_store_o_s = 2 * concurrent_ctas * q_block_bytes / hw.dram_bw
    time_per_query_block_s = (time_one_update_s
                              + (updates_per_query_block - 1)
                              * max(time_two_updates_s - time_one_update_s, time_busiest_resource_s)
                              + time_load_q_store_o_s)

    return PrefillAttentionResult(
        op=op, block_m=block_m, block_n=block_n, num_ctas=num_ctas, num_waves=num_waves,
        updates_per_query_block=updates_per_query_block, time_load_kv_block_s=time_load_kv_block_s,
        time_qk_s=time_qk_s, time_softmax_s=time_softmax_s, time_pv_s=time_pv_s,
        time_one_update_s=time_one_update_s, time_two_updates_s=time_two_updates_s,
        time_busiest_resource_s=time_busiest_resource_s, time_load_q_store_o_s=time_load_q_store_o_s,
        time_per_query_block_s=time_per_query_block_s, total_s=num_waves * time_per_query_block_s)


def analyze(op: PrefillAttention, hw):
    """Eq. 15 at the launched tile, or the min over op.tiles when candidates are given."""
    tiles = op.tiles or (fa2_tile(op.head_dim),)
    tiles_that_fit = [(m, n) for m, n in tiles
                      if (m + 2 * n) * op.head_dim * op.bytes_per_element <= SMEM_BYTES_PER_BLOCK]
    return min((_analyze_tile(op, hw, m, n) for m, n in tiles_that_fit), key=lambda r: r.total_s)


def report(results):
    """One column per call: the Eq. 15 terms in us."""
    us = lambda seconds: "%.2f" % (seconds * 1e6)
    rows = [
        ("prompt_len", lambda r: str(r.op.prompt_len)),
        ("batch", lambda r: str(r.op.batch)),
        ("block_m x block_n", lambda r: "%dx%d" % (r.block_m, r.block_n)),
        ("num_ctas / waves", lambda r: "%d/%d" % (r.num_ctas, r.num_waves)),
        ("J_eff", lambda r: "%.1f" % r.updates_per_query_block),
        ("load K/V block (us)", lambda r: us(r.time_load_kv_block_s)),
        ("QK^T (us)", lambda r: us(r.time_qk_s)),
        ("softmax (us)", lambda r: us(r.time_softmax_s)),
        ("PV (us)", lambda r: us(r.time_pv_s)),
        ("T1 (us)", lambda r: us(r.time_one_update_s)),
        ("T2 (us)", lambda r: us(r.time_two_updates_s)),
        ("T2-T1 (us)", lambda r: us(r.time_two_updates_s - r.time_one_update_s)),
        ("u_max (us)", lambda r: us(r.time_busiest_resource_s)),
        ("T_qo (us)", lambda r: us(r.time_load_q_store_o_s)),
        ("per query blk (us)", lambda r: us(r.time_per_query_block_s)),
        ("T_attn (us)", lambda r: "%.1f" % (r.total_s * 1e6)),
    ]
    for label, value in rows:
        print("%-20s" % label + "".join("%11s" % value(r) for r in results))


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from System_layer.spec import load_spec
    hw = load_spec(sys.argv[1] if len(sys.argv) > 1 else "a100_gpu2_810")
    print(hw.name)
    report([analyze(PrefillAttention(batch=1, prompt_len=L, num_q_heads=28, num_kv_heads=4), hw)
            for L in (1024, 2048, 4096, 8192, 16384, 32768)])
