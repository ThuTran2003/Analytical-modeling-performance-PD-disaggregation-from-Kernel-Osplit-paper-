"""Collective communication time, TileSight Eq. (11): importable form of allreduce_tp2/predict_collectives.py.

    T_k = max_{(s,d,b) in E_k} sum_{l in P_sd} alpha_l + max_l beta_l * B_{l,k};   T = sum_k T_k

    links = hw.p2p_links                         # System_layer/spec.py: {(src, dst): (alpha_s, beta_s_per_byte)}
    t_all_reduce(n_bytes, g, links)              # seconds

Stage decomposition (n_bytes = nccl-tests size: AllGather output bytes, ReduceScatter/AllReduce per-rank input
bytes, All-to-All per-rank send bytes):
  AllGather     ring, g-1 stages,     each stage: i -> i+1 sends N/g
  ReduceScatter ring, g-1 stages,     each stage: i -> i+1 sends N/g
  AllReduce     ring, 2(g-1) stages,  each stage: i -> i+1 sends N/g  (reduce-scatter + all-gather)
  All-to-All    point-to-point, 1 stage: every i -> j (j != i) sends N/g, direct routes
alpha_l, beta_l: measured once per GPU pair and stored in System_layer/spec.py (no CSV at run time).
Units: SI (s, s/byte).
"""
import collections


def stage_time(exchanges, links):
    """Eq. (11) for one stage; exchanges = [(s, d, bytes)], each routed over the direct link (s, d)."""
    hop = max(links[(s, d)][0] for s, d, _ in exchanges)
    load = collections.Counter()
    for s, d, b in exchanges:
        load[(s, d)] += b
    return hop + max(links[l][1] * b for l, b in load.items())


def _ring(n_bytes, g):
    return [(i, (i + 1) % g, n_bytes / g) for i in range(g)]


def t_all_gather(n_bytes, g, links):
    if g == 1:
        return 0.0                                   # one GPU: nothing to exchange
    return (g - 1) * stage_time(_ring(n_bytes, g), links)


def t_reduce_scatter(n_bytes, g, links):
    if g == 1:
        return 0.0                                   # one GPU: nothing to exchange
    return (g - 1) * stage_time(_ring(n_bytes, g), links)


def t_all_reduce(n_bytes, g, links):
    if g == 1:
        return 0.0                                   # one GPU: nothing to exchange
    return 2 * (g - 1) * stage_time(_ring(n_bytes, g), links)


def t_all_to_all(n_bytes, g, links):
    if g == 1:
        return 0.0                                   # one GPU: nothing to exchange
    return stage_time([(i, j, n_bytes / g) for i in range(g) for j in range(g) if i != j], links)
