"""Predict end-to-end throughput of the 1P1D PD bench (agentx/pd_1p1d/sweep.py) and compare with its ground truth.

Setup predicted (pd_1p1d/start_1p1d.sh, Qwen3-8B run of 2026-12-21): one A100-40GB prefill worker P (GPU 2) and one
decode worker D (GPU 3), vLLM 0.19, FA2, BF16 weights and KV, TP = 1, P2pNccl KV transfer P -> D over PCIe,
P: chunked prefill with token budget T_b = max_num_batched_tokens = 8192, max_num_seqs 32.
Client: `vllm bench serve` closed loop, c requests in flight, N requests of exactly I prompt / O output tokens.

Two layers, as OSplit (arXiv 2611.28760) Sec. 3:
1. Iteration times (Eq. 7-9), composed with Step_layer/{layertime,prefill_decode_time}.py from operation times:
     GEMM          TileSight gemm_program, best tile (Operation_layer/lm_head_latency._best), arch at GT_MHZ
                   QKV fused (m, (Hq+2Hkv)d, H); O (m, H, Hq d); gate_up fused (m, 2I, H); down (m, H, I);
                   lm_head (requests, V, H)
     attention     decode: Operation_layer/decode_attention_latency (Eq. 14) + t_merge (below)
                   prefill: Operation_layer/prefill_attention_latency (Eq. 15); a chunk of q tokens after p cached
                   tokens costs T_causal(p + q) - T_causal(p)
     other ops     bytes / HBM bandwidth (paper: "normalization, KV-cache writes, sampling and other element-wise
                   operations"): fused add+RMSNorm, q/k norm (Qwen3), RoPE, KV write, SiLU-and-mul, embedding,
                   sampling (b x V logits read once)
     t_merge       FA2 split-KV combine kernel: bytes / HBM bandwidth (read sigma partial O fp32 + LSE, write O)
     kernel floor  every kernel takes at least spec.launch_s (empty kernel, event to event)
     T_host        --host-us (NOT MEASURED, default 0), added (--host-mode add, Eq. 8) or max(GPU, host) (floor)
   GEMM times on the prefill side are computed on a grid of m and interpolated linearly in m.
2. Closed-loop serving, discrete-event simulation of the bench (OSplit's Eq. 2 capacity assumes a saturated pool,
   the bench runs c in flight), with these vLLM / connector behaviours:
     P   FCFS chunked prefill: each iteration packs waiting prompts up to T_b tokens (a prompt may be split);
         a request whose prefill ends in iteration k is answered at the end of iteration k+1 if P runs one,
         else at the end of k (--p-lag 1; seen in proxy_timing.csv: two 8k prompts sent together both return
         at 2 x the 1-prompt time). --p-lag 0 answers at the end of k.
     KV  transfer after P answers: alpha + kappa I / beta of the P2P link (System_layer spec, 25.2 GB/s)
     D   continuous batching: every step generates one token per active request; a request joins at the next
         step after its KV arrived; step time tau_DC(b, mean cache length of the active requests)
     client: a finished request releases its slot, the next request is sent at once
   Outputs per cell: throughput = N O / (last finish - first send), mean TTFT, mean TPOT.

  cd TileSight && python tilesight/modeling/program/examples/Throughput_layer/pd_e2e/predict_pd_e2e.py --strict
      (defaults = the main result: Qwen3-8B, P spec/calib GPU2, D spec/calib GPU3, GT copy in gt/; see README.md)
"""
import argparse
import bisect
import csv
import functools
import heapq
import json
import math
import os
import statistics
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))                 # .../examples/Throughput_layer/pd_e2e
EX = os.path.abspath(os.path.join(HERE, "..", ".."))                # tilesight/modeling/program/examples
ROOT = os.path.abspath(os.path.join(EX, "..", "..", "..", ".."))    # repo root
sys.path[:0] = [ROOT, EX, os.path.join(HERE, "calib")]

from System_layer.spec import load_spec                                                     # noqa: E402
from Operation_layer import decode_attention_latency as DA                                   # noqa: E402
from Operation_layer import prefill_attention_latency as PA                                  # noqa: E402
from Step_layer.layertime import t_att, t_ffn_dense, t_layer, attn_gemm_shapes, ffn_gemm_shapes   # noqa: E402
from Step_layer.prefill_decode_time import t_decode, t_head, t_sample, t_host                # noqa: E402
from Operation_layer.kv_cache_latency import t_kv                                            # noqa: E402

M_GRID = sorted({1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536,
                 2048, 3072, 4096, 6144, 8192, 12288, 16384})
ARCH = None


# ----------------------------------------------------------------------------------------------- GEMM table
def _init():
    global ARCH
    from calib_arch import arch_from_metrics  # A100_40G from calib/<CALIB_DIR>/metrics.csv (micro_benchmark/run.py)
    ARCH = arch_from_metrics(os.environ["CALIB_DIR"])


def _gemm_job(mnk):
    from Operation_layer.lm_head_latency import _best
    t, tile = _best(*mnk, "bf16", ARCH)
    return mnk, (t, tile)


def gemm_table(cfg, cache_path, workers):
    """{(m, n, k): seconds} for every GEMM shape on M_GRID (and lm_head for m <= 64), cached in a JSON file."""
    H, hq, hkv, I, V = cfg["H"], cfg["hq"], cfg["hkv"], cfg["I"], cfg["V"]
    shapes = set()
    for m in M_GRID:
        a, f = attn_gemm_shapes(m, H, hq, hkv, cfg["d"]), ffn_gemm_shapes(m, H, I)
        shapes |= {a["qkv"], a["o"], f["up"], f["down"]}
        if m <= 64:
            shapes.add((m, V, H))
    done = {}
    if os.path.exists(cache_path):
        done = {tuple(json.loads(k)): v[0] for k, v in json.load(open(cache_path)).items()}
    todo = sorted(s for s in shapes if s not in done)
    if todo:
        print(f"GEMM: {len(todo)} shapes to analyze with TileSight ({workers} workers)...", flush=True)
        with Pool(workers, initializer=_init) as pool:
            for mnk, (t, tile) in pool.imap_unordered(_gemm_job, sorted(todo, key=lambda s: -s[0])):
                done[mnk] = t
        json.dump({json.dumps(list(k)): [v] for k, v in done.items()}, open(cache_path, "w"))
    return done


class Gemm:
    """GEMM time at any m: exact on the grid, linear in m between grid points."""

    def __init__(self, table):
        self.by_nk = {}
        for (m, n, k), t in table.items():
            self.by_nk.setdefault((n, k), []).append((m, t))
        for v in self.by_nk.values():
            v.sort()

    def __call__(self, m, n, k):
        pts = self.by_nk[(n, k)]
        ms = [p[0] for p in pts]
        i = bisect.bisect_left(ms, m)
        if i < len(ms) and ms[i] == m:
            return pts[i][1]
        if i == 0 or i == len(ms):
            raise ValueError(f"m={m} outside the GEMM grid for n={n} k={k}")
        (m0, t0), (m1, t1) = pts[i - 1], pts[i]
        return t0 + (t1 - t0) * (m - m0) / (m1 - m0)


# ----------------------------------------------------------------------------------------------- step model
class StepModel:
    def __init__(self, cfg, hw, gemm, host_s, host_mode, floor_s, extras=True, merge=True, kv=True, norm_fn=None,
                 eq7=False):
        """extras: kernels outside OSplit Eq. 9 (RoPE, q/k norm, SiLU-and-mul, embedding); merge: t_merge of Eq. 14;
        kv: KV-cache write inside every layer (both phases); norm_fn(rows) -> s replaces the bytes/BW norm
        (e.g. TileSight t_norm); eq7: prefill exactly as Eq. (7) of the user's Step_layer code: L (T_layer + T_kv)
        + T_head + T_samp with T_kv = Operation_layer/kv_cache_latency.t_kv, and no T_host (Eq. 8 only)."""
        self.c, self.hw, self.g, self.host_s, self.host_mode, self.floor = cfg, hw, gemm, host_s, host_mode, floor_s
        self.extras, self.merge, self.kv, self.norm_fn, self.eq7 = extras, merge, kv, norm_fn, eq7

    def k(self, t):                                   # one kernel: at least the launch floor
        return max(t, self.floor)

    def bw(self, nbytes):
        return self.k(nbytes / self.hw.dram_bw)

    def _common(self, R):
        """Per-layer operation times that depend only on the R token rows (everything but attention)."""
        c, e = self.c, 2
        H, hq, hkv, d, I = c["H"], c["hq"], c["hkv"], c["d"], c["I"]
        a, f = attn_gemm_shapes(R, H, hq, hkv, d), ffn_gemm_shapes(R, H, I)
        norm = self.norm(R)
        qk_norm = self.bw(2 * R * hq * d * e) + self.bw(2 * R * hkv * d * e) if c["qk_norm"] and self.extras else 0.0
        return dict(
            norm=norm,
            qkv=self.k(self.g(*a["qkv"])), o=self.k(self.g(*a["o"])),
            up=self.k(self.g(*f["up"])), down=self.k(self.g(*f["down"])),
            qk_norm=qk_norm,
            rope=self.bw(2 * R * (hq + hkv) * d * e) if self.extras else 0.0,
            kv_write=self.bw(2 * R * 2 * hkv * d * e) if self.kv else 0.0,
            silu=self.bw(3 * R * I * e) if self.extras else 0.0)

    def norm(self, R):
        """fused add + RMSNorm of R rows: TileSight model if given, else bytes/BW (x, residual read + write)."""
        return self.k(self.norm_fn(R)) if self.norm_fn else self.bw(4 * R * self.c["H"] * 2)

    def _layer(self, R, t_attn):
        o = self._common(R)
        att = t_att(o["qkv"], t_attn, o["o"], 0.0, t_rope=o["rope"], t_kv_write=o["kv_write"],
                    t_qk_norm=o["qk_norm"])
        ffn = t_ffn_dense(o["up"], o["down"], 0.0) + o["silu"]
        return t_layer(o["norm"], att, ffn)

    def _head(self, rows, n_req):
        c = self.c
        lm = self.k(self.g(n_req, c["V"], c["H"]))
        embed = self.bw(2 * rows * c["H"] * 2) if self.extras else 0.0
        return embed + t_head(self.norm(rows), lm, 0.0) + self.k(t_sample(n_req, c["V"], self.hw))

    @functools.lru_cache(maxsize=None)
    def decode_attn(self, b, S):
        c = self.c
        r = DA.analyze(DA.DecodeAttention(batch=b, context_len=S, num_q_heads=c["hq"], num_kv_heads=c["hkv"],
                                          head_dim=c["d"]), self.hw)
        t = self.k(r.time_main_s)
        if r.num_splits > 1 and self.merge:                         # t_merge: separate combine kernel
            merge_bytes = r.num_splits * b * c["hq"] * (c["d"] + 1) * 4 + b * c["hq"] * c["d"] * 2
            t += self.bw(merge_bytes)
        return t

    @functools.lru_cache(maxsize=None)
    def tau_dc(self, b, S):
        """Eq. (8): one decode step of b requests, mean cache length S (rounded by the caller)."""
        gpu_layer = lambda R, S_: self._layer(R, self.decode_attn(R, S_))    # noqa: E731
        return t_decode(b, S, self.c["L"], gpu_layer, self._head(b, b), 0.0, self.host_s, self.host_mode)

    def dc_breakdown(self, b, S):
        """tau_DC(b, S) split into its terms (ms): L x per-layer terms, then head, sampling, host."""
        L, o, c = self.c["L"], self._common(b), self.c
        lm = self.k(self.g(b, c["V"], c["H"]))
        out = dict(norm=L * 2 * o["norm"], gemm=L * (o["qkv"] + o["o"] + o["up"] + o["down"]),
                   attn=L * self.decode_attn(b, S), extras=L * (o["rope"] + o["qk_norm"] + o["silu"]),
                   kv=L * o["kv_write"], head=self.norm(b) + lm, samp=self.k(t_sample(b, c["V"], self.hw)),
                   host=self.host_s)
        return {k: v * 1e3 for k, v in out.items()}

    @functools.lru_cache(maxsize=None)
    def causal_attn(self, n):
        if n <= 0:
            return 0.0
        c = self.c
        return PA.analyze(PA.PrefillAttention(batch=1, prompt_len=n, num_q_heads=c["hq"], num_kv_heads=c["hkv"],
                                              head_dim=c["d"]), self.hw).total_s

    def tau_pf(self, pieces):
        """Eq. (7) for one chunked-prefill iteration; pieces = [(cached p, new q)] of the scheduled requests."""
        R = sum(q for _, q in pieces)
        attn = self.k(sum(self.causal_attn(p + q) - self.causal_attn(p) for p, q in pieces))
        if self.eq7:
            tkv = t_kv(R, self.c["hkv"], self.c["d"], self.hw)
            return self.c["L"] * (self._layer(R, attn) + tkv) + self._head(R, len(pieces))
        gpu = self.c["L"] * self._layer(R, attn) + self._head(R, len(pieces))
        return gpu + self.host_s if self.host_mode == "add" else max(gpu, self.host_s)


# ----------------------------------------------------------------------------------------------- simulation
def simulate(sm, cfg, I, O, c, N, T_b, max_seqs, p_lag, s_round=256, sm_d=None):
    sm_d = sm_d or sm                                               # D step model (decode GPU), P uses sm
    kappa = 2 * cfg["L"] * cfg["hkv"] * cfg["d"] * 2                 # KV bytes per token (Eq. 6, TP 1)
    alpha, beta = sm.hw.p2p_links[(0, 1)]
    xfer = alpha + kappa * I * beta
    reqs = [dict(i=i, sent=None, done_pf=0, gen=0) for i in range(N)]
    nxt = 0
    ev, seq = [], 0

    def push(t, kind, x=None):
        nonlocal seq
        heapq.heappush(ev, (t, seq, kind, x)); seq += 1

    P = dict(busy=False, queue=[], lag=[])
    D = dict(busy=False, active=[], waiting=[])

    def send(t):
        nonlocal nxt
        if nxt < N:
            r = reqs[nxt]; nxt += 1
            r["sent"] = t
            P["queue"].append(r)
            if not P["busy"]:
                start_p(t)

    def start_p(t):
        budget, pieces, fin = T_b, [], []
        for r in P["queue"][:max_seqs]:
            if budget == 0:
                break
            q = min(I - r["done_pf"], budget)
            pieces.append((r["done_pf"], q)); budget -= q
            r["done_pf"] += q
            if r["done_pf"] == I:
                fin.append(r)
        if not pieces:
            P["busy"] = False
            return
        P["queue"] = [r for r in P["queue"] if r["done_pf"] < I]
        P["busy"] = True
        push(t + sm.tau_pf(tuple(pieces)), "p_end", fin)

    def emit(t, rs):
        for r in rs:
            r["p_done"] = t
            push(t + xfer, "kv", r)

    def start_d(t):
        D["active"] += D["waiting"]; D["waiting"] = []
        if not D["active"]:
            D["busy"] = False
            return
        b = len(D["active"])
        S = statistics.fmean(I + r["gen"] for r in D["active"])
        S = max(s_round, int(round(S / s_round)) * s_round)
        D["busy"] = True
        push(t + sm_d.tau_dc(b, S), "d_end")

    for _ in range(c):
        send(0.0)
    while ev:
        t, _, kind, x = heapq.heappop(ev)
        if kind == "p_end":
            if p_lag:
                emit(t, P["lag"]); P["lag"] = []
                if P["queue"]:
                    P["lag"] = x
                else:
                    emit(t, x)
            else:
                emit(t, x)
            start_p(t)
        elif kind == "kv":
            D["waiting"].append(x)
            if not D["busy"]:
                start_d(t)
        elif kind == "d_end":
            still = []
            for r in D["active"]:
                r["gen"] += 1
                if r["gen"] == 1:
                    r["first"] = t
                if r["gen"] == O:
                    r["done"] = t
                    send(t)
                else:
                    still.append(r)
            D["active"] = still
            start_d(t)
    dur = max(r["done"] for r in reqs) - min(r["sent"] for r in reqs)
    return dict(thr=N * O / dur, ttft_ms=1e3 * statistics.fmean(r["first"] - r["sent"] for r in reqs),
                tpot_ms=1e3 * statistics.fmean((r["done"] - r["first"]) / (O - 1) for r in reqs),
                duration_s=dur, xfer_ms=xfer * 1e3)


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "models", "Qwen3-8B"), help="dir with the HF config.json")
    ap.add_argument("--gt", default=os.path.join(HERE, "gt", "qwen3_8b_summary.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "qwen3_8b"))
    ap.add_argument("--spec", default="a100_gpu2_1410_1222", help="spec of the prefill GPU (P), System_layer/specs")
    ap.add_argument("--spec-d", default="a100_gpu3_1410_1222", help="spec of the decode GPU (D)")
    ap.add_argument("--calib-p", default="calib_gpu2_1410_1222",
                    help="calib/<dir> micro_benchmark output for the P GEMM arch (env CALIB_DIR overrides)")
    ap.add_argument("--calib-d", default="calib_gpu3_1410_1222", help="calib/<dir> for the D GEMM arch")
    ap.add_argument("--host-us", type=float, default=0.0)
    ap.add_argument("--host-override-us", type=float, default=None,
                    help="--strict what-if: use this T_host (us) instead of the spec's host_step_us")
    ap.add_argument("--host-mode", default="add", choices=("add", "floor"))
    ap.add_argument("--floor-us", type=float, default=None, help="per-kernel floor; default spec launch_s")
    ap.add_argument("--p-lag", type=int, default=1)
    ap.add_argument("--tb", type=int, default=8192)
    ap.add_argument("--max-seqs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--strict", action="store_true",
                    help="exactly the user's Step_layer equations: Eq. 7 with T_kv (kv_cache_latency), Eq. 8 with "
                         "T_host = spec latency.host_step_us of the decode GPU (0 if unset); no t_merge, no kernels "
                         "outside Eq. 9 (RoPE, q/k norm, SiLU, embedding), no kernel floor, norm = TileSight t_norm")
    a = ap.parse_args()

    j = json.load(open(os.path.join(a.model, "config.json")))
    cfg = dict(H=j["hidden_size"], hq=j["num_attention_heads"], hkv=j["num_key_value_heads"],
               d=j.get("head_dim") or j["hidden_size"] // j["num_attention_heads"], I=j["intermediate_size"],
               V=j["vocab_size"], L=j["num_hidden_layers"], qk_norm=j.get("model_type") == "qwen3")
    os.makedirs(a.out, exist_ok=True)
    mhz = os.environ.get("GT_MHZ", "1410")                  # only names the GEMM cache file
    os.environ.setdefault("CALIB_DIR", a.calib_p)

    def tag_of(calib_dir):
        return calib_dir.rstrip("/").split("/")[-1]

    def build(spec_name, calib_dir):
        """StepModel of one worker: its spec sheet + TileSight GEMM arch from calib_dir (CALIB_DIR semantics)."""
        global ARCH
        old = os.environ.get("CALIB_DIR")
        if calib_dir:
            os.environ["CALIB_DIR"] = calib_dir       # read by _init() in the pool workers
        try:
            hw = load_spec(spec_name)
            table = gemm_table(cfg, os.path.join(a.out, f"gemm_{mhz}mhz_{tag_of(calib_dir or old)}.json"), a.workers)
            if a.strict:
                from Operation_layer.norm_latency import t_norm
                _init()
                arch = ARCH
                norm_fn = functools.lru_cache(maxsize=None)(lambda R: t_norm(R, cfg["H"], arch=arch))
                host = t_host(hw) if hw.host_step_s is not None else 0.0     # Eq. (8): spec latency.host_step_us
                if a.host_override_us is not None:                             # what-if: fixed T_host instead
                    host = a.host_override_us * 1e-6
                return StepModel(cfg, hw, Gemm(table), host, "add", 0.0, extras=False, merge=False, kv=False,
                                 norm_fn=norm_fn, eq7=True)
            return StepModel(cfg, hw, Gemm(table), a.host_us * 1e-6, a.host_mode,
                             hw.launch_s if a.floor_us is None else a.floor_us * 1e-6)
        finally:
            if old is None:
                os.environ.pop("CALIB_DIR", None)
            else:
                os.environ["CALIB_DIR"] = old

    calib = tag_of(os.environ.get("CALIB_DIR"))
    sm = build(a.spec, None)
    split = a.spec_d is not None or a.calib_d is not None
    sm_d = build(a.spec_d or a.spec, a.calib_d) if split else sm
    if split:
        calib += "__D_" + tag_of(a.calib_d or os.environ.get("CALIB_DIR"))
    tag = "strict" if a.strict else f"host{a.host_us:g}_{a.host_mode}_lag{a.p_lag}"
    print(f"P: spec {sm.hw.name} | D: spec {sm_d.hw.name} | tag {tag}_{calib}", flush=True)

    # GT: only cells that finished ok; a cell rerun after a failure appears twice, keep the last ok row
    gt = list({(g["isl"], g["osl"], g["c"]): g for g in csv.DictReader(open(a.gt)) if g["status"] == "ok"}.values())
    rows = []
    for g in gt:
        I, O, c, N = int(g["isl"]), int(g["osl"]), int(g["c"]), int(g["n"])
        p = simulate(sm, cfg, I, O, c, N, a.tb, a.max_seqs, a.p_lag, sm_d=sm_d)
        m = dict(thr=float(g["output_throughput"]), ttft_ms=float(g["mean_ttft_ms"]),
                 tpot_ms=float(g["mean_tpot_ms"]))
        S = int(round((I + O / 2) / 256)) * 256
        brk = sm_d.dc_breakdown(c, S)                       # tau_DC terms at b = c, S = I + O/2 (Eq. 5b)
        row = dict(status=g["status"], group=g["group"], isl=I, osl=O, c=c, n=N,
                   **{f"gt_{k}": v for k, v in m.items()}, **{f"pred_{k}": v for k, v in p.items()},
                   **{f"err_{k}_pct": 100 * (p[k] - m[k]) / m[k] for k in m},
                   **{f"dc_{k}_ms": v for k, v in brk.items()})
        rows.append(row)
        print("%s I=%6d O=%4d c=%2d | thr %7.1f vs %7.1f (%+5.1f%%) | TTFT %8.0f vs %8.0f ms (%+5.1f%%) | "
              "TPOT %5.2f vs %5.2f ms (%+5.1f%%)" % (g["group"], I, O, c, p["thr"], m["thr"], row["err_thr_pct"],
              p["ttft_ms"], m["ttft_ms"], row["err_ttft_ms_pct"], p["tpot_ms"], m["tpot_ms"],
              row["err_tpot_ms_pct"]), flush=True)
    out_csv = os.path.join(a.out, f"pred_{tag}_{calib}.csv")
    with open(out_csv, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for grp in ("A", "B", None):
        sel = [r for r in rows if grp is None or r["group"] == grp]
        if sel:
            print("group %-3s n=%2d  MAPE thr %5.1f%%  TTFT %5.1f%%  TPOT %5.1f%%   (mean signed thr %+5.1f%%)" % (
                grp or "all", len(sel),
                *(statistics.fmean(abs(r[f"err_{k}_pct"]) for r in sel) for k in ("thr", "ttft_ms", "tpot_ms")),
                statistics.fmean(r["err_thr_pct"] for r in sel)))
    print("wrote", out_csv)
    # step breakdown for the record
    for b, S in ((1, 1536), (16, 1536), (1, 33792)):
        print("tau_DC(b=%d, S=%d) = %.2f ms" % (b, S, sm_d.tau_dc(b, S) * 1e3))
    print("tau_PF(1 x 8192 new) = %.1f ms" % (sm.tau_pf(((0, 8192),)) * 1e3))


if __name__ == "__main__":
    main()
