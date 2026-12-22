#!/usr/bin/env python3
"""PD 1P1D sweep (Qwen3-8B or Llama-3.1-8B; FA2, BF16 KV, P2pNccl), clean-cell protocol.
Model chosen with --model {qwen3-8b,llama31-8b}; results go to bench/<results dir of the profile>.

Groups (one server start each):
  A: ISL 1k..32k, max_model_len 36864, D util 0.83, D kv buffer 5e9  -> no CPU spill expected
  B: ISL 64k,128k, max_model_len 131072, D util 0.90, D kv buffer 2e9 -> spill unavoidable, logged
Grid: OSL {1024, 2048}; c in {1,2,4,8,16} capped at B_DC = floor(D_pool / (ISL+OSL)) (B_DC added as a point);
128k: c=1 only, ISL = 131072 - OSL. num_prompts = max(10, 5c). The bench's initial test request is the warmup.

Per cell: bench JSON (detailed), /metrics of P and D before/after, proxy timing rows, spill lines,
GPU samples, status.json in {ok, spill, dropped_preempt, failed}. Done cells are skipped on rerun.
A cell with preemptions is dropped and the higher c of the same (ISL, OSL) are skipped (not rerun).

  python3 sweep.py [--groups A,B] [--only-isl 32768] [--dry-run]
"""
import argparse, csv, json, math, os, re, statistics, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
VLLM = "/home/thutd/miniconda3/envs/vllm019/bin/vllm"
# per-model profile: path, served name, results dir, hf-overrides, cost-estimate constants
PROFILES = {
    "qwen3-8b": dict(path="/dev/shm/Qwen3-8B", out="results",
                     hf='{"rope_parameters":{"rope_type":"yarn","rope_theta":1000000,"factor":4.0,'
                        '"original_max_position_embeddings":32768}}',
                     lin_flop=13.9e9, attn_flop=294912, w_bytes=16.4e9, kv_tok=147456),
    "llama31-8b": dict(path="/dev/shm/Llama-3.1-8B-Instruct", out="results_llama31_8b",
                       hf="{}",  # native llama3 rope, max_position_embeddings 131072
                       lin_flop=15.0e9, attn_flop=262144, w_bytes=16.06e9, kv_tok=131072),
}
MODEL = SERVED = PROF = None
P_PORT, D_PORT, PROXY = 18100, 18200, 10001
P_GPU, D_GPU = 2, 3
OUT = None
CS = [1, 2, 4, 8, 16]
OSLS = [2048, 1024]
GROUPS = {
    "A": dict(isls=[32768, 16384, 8192, 4096, 2048, 1024],
              env=dict(MAX_LEN="36864", D_UTIL="0.83", D_KV_BUF="5e9", P_UTIL="0.90")),
    "B": dict(isls=[65536, 131072],
              env=dict(MAX_LEN="131072", D_UTIL="0.90", D_KV_BUF="2e9", P_UTIL="0.90")),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def http_ok(port, path="/health"):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def metrics(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
        return r.read().decode()


def mval(text, name, label=None):
    tot = 0.0
    for line in text.splitlines():
        if line.startswith(name + "{") or line.startswith(name + " "):
            if label and label not in line:
                continue
            tot += float(line.rsplit(" ", 1)[1])
    return tot


def server_dir():
    return os.path.realpath(os.path.join(HERE, "current"))


def current_cfg():
    try:
        return open(os.path.join(server_dir(), "config.env")).read()
    except OSError:
        return ""


def ensure_group(g):
    env = GROUPS[g]["env"]
    cfg = current_cfg()
    healthy = all(http_ok(p) for p in (P_PORT, D_PORT, PROXY))
    match = (f"model={MODEL} " in cfg and f"D_UTIL={env['D_UTIL']} " in cfg and f"D_KV_BUF={env['D_KV_BUF']} " in cfg
             and f"MAX_LEN={env['MAX_LEN']} " in cfg)
    if healthy and match:
        log(f"group {g}: reusing running servers ({server_dir()})")
        return
    log(f"group {g}: (re)starting servers {env}")
    sh(f"{HERE}/stop_1p1d.sh")
    time.sleep(5)
    e = dict(os.environ, **env, MODEL=MODEL, SERVED=SERVED, HF_OVERRIDES=PROF["hf"], RUN_DIR=os.path.join(HERE, "bench", f"server_{SERVED}_{g}_{time.strftime('%H%M%S')}"))
    r = subprocess.run([f"{HERE}/start_1p1d.sh"], env=e, capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
    if r.returncode != 0:
        sys.exit(f"group {g}: server start failed")


def d_pool():
    txt = open(os.path.join(server_dir(), "decode.log")).read()
    m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", txt)
    return int(m[-1].replace(",", ""))


def pgids():
    out = set()
    for r in ("prefill", "decode", "proxy"):
        try:
            out.add(int(open(os.path.join(server_dir(), f"{r}.pid")).read()))
        except OSError:
            pass
    return out


def foreign_gpu_procs():
    bus = {}
    for line in sh("nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader").stdout.splitlines():
        i, b = [x.strip() for x in line.split(",")]
        bus[b] = int(i)
    ours, bad = pgids(), []
    for line in sh("nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader").stdout.splitlines():
        b, pid = [x.strip() for x in line.split(",")]
        if bus.get(b) not in (P_GPU, D_GPU):
            continue
        pg = sh(f"ps -o pgid= -p {pid}").stdout.strip()
        if not pg or int(pg) not in ours:
            bad.append((bus.get(b), pid))
    return bad


def est_seconds(isl, osl, c, n):
    tpf = PROF["lin_flop"] * isl / 230e12 + PROF["attn_flop"] * isl * isl / 190e12
    tpot = (PROF["w_bytes"] + c * (isl + osl / 2) * PROF["kv_tok"]) / 1300e9 + 1e-3
    return (n / c + 1) * (c * tpf + osl * tpot)


def cell_list(g, pool, only_isl):
    cells = []
    for isl in GROUPS[g]["isls"]:
        if only_isl and isl not in only_isl:
            continue
        for osl in OSLS:
            i = isl - osl if isl == 131072 else isl
            bdc = pool // (i + osl)
            if isl == 131072:
                cs = [1] if bdc >= 1 else []
            else:
                cs = [c for c in CS if c <= bdc] + ([bdc] if 1 <= bdc < 16 and bdc not in CS else [])
            for c in cs:
                cells.append((isl, i, osl, c, bdc))
    return cells


def run_cell(g, isl, i, osl, c, bdc):
    d = os.path.join(OUT, f"osl{osl}", f"isl{isl}_c{c}")
    st_path = os.path.join(d, "status.json")
    if os.path.exists(st_path):
        st = json.load(open(st_path))
        if st["status"] in ("ok", "spill", "dropped_preempt"):
            log(f"skip done {d} ({st['status']})")
            return st["status"]
    os.makedirs(d, exist_ok=True)
    n = max(10, 5 * c)
    bad = foreign_gpu_procs()
    if bad:
        sys.exit(f"foreign processes on GPU{P_GPU}/{D_GPU}: {bad} - stopping sweep")
    sd = server_dir()
    dec_log, pre_log = os.path.join(sd, "decode.log"), os.path.join(sd, "prefill.log")
    dl0 = sum(1 for _ in open(dec_log))
    pl0 = sum(1 for _ in open(os.path.join(sd, "proxy.log")))
    tcsv = os.path.join(sd, "proxy_timing.csv")
    tr0 = sum(1 for _ in open(tcsv)) if os.path.exists(tcsv) else 1
    mP0, mD0 = metrics(P_PORT), metrics(D_PORT)
    open(os.path.join(d, "metrics_P_before.txt"), "w").write(mP0)
    open(os.path.join(d, "metrics_D_before.txt"), "w").write(mD0)
    smi = subprocess.Popen(
        f"nvidia-smi -i {P_GPU},{D_GPU} --query-gpu=timestamp,index,memory.used,clocks.sm,utilization.gpu "
        f"--format=csv,noheader -lms 500", shell=True, stdout=open(os.path.join(d, "gpu_samples.csv"), "w"))
    tmo = int(3 * est_seconds(i, osl, c, n) + 900)
    cmd = (f"{VLLM} bench serve --backend vllm --base-url http://127.0.0.1:{PROXY} --endpoint /v1/completions "
           f"--model {SERVED} --tokenizer {MODEL} --dataset-name random --random-input-len {i} "
           f"--random-output-len {osl} --random-range-ratio 0 --ignore-eos --num-prompts {n} "
           f"--max-concurrency {c} --num-warmups 0 --seed 0 --percentile-metrics ttft,tpot,itl,e2el "
           f"--metric-percentiles 50,90,99 --save-result --save-detailed --result-dir {d} --result-filename bench.json")
    log(f"[{g}] ISL={i} OSL={osl} c={c} N={n} (B_DC={bdc}) est {est_seconds(i, osl, c, n)/60:.1f} min, timeout {tmo}s")
    t0 = time.time()
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=tmo)
        rc, out = r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired as e:
        rc, out = -9, f"TIMEOUT after {tmo}s\n" + str(e.stdout or "")[-5000:]
    wall = time.time() - t0
    smi.terminate()
    open(os.path.join(d, "bench_stdout.txt"), "w").write(out)
    alive = all(http_ok(p) for p in (P_PORT, D_PORT, PROXY))
    mP1 = metrics(P_PORT) if http_ok(P_PORT) else ""
    mD1 = metrics(D_PORT) if http_ok(D_PORT) else ""
    open(os.path.join(d, "metrics_P_after.txt"), "w").write(mP1)
    open(os.path.join(d, "metrics_D_after.txt"), "w").write(mD1)

    new_dec = open(dec_log).read().splitlines()[dl0:]
    open(os.path.join(d, "decode_segment.log"), "w").write("\n".join(new_dec))
    new_proxy = open(os.path.join(sd, "proxy.log")).read().splitlines()[pl0:]
    spill_lines = [l for l in new_dec if "Out Of Threshold" in l]
    spill_by_req = {}
    for l in spill_lines:
        m = re.search(r"'tensor_id': '([^#']+)#", l)
        if m:
            spill_by_req[m.group(1)] = spill_by_req.get(m.group(1), 0) + 1
    rows = list(csv.DictReader(open(tcsv)))[tr0 - 1:] if os.path.exists(tcsv) else []
    rows = [x for x in rows if int(x["max_tokens"] or 0) == osl]
    pre = [float(x["t_prefill_done"]) - float(x["t_arrive"]) for x in rows]
    xfer = [float(x["t_first_decode_byte"]) - float(x["t_prefill_done"]) for x in rows if float(x["t_first_decode_byte"]) > 0]

    def dlt(a, b, name, label=None):
        return mval(b, name, label) - mval(a, name, label) if b else float("nan")

    st = dict(group=g, isl_label=isl, isl=i, osl=osl, c=c, n=n, b_dc=bdc, rc=rc, wall_s=round(wall, 1),
              servers_alive=alive,
              preempt_P=dlt(mP0, mP1, "vllm:num_preemptions_total"),
              preempt_D=dlt(mD0, mD1, "vllm:num_preemptions_total"),
              D_requests=dlt(mD0, mD1, "vllm:request_success_total"),
              D_local_compute_tokens=dlt(mD0, mD1, "vllm:prompt_tokens_by_source_total", 'source="local_compute"'),
              D_external_tokens=dlt(mD0, mD1, "vllm:prompt_tokens_by_source_total", 'source="external_kv_transfer"'),
              P_prefill_time_mean=(dlt(mP0, mP1, "vllm:request_prefill_time_seconds_sum") /
                                   max(1, dlt(mP0, mP1, "vllm:request_prefill_time_seconds_count"))),
              P_queue_time_mean=(dlt(mP0, mP1, "vllm:request_queue_time_seconds_sum") /
                                 max(1, dlt(mP0, mP1, "vllm:request_queue_time_seconds_count"))),
              proxy_failed=sum("FAILED" in l for l in new_proxy),
              spill_layers_total=len(spill_lines), spill_requests=len(spill_by_req),
              spill_layers_per_req_max=max(spill_by_req.values()) if spill_by_req else 0,
              proxy_prefill_s_median=statistics.median(pre) if pre else None,
              proxy_xfer_s_median=statistics.median(xfer) if xfer else None)
    try:
        b = json.load(open(os.path.join(d, "bench.json")))
        for k in ("completed", "failed", "duration", "request_throughput", "output_throughput",
                  "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms",
                  "mean_itl_ms", "median_itl_ms", "p99_itl_ms", "mean_e2el_ms", "median_e2el_ms"):
            st[k] = b.get(k)
    except Exception as e:
        st["bench_json_error"] = str(e)
    try:
        clk = [int(l.split(",")[3].split()[0]) for l in open(os.path.join(d, "gpu_samples.csv"))
               if l.split(",")[1].strip() == str(D_GPU) and int(l.split(",")[4].split()[0]) > 50]
        mem = [int(l.split(",")[2].split()[0]) for l in open(os.path.join(d, "gpu_samples.csv"))]
        st["D_sm_clock_median_busy"] = statistics.median(clk) if clk else None
        st["gpu_mem_peak_mib"] = max(mem) if mem else None
    except Exception:
        pass

    reasons = []
    if rc != 0 or not alive:
        reasons.append(f"rc={rc} alive={alive}")
    if st.get("completed") != n or st.get("failed"):
        reasons.append(f"completed={st.get('completed')} failed={st.get('failed')}")
    if st["proxy_failed"]:
        reasons.append("proxy prefill/decode failure")
    if st["D_requests"] and st["D_local_compute_tokens"] > 4 * st["D_requests"]:
        reasons.append(f"D recomputed prompt ({st['D_local_compute_tokens']:.0f} tok for {st['D_requests']:.0f} req)")
    if (st["preempt_P"] or 0) > 0 or (st["preempt_D"] or 0) > 0:
        status = "dropped_preempt"
    elif reasons:
        status = "failed"
    elif g == "A" and st["spill_layers_total"] > 0:
        status = "spill"
    else:
        status = "ok"
    st["status"], st["reasons"] = status, reasons
    json.dump(st, open(st_path, "w"), indent=1)
    log(f"   -> {status} {reasons} wall {wall/60:.1f} min TTFT {st.get('mean_ttft_ms')} TPOT {st.get('mean_tpot_ms')} "
        f"spill {st['spill_layers_total']} preempt P/D {st['preempt_P']}/{st['preempt_D']}")
    with open(os.path.join(OUT, "summary.csv"), "a", newline="") as f:
        w = csv.writer(f)
        keys = ["status", "group", "isl", "osl", "c", "n", "b_dc", "mean_ttft_ms", "median_ttft_ms", "mean_tpot_ms",
                "median_tpot_ms", "median_itl_ms", "p99_itl_ms", "output_throughput", "proxy_prefill_s_median",
                "proxy_xfer_s_median", "P_prefill_time_mean", "P_queue_time_mean", "spill_layers_total",
                "preempt_P", "preempt_D", "D_sm_clock_median_busy", "gpu_mem_peak_mib", "wall_s"]
        if f.tell() == 0:
            w.writerow(keys)
        w.writerow([st.get(k) for k in keys])
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="A,B")
    ap.add_argument("--only-isl", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default="qwen3-8b", choices=list(PROFILES))
    a = ap.parse_args()
    global MODEL, SERVED, PROF, OUT
    PROF, SERVED = PROFILES[a.model], a.model
    MODEL, OUT = PROF["path"], os.path.join(HERE, "bench", PROF["out"])
    only = {int(x) for x in a.only_isl.split(",") if x}
    os.makedirs(OUT, exist_ok=True)
    for g in a.groups.split(","):
        if a.dry_run:
            pool = {"A": 120832, "B": 140960}[g]
        else:
            ensure_group(g)
            pool = d_pool()
        cells = cell_list(g, pool, only)
        total = sum(est_seconds(i, o, c, max(10, 5 * c)) for _, i, o, c, _ in cells)
        log(f"group {g}: D pool {pool} tokens, {len(cells)} cells, est {total/3600:.2f} h")
        dropped = set()
        for isl, i, osl, c, bdc in cells:
            if a.dry_run:
                print(f"  {g} ISL={i} OSL={osl} c={c} N={max(10, 5*c)} B_DC={bdc}")
                continue
            if (isl, osl) in dropped:
                log(f"skip ISL={i} OSL={osl} c={c}: lower c was preempted")
                continue
            if not all(http_ok(p) for p in (P_PORT, D_PORT, PROXY)):
                log("servers down - restarting group")
                sh(f"{HERE}/stop_1p1d.sh"); time.sleep(5); ensure_group(g)
            s = run_cell(g, isl, i, osl, c, bdc)
            if s == "dropped_preempt":
                dropped.add((isl, osl))
    if not a.dry_run:
        sh(f"{HERE}/stop_1p1d.sh")
        log("sweep done, servers stopped")


if __name__ == "__main__":
    main()
