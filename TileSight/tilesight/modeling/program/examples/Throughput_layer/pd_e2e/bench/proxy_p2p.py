#!/usr/bin/env python3
"""1PxD proxy for vLLM P2pNcclConnector (replaces the upstream quart example).

Same registration protocol as examples/disaggregated/p2p_nccl_xpyd:
engines ping a ZMQ ROUTER every 3 s with msgpack {"type": "P"|"D", "http_address", "zmq_address"}.

Differences from upstream:
  * a failed prefill (non-200) is returned as an error instead of silently sending the request
    to D, where D would redo the whole prefill and contaminate the timing;
  * the prefill call is non-streaming, and the request id carries both ZMQ addresses, as the connector expects;
  * per-request timestamps go to a CSV (--timing-csv): arrive, prefill done, first D byte, done.
"""
import argparse
import asyncio
import csv
import json
import os
import threading
import time
import uuid

import aiohttp
import msgpack
import uvicorn
import zmq
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

PING_TTL = 10.0  # seconds without a ping before an instance is dropped (engines ping every 3 s)
TIMEOUT = aiohttp.ClientTimeout(total=6 * 3600)

instances = {"P": {}, "D": {}}  # http_address -> (zmq_address, expiry)
lock = threading.Lock()
counter = 0
app = FastAPI()
session: aiohttp.ClientSession | None = None
timing_writer = None
timing_file = None


def listen(port: int) -> None:
    sock = zmq.Context().socket(zmq.ROUTER)
    sock.bind(f"tcp://0.0.0.0:{port}")
    while True:
        _, msg = sock.recv_multipart()
        d = msgpack.loads(msg)
        kind = d.get("type")
        if kind not in instances:
            print(f"[proxy] unexpected registration: {d}", flush=True)
            continue
        with lock:
            new = d["http_address"] not in instances[kind]
            instances[kind][d["http_address"]] = (d["zmq_address"], time.time() + PING_TTL)
        if new:
            print(f"[proxy] + {kind} http={d['http_address']} zmq={d['zmq_address']}", flush=True)


def pick(kind: str, n: int):
    now = time.time()
    with lock:
        live = {k: v for k, v in instances[kind].items() if v[1] > now}
        instances[kind] = live
        if not live:
            return None
        items = list(live.items())
    http, (zmq_addr, _) = items[n % len(items)]
    return http, zmq_addr


@app.get("/health")
async def health():
    with lock:
        np_, nd = len(instances["P"]), len(instances["D"])
    ok = np_ > 0 and nd > 0
    return JSONResponse({"P": np_, "D": nd}, status_code=200 if ok else 503)


@app.get("/v1/models")
async def models():
    d = pick("D", 0)
    if d is None:
        return JSONResponse({"error": "no decode instance"}, status_code=503)
    async with session.get(f"http://{d[0]}/v1/models") as r:
        return JSONResponse(await r.json(), status_code=r.status)


@app.post("/v1/completions")
@app.post("/v1/chat/completions")
async def handle(request: Request):
    global counter
    t_arrive = time.time()
    body = await request.json()
    n = counter
    counter += 1
    p, d = pick("P", n), pick("D", n)
    if p is None or d is None:
        return JSONResponse({"error": "missing P or D instance"}, status_code=503)
    rid = f"___prefill_addr_{p[1]}___decode_addr_{d[1]}_{uuid.uuid4().hex}"
    headers = {"X-Request-Id": rid}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"

    pre = dict(body)
    pre["max_tokens"] = 1
    if "max_completion_tokens" in pre:
        pre["max_completion_tokens"] = 1
    pre.pop("min_tokens", None)
    pre["stream"] = False
    pre.pop("stream_options", None)

    async with session.post(f"http://{p[0]}{request.url.path}", json=pre, headers=headers) as r:
        pre_body = await r.read()
        if r.status != 200:
            print(f"[proxy] PREFILL FAILED {r.status} rid={rid}: {pre_body[:300]!r}", flush=True)
            return JSONResponse({"error": "prefill failed", "status": r.status,
                                 "detail": pre_body.decode(errors="replace")[:2000]}, status_code=502)
    t_prefill = time.time()

    resp = await session.post(f"http://{d[0]}{request.url.path}", json=body, headers=headers)
    if resp.status != 200:
        detail = (await resp.read()).decode(errors="replace")[:2000]
        resp.release()
        print(f"[proxy] DECODE FAILED {resp.status} rid={rid}: {detail[:300]}", flush=True)
        return JSONResponse({"error": "decode failed", "status": resp.status, "detail": detail},
                            status_code=502)

    async def stream():
        t_first = None
        try:
            async for chunk in resp.content.iter_any():
                if t_first is None:
                    t_first = time.time()
                yield chunk
        finally:
            resp.release()
            if timing_writer is not None:
                timing_writer.writerow([rid[-32:], n, body.get("max_tokens"), f"{t_arrive:.6f}",
                                        f"{t_prefill:.6f}", f"{(t_first or 0):.6f}", f"{time.time():.6f}"])
                timing_file.flush()

    media = "text/event-stream" if body.get("stream") else "application/json"
    return StreamingResponse(stream(), media_type=media)


@app.on_event("startup")
async def startup():
    global session
    session = aiohttp.ClientSession(timeout=TIMEOUT, connector=aiohttp.TCPConnector(limit=0))


def main():
    global timing_writer, timing_file
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=10001)
    ap.add_argument("--register-port", type=int, default=30001)
    ap.add_argument("--timing-csv", default="")
    a = ap.parse_args()
    if a.timing_csv:
        new = not os.path.exists(a.timing_csv)
        timing_file = open(a.timing_csv, "a", newline="")
        timing_writer = csv.writer(timing_file)
        if new:
            timing_writer.writerow(["rid", "n", "max_tokens", "t_arrive", "t_prefill_done",
                                    "t_first_decode_byte", "t_done"])
    threading.Thread(target=listen, args=(a.register_port,), daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
