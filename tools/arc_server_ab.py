#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Measure the Arc server with a fixed greedy request body.

This is the harness behind the 2026-12-08 5-trit server A/B. It builds the real
``kindi.server`` app and sends the same request a configurable number of times,
either through ``TestClient`` (in-process ASGI) or through a real uvicorn server on
127.0.0.1. It records each run's usage/timing/content plus a summary, and the
engine's resolved split K/call count from ``ArcEngine.report`` when the pack takes
the Arc path. The first request is cold; later requests use the server's prompt
cache when it is on.

Run one arm per process:

    KINDI_DEVICE=intel python tools/arc_server_ab.py \\
      --pack "$PACK" --out server-ab-trit5.json --runs 6 --transport uvicorn

The output contains no pack path or state directory, so it can be tracked as
evidence after the host/device fields are recorded in the benchmark page.
"""

import argparse
import hashlib
import http.client
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kindi import server  # noqa: E402
from kindi.config import DEFAULTS

CLEAR_ENV = (
    "KINDI_SPEC", "KINDI_MTP_HEAD", "KINDI_SPEC_PACK", "KINDI_SPEC_DRAFT_HEAD",
    "KINDI_DSPINE", "KINDI_TANDEM", "KINDI_INTEL_RESIDENT", "KINDI_INTEL_ATTN",
    "KINDI_INTEL_SERVER_RESIDENT", "KINDI_KV",
)


def _manifest(pack):
    path = Path(pack) / "kindi_pack.json"
    if not path.is_file():
        return {"pack": Path(pack).name}
    data = json.loads(path.read_text(encoding="utf-8"))
    dims = data.get("dimensions") or {}
    return {
        "pack": Path(pack).name,
        "model": data.get("model"),
        "source_format": data.get("source_format"),
        "source_sha256": data.get("source_sha256"),
        "trit_pack": data.get("trit_pack"),
        "layers": dims.get("layers"),
        "width": dims.get("width"),
    }


def _summary(runs):
    timings = [run["timing"] for run in runs if run.get("timing")]
    values = [timing["gen_tok_s"] for timing in timings]
    warm = [timing["ttft_s"] for timing in timings[1:]]
    tokens = [run["usage"]["completion_tokens"] for run in runs if run.get("usage")]
    return {
        "requests": len(runs),
        "completion_tokens_per_request": tokens,
        "decode_tok_s_values": values,
        "median_decode_tok_s": round(statistics.median(values), 6) if values else None,
        "mean_decode_tok_s": round(statistics.mean(values), 6) if values else None,
        "cold_ttft_s": timings[0]["ttft_s"] if timings else None,
        "warm_ttft_s_values": warm,
        "median_warm_ttft_s": round(statistics.median(warm), 6) if warm else None,
        "content_sha256": sorted({run["content_sha256"] for run in runs}),
    }


def _row(number, status, wall, data):
    content = data["choices"][0]["message"]["content"]
    return {
        "run": number,
        "status": status,
        "wall_s": wall,
        "usage": data.get("usage"),
        "timing": data.get("timing"),
        "content": content,
        "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }


def _engine_split(app):
    """The resolved split-K from the engine's own report, or None off the Arc path."""
    kindi = getattr(getattr(app, "state", None), "kindi", None)
    rep = getattr(getattr(kindi, "eng", None), "report", None)
    if not isinstance(rep, dict):
        return None
    keys = ("attn_split", "attn_split_auto", "attn_split_calls")
    return {key: rep[key] for key in keys if key in rep} or None


def _rows_testclient(app, body, runs):
    rows = []
    with TestClient(app) as client:
        for number in range(runs):
            started = time.perf_counter()
            response = client.post("/v1/chat/completions", json=body)
            wall = round(time.perf_counter() - started, 3)
            rows.append(_row(number, response.status_code, wall, response.json()))
        split = _engine_split(app)
    return rows, split


def _rows_uvicorn(app, body, runs):
    """Serve the same app on a real loopback socket and keep one HTTP connection."""
    import uvicorn

    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error", lifespan="on")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="kindi-ab-uvicorn", daemon=True)
    thread.start()
    deadline = time.monotonic() + 120.0
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("the loopback uvicorn server did not start")
    port = server.servers[0].sockets[0].getsockname()[1]
    # A 27B prompt above 4K tokens can take longer than five minutes to prefill on the
    # A770, so the read timeout must cover a cold long-context request.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    rows = []
    split = None
    try:
        for number in range(runs):
            payload = json.dumps(body).encode("utf-8")
            started = time.perf_counter()
            try:
                conn.request("POST", "/v1/chat/completions", body=payload,
                             headers={"Content-Type": "application/json"})
                response = conn.getresponse()
                raw = response.read()
            except (ConnectionError, http.client.RemoteDisconnected):
                conn.close()
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
                conn.request("POST", "/v1/chat/completions", body=payload,
                             headers={"Content-Type": "application/json"})
                response = conn.getresponse()
                raw = response.read()
            wall = round(time.perf_counter() - started, 3)
            if response.status != 200:
                raise RuntimeError("HTTP %s: %s" % (response.status, raw[:2000]))
            rows.append(_row(number, response.status, wall, json.loads(raw)))
    finally:
        conn.close()
        server.should_exit = True
        thread.join(10.0)
        if thread.is_alive():
            raise RuntimeError("the loopback uvicorn server did not stop")
        split = _engine_split(app)
        kindi = getattr(getattr(app, "state", None), "kindi", None)
        if kindi is not None:
            kindi.close()
    return rows, split


def _run(pack, out, runs, ctx, max_tokens, temperature, top_p, top_k, prompt, state_dir,
         transport="testclient", prompt_file=None):
    saved = {name: os.environ.get(name) for name in ("KINDI_DEVICE",) + CLEAR_ENV}
    os.environ["KINDI_DEVICE"] = "intel"
    for name in CLEAR_ENV:
        os.environ.pop(name, None)
    state = state_dir or tempfile.mkdtemp(prefix="kindi-arc-server-ab-")
    prompt_record = prompt
    if prompt_file:
        # A long-context TTFT case: keep the text out of the report, but pin it by hash.
        text = Path(prompt_file).read_text(encoding="utf-8")
        prompt = text
        prompt_record = {
            "file": Path(prompt_file).name,
            "chars": len(text),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
    }
    try:
        cfg = dict(DEFAULTS)
        cfg.update(pack=pack, model_name="bonsai2-2b", ctx=ctx, host="127.0.0.1",
                   port="0", api_key="", state_dir=state, head="exact")
        app = server.create_app(cfg, log=lambda *args, **kwargs: None)
        rows, split = (_rows_uvicorn(app, body, runs) if transport == "uvicorn"
                       else _rows_testclient(app, body, runs))
        result = {
            "measured": time.strftime("%Y-%m-%d"),
            "platform": platform.platform(),
            "transport": transport,
            "pack": _manifest(pack),
            "ctx": ctx,
            "request": dict(body, messages=[{"role": "user", "content": prompt_record}]),
            "engine": split,
            "runs": rows,
            "summary": _summary(rows),
        }
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if state_dir is None:
            shutil.rmtree(state, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure the in-process Kindi server.")
    parser.add_argument("--pack", required=True, help="pack directory with kindi_pack.json")
    parser.add_argument("--out", required=True, help="JSON report to write")
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--prompt-file", default=None,
                        help="read the user prompt from a UTF-8 file (long-context TTFT)")
    parser.add_argument("--transport", choices=("testclient", "uvicorn"), default="testclient",
                        help="in-process ASGI or a real loopback uvicorn server")
    parser.add_argument("--state-dir", default=None)
    args = parser.parse_args(argv)
    result = _run(args.pack, args.out, args.runs, args.ctx, args.max_tokens,
                  args.temperature, args.top_p, args.top_k, args.prompt,
                  args.state_dir, args.transport, args.prompt_file)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
