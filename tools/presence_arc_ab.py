#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Served Arc presence A/B: zero, current presence, and the pre-fix full row.

This runs the real ``kindi.server`` app over ``TestClient`` on the Arc engine, with
prompt caching off so every request reads the prompt from the start. The same
prompt/seed/request body is used for all arms; only ``presence_penalty`` changes
(0.0 for ``zero``, 1.5 for ``new`` and ``old``). ``Kindi.sample`` is wrapped only
to record the generated ids, the presence tuple and the sampler duration. The
``old`` arm swaps ``Sampler._presence_candidates`` for the pre-784bf3f full-row
behavior; ``new`` uses the shipped candidate-band path.

This measures the ASGI route, not a listening uvicorn socket, and the sampler
component separately from the server's tokens/s. It is not a model support claim.

    python tools/presence_arc_ab.py --pack ~/.kindi/packs/bonsai-2.5-27b \
      --modes zero,new,old --reps 3 --out three-arm.json
"""
import argparse
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kindi import config as C  # noqa: E402
from kindi import server  # noqa: E402

CLEAR_ENV = (
    "KINDI_TC", "KINDI_TP", "KINDI_SPEC", "KINDI_MTP_HEAD", "KINDI_SPEC_PACK",
    "KINDI_SPEC_DRAFT_HEAD", "KINDI_DSPINE", "KINDI_TANDEM", "KINDI_ARC_PACK",
    "KINDI_ARC_CTX", "KINDI_INTEL_ATTN",
)
SET_ENV = {
    "KINDI_DEVICE": "intel",
    "KINDI_PROMPT_CACHE": "0",
    "KINDI_HEAD": "exact",
    "KINDI_INTEL_SERVER_RESIDENT": "1",
}
DEFAULT_PROMPT = (
    "Write a detailed description of a walk through a forest. Keep writing for at "
    "least 150 words; do not end with a closing sentence."
)


def manifest(pack):
    path = Path(pack) / "kindi_pack.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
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


def _old_presence_candidates(self, temperature, top_k, presence):
    """The pre-784bf3f path: copy and penalize the whole vocabulary row."""
    return self._logits()


def uses_presence_path(mode, presence_penalty):
    """A zero penalty has no presence tuple, even on the new/old arm."""
    return mode != "zero" and bool(presence_penalty)


def chat_request(model, prompt, seed, max_tokens, presence_penalty):
    """The shared chat-completions body; only the penalty differs by arm."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "seed": seed,
        "presence_penalty": presence_penalty,
        "chat_template_kwargs": {"enable_thinking": False},
    }


class SamplerCapture(object):
    """Record one server request's sampler calls and restore the live methods."""

    def __init__(self, kindi, timing=False):
        self.kindi = kindi
        self.timing = timing
        self.current = {"ids": [], "presence": [], "paths": [], "args": []}
        if timing:
            self.current["sample_ms"] = []
        self._old = False
        self._installed = False

    def install(self):
        self._original_sample = self.kindi.sample
        self.sampler = type(self._original_sample)
        self._original_presence = self.sampler._presence_candidates
        self._original_host_topk = self.sampler._host_topk

        def sample(*sample_args: Any, **sample_kwargs: Any) -> int:
            call_args = list(sample_args)
            presence = (call_args[7] if len(call_args) > 7
                        else sample_kwargs.get("presence"))
            self.current["presence"].append(
                None if presence is None else {"pp": float(presence[0]),
                                               "seen": int(presence[1].sum())})
            if not self.current["args"]:
                self.current["args"].append({
                    "temperature": call_args[1], "top_p": call_args[2],
                    "top_k": call_args[3], "min_p": call_args[5],
                    "penalty": None if call_args[6] is None else float(call_args[6][0]),
                })
            started = time.perf_counter() if self.timing else None
            token = self._original_sample(*sample_args, **sample_kwargs)
            if started is not None:
                self.current["sample_ms"].append((time.perf_counter() - started) * 1000.0)
            self.current["ids"].append(int(token))
            return token

        def presence_candidates(sampler, *a, **k):
            self.current["paths"].append("presence")
            if self._old:
                return _old_presence_candidates(sampler, *a, **k)
            return self._original_presence(sampler, *a, **k)

        def host_topk(sampler, *a, **k):
            self.current["paths"].append("host")
            return self._original_host_topk(sampler, *a, **k)

        self.kindi.sample = sample
        self.sampler._presence_candidates = presence_candidates
        self.sampler._host_topk = host_topk
        self._installed = True

    def reset(self):
        for values in self.current.values():
            values.clear()

    def use_old(self, enabled):
        self._old = bool(enabled)

    def restore(self):
        if not self._installed:
            return
        self.kindi.sample = self._original_sample
        self.sampler._presence_candidates = self._original_presence
        self.sampler._host_topk = self._original_host_topk
        self._installed = False


def run_chat(client, capture, *, label, model, prompt, seed, max_tokens,
             presence_penalty, expect_presence):
    """Post one request, slice the capture to its completion count, and validate it."""
    capture.reset()
    body = chat_request(model, prompt, seed, max_tokens, presence_penalty)
    started = time.perf_counter()
    response = client.post("/v1/chat/completions", json=body)
    wall = time.perf_counter() - started
    data = response.json()
    if response.status_code != 200:
        raise RuntimeError("HTTP %s: %s" % (response.status_code, json.dumps(data)[:2000]))
    completion = int((data.get("usage") or {}).get("completion_tokens") or 0)
    ids = list(capture.current["ids"])
    paths = list(capture.current["paths"])
    if len(ids) < completion or len(paths) < completion:
        raise RuntimeError("%s recorded %d ids/%d paths for %d completion tokens"
                           % (label, len(ids), len(paths), completion))
    ids = ids[:completion]
    paths = paths[:completion]
    row = {
        "status": response.status_code, "wall_s": wall,
        "usage": data.get("usage"), "timing": data.get("timing"),
        "content": data["choices"][0]["message"].get("content"),
        "finish_reason": data["choices"][0].get("finish_reason"),
        "ids": ids,
        "presence_path_calls": paths.count("presence"),
        "host_topk_calls": paths.count("host"),
        "sampler_args": capture.current["args"],
        "presence_calls": capture.current["presence"][:completion],
    }
    if capture.timing:
        row["sampled_count"] = len(capture.current["ids"])
        row["sample_ms"] = capture.current["sample_ms"][:completion]
    if expect_presence and row["presence_path_calls"] != completion:
        raise RuntimeError("%s presence path calls %d != %d"
                           % (label, row["presence_path_calls"], completion))
    if not expect_presence and row["host_topk_calls"] != completion:
        raise RuntimeError("%s host top-k calls %d != %d"
                           % (label, row["host_topk_calls"], completion))
    return row


def _median(values):
    return statistics.median(values) if values else None


def _summary(rows):
    out = {}
    for mode in sorted({row["mode"] for row in rows}):
        arm = [row for row in rows if row["mode"] == mode]
        timings = [row["timing"] for row in arm if row.get("timing")]
        samples = [value for row in arm for value in row["sample_ms"]]
        out[mode] = {
            "n": len(arm),
            "completion_tokens": [row["usage"]["completion_tokens"] for row in arm],
            "decode_tok_s": [timing["gen_tok_s"] for timing in timings],
            "median_decode_tok_s": _median([timing["gen_tok_s"] for timing in timings]),
            "gen_s": [timing["gen_s"] for timing in timings],
            "median_gen_s": _median([timing["gen_s"] for timing in timings]),
            "ttft_s": [timing["ttft_s"] for timing in timings],
            "median_ttft_s": _median([timing["ttft_s"] for timing in timings]),
            "wall_s": [row["wall_s"] for row in arm],
            "sample_ms": samples,
            "median_sample_ms": _median(samples),
            "median_sample_ms_total": _median([sum(row["sample_ms"]) for row in arm]),
            "presence_path_calls": [row["presence_path_calls"] for row in arm],
            "host_topk_calls": [row["host_topk_calls"] for row in arm],
            "ids": [row["ids"] for row in arm],
            "content": [row["content"] for row in arm],
            "finish_reason": [row["finish_reason"] for row in arm],
        }
    return out


def _run(args):
    saved_env = {name: os.environ.get(name) for name in SET_ENV}
    saved_env.update({name: os.environ.get(name) for name in CLEAR_ENV})
    state = args.state_dir or tempfile.mkdtemp(prefix="kindi-presence-arc-")
    capture = None
    try:
        os.environ.update(SET_ENV)
        for name in CLEAR_ENV:
            os.environ.pop(name, None)
        cfg = C.load(overrides={
            "pack": args.pack, "model_name": args.model_name,
            "sampling_profile": "publisher", "ctx": args.ctx,
            "host": "127.0.0.1", "port": "8093", "api_key": "",
            "state_dir": state, "head": "exact", "max_tokens": args.max_tokens,
        })
        app = server.create_app(cfg, log=lambda *a, **k: None)
        kindi = app.state.kindi
        capture = SamplerCapture(kindi, timing=True)
        capture.install()

        def one(client, mode, number):
            pp = 0.0 if mode == "zero" else args.presence
            capture.use_old(mode == "old")
            row = run_chat(
                client, capture, label=mode, model=args.model_name,
                prompt=args.prompt, seed=args.seed, max_tokens=args.max_tokens,
                presence_penalty=pp, expect_presence=uses_presence_path(mode, pp),
            )
            row.update({"mode": mode, "run": number, "presence_penalty": pp})
            return row

        rows = []
        with TestClient(app) as client:
            warm = one(client, "zero", -1)
            order = []
            for rep in range(args.reps):
                shift = rep % len(args.modes)
                cycle = args.modes[shift:] + args.modes[:shift]
                if rep % 2:
                    cycle = list(reversed(cycle))
                order.extend(cycle)
            for number, mode in enumerate(order):
                rows.append(one(client, mode, number))
        checks = {
            "ids_length_matches_completion": all(
                len(row["ids"]) == row["usage"]["completion_tokens"] for row in rows),
            "zero_has_no_presence_path": all(
                row["presence_path_calls"] == 0 for row in rows if row["mode"] == "zero"),
            "presence_has_path_per_token": all(
                row["presence_path_calls"] == row["usage"]["completion_tokens"]
                for row in rows if row["mode"] != "zero"),
            "new_and_old_ids_equal": (
                not ({"new", "old"} <= {row["mode"] for row in rows})
                or [row["ids"] for row in rows if row["mode"] == "new"]
                == [row["ids"] for row in rows if row["mode"] == "old"]),
            "zero_vs_presence_divergence": [
                next((i for i, (a, b) in enumerate(zip(
                    zero["ids"], presence["ids"], strict=False)) if a != b),
                     None if len(zero["ids"]) == len(presence["ids"]) else min(
                         len(zero["ids"]), len(presence["ids"])))
                for zero, presence in zip(
                    [row for row in rows if row["mode"] == "zero"],
                    [row for row in rows if row["mode"] != "zero"], strict=False)
            ],
        }
        if not all(checks[key] for key in checks if key != "zero_vs_presence_divergence"):
            raise RuntimeError("sanity checks failed: %s" % json.dumps(checks))
        summary = _summary(rows)
        zero = summary.get("zero", {})
        new = summary.get("new", {})
        old = summary.get("old", {})
        result = {
            "measured": time.strftime("%Y-%m-%d"),
            "platform": platform.platform(),
            "pack": manifest(args.pack),
            "ctx": args.ctx,
            "request": {
                "model": args.model_name, "prompt": args.prompt, "seed": args.seed,
                "max_tokens": args.max_tokens, "modes": args.modes, "reps": args.reps,
                "sampling_profile": cfg["sampling_profile"],
                "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                "presence_penalty": args.presence,
            },
            "warmup": warm,
            "rows": rows,
            "summary": summary,
            "checks": checks,
        }
        if zero and new:
            result["comparison"] = {
                "new_minus_zero_decode_tok_s": new["median_decode_tok_s"] - zero["median_decode_tok_s"],
                "new_minus_zero_decode_pct": 100.0 * (
                    new["median_decode_tok_s"] - zero["median_decode_tok_s"]) / zero["median_decode_tok_s"],
                "new_minus_zero_sample_ms": new["median_sample_ms"] - zero["median_sample_ms"],
                "new_minus_zero_ttft_s": new["median_ttft_s"] - zero["median_ttft_s"],
            }
        if old and new and zero:
            result["comparison"].update({
                "new_minus_old_decode_tok_s": new["median_decode_tok_s"] - old["median_decode_tok_s"],
                "new_minus_old_decode_pct": 100.0 * (
                    new["median_decode_tok_s"] - old["median_decode_tok_s"]) / old["median_decode_tok_s"],
                "old_minus_new_sample_ms": old["median_sample_ms"] - new["median_sample_ms"],
                "old_minus_new_path_overhead_ratio": (
                    (old["median_sample_ms"] - zero["median_sample_ms"])
                    / (new["median_sample_ms"] - zero["median_sample_ms"])),
                "old_minus_new_gen_s": old["median_gen_s"] - new["median_gen_s"],
            })
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        if capture is not None:
            capture.restore()
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if args.state_dir is None:
            shutil.rmtree(state, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="A/B the served Arc presence path.")
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-name", default="bonsai2.5-27b")
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--presence", type=float, default=1.5)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--modes", default="zero,new,old")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--state-dir", default=None)
    args = parser.parse_args(argv)
    args.modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    if not args.modes or any(mode not in ("zero", "new", "old") for mode in args.modes):
        parser.error("--modes must be a comma-separated subset of zero,new,old")
    if args.reps < 1:
        parser.error("--reps must be at least 1")
    result = _run(args)
    for mode in args.modes:
        row = result["summary"][mode]
        print("%-4s ctok=%s decode=%s ttft=%s sample_ms=%s path=%s/%s" % (
            mode, row["completion_tokens"], row["median_decode_tok_s"],
            row["median_ttft_s"], row["median_sample_ms"],
            row["presence_path_calls"], row["host_topk_calls"]))
    print(json.dumps(result.get("comparison", {}), indent=2))
    print("results", args.out)


if __name__ == "__main__":
    main()
