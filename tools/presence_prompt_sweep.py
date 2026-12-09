#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Measure how often presence 1.5 changes generated ids across a prompt set.

The harness runs the real ``kindi.server`` app over ``TestClient`` on the Arc
engine with prompt caching off. For each prompt and seed it sends the same
request twice: ``presence_penalty=0.0`` and ``presence_penalty=1.5``. The only
field that changes between the pair is the penalty; the publisher profile
supplies the sampler settings. It records the generated ids, the first
divergence and the number of differing tokens.

This is a prompt-dependence measurement, not a speed or model-support claim.

    KINDI_DEVICE=intel python tools/presence_prompt_sweep.py \\
      --pack "$HOME/.kindi/packs/bonsai-2.5-27b" \\
      --out docs/benchmarks/2026-12-09-i7-8086k-arc-a770-presence-prompts/sweep.json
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
    "KINDI_INTEL_DEVICE_NAME": "Arc",
    "KINDI_PROMPT_CACHE": "0",
    "KINDI_HEAD": "exact",
    "KINDI_INTEL_SERVER_RESIDENT": "1",
}

FOREST = (
    "Write a detailed description of a walk through a forest. Keep writing for at "
    "least 150 words; do not end with a closing sentence."
)
PROMPTS = (
    ("forest", FOREST),
    ("repeat", "Write the same sentence ten times: The quick brown fox jumps over the lazy dog."),
    ("count", "Count from 1 to 100 in words, separated by commas. Continue until one hundred."),
    ("words", "Write a long list of common English words, one per line. Start with: the, of, "
              "and, to, in, a, is, that, for, it, as, with, his, they, I,"),
    ("capital", "What is the capital of France? Answer in one sentence."),
    ("code", "Write a Python function that reverses a list. Return only the code."),
    ("math", "What is 17 times 23? Show your work."),
    ("recipe", "Give a short recipe for pancakes."),
    ("story", "Write a short story about a lighthouse keeper."),
    ("translate", "Translate 'The cat sleeps on the mat.' into French."),
)
DEFAULT_SEEDS = "20261208,7,42"


def compare_ids(zero, presence):
    """Compare two generated id lists without assuming equal lengths."""
    limit = min(len(zero), len(presence))
    first = next((i for i in range(limit) if zero[i] != presence[i]), None)
    if first is None and len(zero) != len(presence):
        first = limit
    differing = sum(1 for i in range(limit) if zero[i] != presence[i])
    differing += abs(len(zero) - len(presence))
    return {
        "identical": zero == presence,
        "first_diff": first,
        "diff_tokens": differing,
        "common_prefix": limit if first is None else first,
        "zero_len": len(zero),
        "presence_len": len(presence),
    }


def wilson_interval(changed, total, z=1.96):
    """Wilson score interval for a binomial rate, as [low, high]."""
    if not total:
        return [None, None]
    p = changed / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * ((p * (1.0 - p) / total + z * z / (4.0 * total * total)) ** 0.5) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def _median(values):
    return statistics.median(values) if values else None


def summarize(pairs, prompt_names, seeds):
    """Aggregate pair comparisons into a rate and per-prompt breakdown."""
    changed = [pair for pair in pairs if not pair["comparison"]["identical"]]
    per_prompt = []
    for name in prompt_names:
        rows = [pair for pair in pairs if pair["prompt"] == name]
        row_changed = [pair for pair in rows if not pair["comparison"]["identical"]]
        per_prompt.append({
            "prompt": name,
            "pairs": len(rows),
            "changed": len(row_changed),
            "rate": len(row_changed) / len(rows) if rows else None,
            "first_diffs": [pair["comparison"]["first_diff"] for pair in row_changed],
            "seeds_changed": [pair["seed"] for pair in row_changed],
        })
    first_diffs = sorted(pair["comparison"]["first_diff"] for pair in changed)
    differing = [pair["comparison"]["diff_tokens"] for pair in changed]
    buckets = {"same": len(pairs) - len(changed), "0-3": 0, "4-15": 0, "16-47": 0, "48+": 0}
    for value in first_diffs:
        if value <= 3:
            buckets["0-3"] += 1
        elif value <= 15:
            buckets["4-15"] += 1
        elif value <= 47:
            buckets["16-47"] += 1
        else:
            buckets["48+"] += 1
    return {
        "pairs": len(pairs),
        "changed": len(changed),
        "identical": len(pairs) - len(changed),
        "rate": len(changed) / len(pairs) if pairs else None,
        "rate_95_wilson": wilson_interval(len(changed), len(pairs)),
        "prompts": len(prompt_names),
        "prompts_changed": sum(1 for row in per_prompt if row["changed"]),
        "seeds": list(seeds),
        "per_prompt": per_prompt,
        "first_diff_min": min(first_diffs) if first_diffs else None,
        "first_diff_median": _median(first_diffs),
        "first_diff_max": max(first_diffs) if first_diffs else None,
        "diff_tokens_min": min(differing) if differing else None,
        "diff_tokens_median": _median(differing),
        "diff_tokens_max": max(differing) if differing else None,
        "first_diff_buckets": buckets,
    }


def _manifest(pack):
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


def _engine_info(kindi):
    """The loaded engine and the device the OpenCL picker actually selected."""
    runner = getattr(kindi, "runner", None)
    engine = getattr(runner, "eng", None)
    return {
        "class": type(engine).__name__ if engine is not None else None,
        "device_name": getattr(engine, "device_name", None),
        "ctx": getattr(engine, "ctx", None),
    }


def _run(args):
    saved_env = {name: os.environ.get(name) for name in SET_ENV}
    saved_env.update({name: os.environ.get(name) for name in CLEAR_ENV})
    state = args.state_dir or tempfile.mkdtemp(prefix="kindi-presence-prompts-")
    app = None
    sampler = None
    original_sample = None
    original_presence = None
    original_host_topk = None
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
        current = {"ids": [], "presence": [], "args": [], "paths": []}
        original_sample = kindi.sample
        sampler = type(original_sample)
        original_presence = sampler._presence_candidates
        original_host_topk = sampler._host_topk

        def sample(*sample_args: Any, **sample_kwargs: Any) -> int:
            call_args = list(sample_args)
            presence = (call_args[7] if len(call_args) > 7
                        else sample_kwargs.get("presence"))
            current["presence"].append(
                None if presence is None else {"pp": float(presence[0]),
                                               "seen": int(presence[1].sum())})
            if not current["args"]:
                current["args"].append({
                    "temperature": call_args[1], "top_p": call_args[2],
                    "top_k": call_args[3], "min_p": call_args[5],
                    "penalty": None if call_args[6] is None else float(call_args[6][0]),
                })
            token = original_sample(*sample_args, **sample_kwargs)
            current["ids"].append(int(token))
            return token

        def presence_candidates(self, *a, **k):
            current["paths"].append("presence")
            return original_presence(self, *a, **k)

        def host_topk(self, *a, **k):
            current["paths"].append("host")
            return original_host_topk(self, *a, **k)

        kindi.sample = sample
        sampler._presence_candidates = presence_candidates
        sampler._host_topk = host_topk

        def one(client, prompt_name, prompt_text, seed, mode, number,
                max_tokens, control=False):
            current.update({"ids": [], "presence": [], "args": [], "paths": []})
            pp = 0.0 if mode == "zero" else args.presence
            body = {
                "model": args.model_name,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": max_tokens,
                "seed": seed,
                "presence_penalty": pp,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            started = time.perf_counter()
            response = client.post("/v1/chat/completions", json=body)
            wall = time.perf_counter() - started
            data = response.json()
            if response.status_code != 200:
                raise RuntimeError("HTTP %s: %s" % (
                    response.status_code, json.dumps(data)[:2000]))
            completion = int((data.get("usage") or {}).get("completion_tokens") or 0)
            ids = list(current["ids"])
            paths = list(current["paths"])
            if len(ids) < completion:
                raise RuntimeError("%s recorded %d ids for %d completion tokens"
                                   % (mode, len(ids), completion))
            ids = ids[:completion]
            paths = paths[:completion]
            if mode == "zero" and paths.count("host") != completion:
                raise RuntimeError("zero host top-k calls %d != %d"
                                   % (paths.count("host"), completion))
            if mode != "zero" and paths.count("presence") != completion:
                raise RuntimeError("presence path calls %d != %d"
                                   % (paths.count("presence"), completion))
            return {
                "prompt": prompt_name,
                "prompt_text": prompt_text,
                "seed": seed,
                "mode": mode,
                "presence_penalty": pp,
                "run": number,
                "control": control,
                "status": response.status_code,
                "wall_s": wall,
                "usage": data.get("usage"),
                "timing": data.get("timing"),
                "content": data["choices"][0]["message"].get("content"),
                "finish_reason": data["choices"][0].get("finish_reason"),
                "ids": ids,
                "presence_path_calls": paths.count("presence"),
                "host_topk_calls": paths.count("host"),
                "sampler_args": current["args"],
                "presence_calls": current["presence"][:completion],
            }

        prompt_names = [name for name, _text in PROMPTS]
        rows = []
        pairs = []
        with TestClient(app) as client:
            warmup = one(client, "warmup", FOREST, args.seeds[0], "zero", -1,
                         min(8, args.max_tokens))
            number = 0
            for prompt_name, prompt_text in PROMPTS:
                for seed in args.seeds:
                    order = ("zero", "presence") if number % 2 == 0 else ("presence", "zero")
                    got = {}
                    for mode in order:
                        row = one(client, prompt_name, prompt_text, seed, mode,
                                  number, args.max_tokens)
                        rows.append(row)
                        got[mode] = row
                    comparison = compare_ids(got["zero"]["ids"], got["presence"]["ids"])
                    pairs.append({
                        "prompt": prompt_name,
                        "prompt_text": prompt_text,
                        "seed": seed,
                        "order": list(order),
                        "zero_ids": got["zero"]["ids"],
                        "presence_ids": got["presence"]["ids"],
                        "comparison": comparison,
                        "zero_finish_reason": got["zero"]["finish_reason"],
                        "presence_finish_reason": got["presence"]["finish_reason"],
                        "content_equal": got["zero"]["content"] == got["presence"]["content"],
                    })
                    number += 1
            first_name, first_text = PROMPTS[0]
            control = {}
            for mode in ("zero", "presence"):
                control[mode] = one(client, first_name, first_text, args.seeds[0],
                                    mode, number, args.max_tokens, control=True)
                rows.append(control[mode])
        first_pair = pairs[0]
        engine = _engine_info(kindi)
        checks = {
            "all_status_200": all(row["status"] == 200 for row in rows),
            "ids_length_matches_completion": all(
                len(row["ids"]) == (row["usage"] or {}).get("completion_tokens")
                for row in rows),
            "zero_host_topk_per_token": all(
                row["host_topk_calls"] == (row["usage"] or {}).get("completion_tokens")
                for row in rows if row["mode"] == "zero"),
            "presence_path_per_token": all(
                row["presence_path_calls"] == (row["usage"] or {}).get("completion_tokens")
                for row in rows if row["mode"] != "zero"),
            "publisher_sampling": all(
                row["sampler_args"] and row["sampler_args"][0]["temperature"] == 0.7
                and row["sampler_args"][0]["top_p"] == 0.8
                and row["sampler_args"][0]["top_k"] == 20
                and row["sampler_args"][0]["min_p"] == 0.0
                for row in rows),
            "pair_count": len(pairs) == len(PROMPTS) * len(args.seeds),
            "arc_engine_selected": (
                engine["class"] == "ArcEngine"
                and "Arc" in (engine["device_name"] or "")),
            "repeat_control_same": (
                control["zero"]["ids"] == first_pair["zero_ids"]
                and control["presence"]["ids"] == first_pair["presence_ids"]),
        }
        if not all(checks.values()):
            raise RuntimeError("sanity checks failed: %s" % json.dumps(checks))
        summary = summarize(pairs, prompt_names, args.seeds)
        result = {
            "measured": time.strftime("%Y-%m-%d"),
            "platform": platform.platform(),
            "pack": _manifest(args.pack),
            "engine": engine,
            "ctx": args.ctx,
            "environment": {
                "device": "intel", "device_hint": "Arc",
                "resident": True, "prompt_cache": False, "head": "exact",
            },
            "request": {
                "model": args.model_name,
                "sampling_profile": cfg["sampling_profile"],
                "presence_penalty": args.presence,
                "seeds": args.seeds,
                "max_tokens": args.max_tokens,
                "prompts": len(PROMPTS),
                "chat_template_kwargs": {"enable_thinking": False},
            },
            "prompts": [{"name": name, "prompt": text} for name, text in PROMPTS],
            "warmup": warmup,
            "rows": rows,
            "pairs": pairs,
            "repeat_control": control,
            "summary": summary,
            "checks": checks,
        }
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        if sampler is not None:
            if original_presence is not None:
                sampler._presence_candidates = original_presence
            if original_host_topk is not None:
                sampler._host_topk = original_host_topk
        if app is not None and original_sample is not None:
            app.state.kindi.sample = original_sample
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if args.state_dir is None:
            shutil.rmtree(state, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Measure how often presence 1.5 changes generated ids.")
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-name", default="bonsai2.5-27b")
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--presence", type=float, default=1.5)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS,
                        help="comma-separated positive integers")
    parser.add_argument("--state-dir", default=None)
    args = parser.parse_args(argv)
    try:
        args.seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    except ValueError:
        parser.error("--seeds must be comma-separated integers")
    if not args.seeds or any(seed <= 0 for seed in args.seeds):
        parser.error("--seeds must be positive integers")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not repeat")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    result = _run(args)
    summary = result["summary"]
    print("pairs=%d changed=%d (%.1f%%, 95%% Wilson %.1f-%.1f%%) prompts_changed=%d/%d" % (
        summary["pairs"], summary["changed"], 100.0 * summary["rate"],
        100.0 * summary["rate_95_wilson"][0], 100.0 * summary["rate_95_wilson"][1],
        summary["prompts_changed"], summary["prompts"]))
    print("first_diff min/median/max=%s/%s/%s diff_tokens=%s/%s/%s" % (
        summary["first_diff_min"], summary["first_diff_median"], summary["first_diff_max"],
        summary["diff_tokens_min"], summary["diff_tokens_median"],
        summary["diff_tokens_max"]))
    print("engine=%s device=%s" % (result["engine"]["class"],
                                    result["engine"]["device_name"]))
    print("results", args.out)


if __name__ == "__main__":
    main()
