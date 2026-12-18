#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Deterministic Arc A770 regression checks for the 2B, 4B, 9B, 27B and Qwen4 paths.

The hardware-gated pytest files check the engine contracts, but a prefill or
long-context change needs one repeatable command that records the model identity,
the exact token ids and the timing of the same fixed case.  This tool is that
command.  It does not sample: every Bonsai case is greedy, and the Qwen4 case
compares the recorded ids for one raw prompt.

Cases
-----
``2b``, ``4b``, ``9b`` and ``27b``
    Feed a fixed token prefix to ``ArcEngine`` and a CPU ``Engine``.  For each
    step both engines receive the same (CPU) token, so a mismatch is pinned to a
    position instead of cascading.  The ids must be equal and the full logits must
    be within ``atol=rtol=2e-3``.  The CPU run is the oracle.
``qwen4``
    Run ``tools/qwen4_arc_reference.py`` on the fixed prompt
    ``The capital of France is`` with two greedy tokens and require
    ``[11751, 13]`` (``" Paris."``).  This is an ids check, not a token-exact
    comparison: the native Qwen4 reference has no llama.cpp golden.

Preflight and long-context use
------------------------------
``--prefix-ids`` and ``--fill-to`` build a deterministic prompt of a chosen
length by repeating the seed prefix.  ``--expected-ids`` or ``--golden`` replace
the CPU oracle, so a long case recorded once can be checked quickly after a
prefill change.  ``--save-golden`` writes the CPU oracle's ids in that format.
``--ctx`` selects the context; the harness refuses a prompt that does not fit.

The report contains no absolute model paths.  Exit code 0 means every requested
case passed; 1 means a token mismatch; 2 means a setup error (missing model,
missing card, refused pack or failed subprocess).  A missing model is never a
skipped pass.  This is a regression gate, not a speed or support claim.

Examples
--------
    python tools/arc_regression.py --check 2b \
      --pack-2b "$HOME/.kindi/packs/bonsai-2b" --json-out 2b.json

    python tools/arc_regression.py --check 27b \
      --pack-27b "$HOME/.kindi/packs/bonsai-2.5-27b"

    python tools/arc_regression.py --check 4b \
      --pack-4b "$HOME/.kindi/packs/bonsai-4b" --fill-to 4096 --ctx 8192

    python tools/arc_regression.py --check qwen4 \
      --qwen4-model /path/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf

    python tools/arc_regression.py --check all \
      --pack-2b ... --pack-4b ... --pack-9b ... --pack-27b ... \
      --qwen4-model ... --json-out all.json
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import overload

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA = 1
DEFAULT_PREFIX = (128, 2562, 2027, 31823)
QWEN4_PROMPT = "The capital of France is"
QWEN4_IDS = (11751, 13)
BONSAI_NEW = 3
QWEN4_NEW = 2
ATOL = 2e-3
RTOL = 2e-3
PACK_IDENTITY = {
    "2b": (24, "2b", "36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa"),
    "4b": (32, "4b", "56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60"),
    "9b": (32, "9b", "3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b"),
    "27b": (64, "27b", "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"),
}

CLEAR_ENV = (
    "KINDI_DEVICE", "KINDI_TC", "KINDI_TP", "KINDI_SPEC", "KINDI_MTP_HEAD",
    "KINDI_SPEC_PACK", "KINDI_SPEC_DRAFT_HEAD", "KINDI_DSPINE", "KINDI_TANDEM",
    "KINDI_KV", "KINDI_INTEL_RESIDENT", "KINDI_INTEL_ATTN",
    "KINDI_INTEL_ATTN_SPLIT", "KINDI_INTEL_ATTN_FUSED", "KINDI_INTEL_ATTN_GROUPN",
    "KINDI_INTEL_PARTS", "KINDI_INTEL_FOLD_LANES", "KINDI_INTEL_GDN_SPLIT",
    "KINDI_INTEL_GDN_ROWS", "KINDI_INTEL_PREFILL",
    "KINDI_INTEL_SERVER_RESIDENT", "KINDI_INTEL_GATES", "KINDI_INTEL_DELTA",
    "KINDI_INTEL_FUSE", "KINDI_INTEL_ARGMAX", "KINDI_INTEL_DEVICE_NAME",
    "KINDI_ARC_PACK", "KINDI_ARC_CTX", "KINDI_PROMPT_CACHE",
)
SET_ENV = {"KINDI_INTEL_SERVER_RESIDENT": "1", "KINDI_PROMPT_CACHE": "0"}


class SetupError(Exception):
    """The case could not run, as distinct from a token mismatch."""


def _today():
    return time.strftime("%Y-%m-%d")


def _resolve(path):
    return Path(os.path.expandvars(os.path.expanduser(str(path)))).resolve()


@overload
def parse_ids(text: str | list | tuple, what: str = "ids") -> list[int]: ...


@overload
def parse_ids(text: None, what: str = "ids") -> None: ...


def split_setting(value):
    """The explicit ``KINDI_INTEL_ATTN_SPLIT`` value.

    ``0`` must be written, not left unset: since 2026-12-11 an unset value on the
    resident server engine selects ``auto``, so a control would silently run a split.
    """
    return str(value or "0").strip().lower()


def parse_ids(text, what="ids"):
    """Parse ``1,2, 3`` or a list into a non-empty list of non-negative ints."""
    if text is None:
        return None
    if isinstance(text, (list, tuple)):
        parts = list(text)
    else:
        parts = [part.strip() for part in str(text).replace(" ", "").split(",")
                 if part.strip()]
    if not parts:
        raise SetupError("%s is empty" % what)
    try:
        ids = [int(str(part).strip(), 10) for part in parts]
    except (TypeError, ValueError) as exc:
        raise SetupError("%s must be comma-separated integers, got %r" % (what, text)) from exc
    if any(value < 0 for value in ids):
        raise SetupError("%s must not contain negative token ids" % what)
    return ids


def extend_ids(seed, length=None):
    """Repeat a seed prefix to exactly ``length`` ids, or return the seed."""
    seed = [int(value) for value in seed]
    if not seed:
        raise SetupError("the prefix is empty")
    if length is None:
        return seed
    if length < 1:
        raise SetupError("--fill-to must be at least 1")
    if length < len(seed):
        raise SetupError("--fill-to %d is shorter than the %d-token seed prefix"
                         % (length, len(seed)))
    repeats = (length + len(seed) - 1) // len(seed)
    return (seed * repeats)[:length]


def compare_ids(expected, got):
    """Return the first differing index and an exact-match flag."""
    expected = [int(value) for value in expected]
    got = [int(value) for value in got]
    first = None
    for index, (want, have) in enumerate(zip(expected, got, strict=False)):
        if want != have:
            first = index
            break
    if first is None and len(expected) != len(got):
        first = min(len(expected), len(got))
    return {"ok": first is None, "first_diff": first,
            "expected_len": len(expected), "got_len": len(got)}


def ids_sha256(ids):
    return hashlib.sha256(",".join(str(int(value)) for value in ids).encode("ascii")).hexdigest()


def manifest(pack):
    """Read only the artifact facts, never the absolute pack path."""
    pack = Path(pack)
    path = pack / "kindi_pack.json"
    if not path.is_file():
        raise SetupError("pack %s has no kindi_pack.json" % pack.name)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SetupError("pack %s has an unreadable kindi_pack.json: %s" % (pack.name, exc)) from exc
    dims = data.get("dimensions") or {}
    return {
        "pack": pack.name,
        "model": data.get("model"),
        "source_format": data.get("source_format"),
        "source_sha256": data.get("source_sha256"),
        "trit_pack": data.get("trit_pack"),
        "layers": dims.get("layers"),
        "width": dims.get("width"),
    }


def _require_pack(check, info):
    """Refuse anything but the measured pack before the CPU oracle can agree with it."""
    layers, marker, source = PACK_IDENTITY[check]
    model = str(info.get("model") or "")
    if (info.get("layers") != layers or marker not in model.lower()
            or info.get("source_sha256") != source):
        raise SetupError(
            "the %s case needs the measured %d-layer %s pack (source %s), but %s has "
            "%r layers, model %r and source %r"
            % (check, layers, marker.upper(), source[:12], info.get("pack"),
               info.get("layers"), info.get("model"), info.get("source_sha256")))
    if info.get("trit_pack") not in (None, 4):
        raise SetupError("the %s case needs the measured 4-trit pack, but %s has trit_pack %r"
                         % (check, info.get("pack"), info.get("trit_pack")))


def device_report(engine):
    report = getattr(engine, "report", None) or {}
    info = report.get("device") or {}
    return {
        "name": info.get("name") or getattr(engine, "device_name", None),
        "driver_version": info.get("driver_version"),
        "global_mem_mib": info.get("global_mem_mib"),
        "compute_units": info.get("compute_units"),
        "kv": getattr(engine, "kv", None),
        "vocab": int(getattr(engine, "ylog_n", 0) or 0),
    }


def _env_saved():
    return {name: os.environ.get(name) for name in CLEAR_ENV + tuple(SET_ENV)}


def _env_clean():
    for name in CLEAR_ENV:
        os.environ.pop(name, None)
    os.environ.update(SET_ENV)


def _env_restore(saved):
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def load_golden(path, check, prefix, n_new, ctx, source_sha256):
    """Load a recorded expected-id list and verify the case, pack and context."""
    path = _resolve(path)
    if not path.is_file():
        raise SetupError("golden file %s does not exist" % path.name)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SetupError("golden file %s is not JSON: %s" % (path.name, exc)) from exc
    if data.get("check") not in (check, "bonsai"):
        raise SetupError("golden file %s is for check %r, not %r"
                         % (path.name, data.get("check"), check))
    if [int(value) for value in data.get("prefix_ids") or []] != list(prefix):
        raise SetupError("golden file %s has a different prefix" % path.name)
    if int(data.get("n_new") or 0) != int(n_new):
        raise SetupError("golden file %s has n_new %r, not %d"
                         % (path.name, data.get("n_new"), n_new))
    if int(data.get("ctx") or 0) != int(ctx):
        raise SetupError("golden file %s has ctx %r, not %d"
                         % (path.name, data.get("ctx"), ctx))
    if data.get("source_sha256") != source_sha256:
        raise SetupError("golden file %s is for another pack source" % path.name)
    ids = parse_ids(data.get("expected_ids"), "golden expected_ids")
    if len(ids) != int(n_new):
        raise SetupError("golden file %s has %d ids, expected %d"
                         % (path.name, len(ids), n_new))
    return ids


def save_golden(path, check, prefix, n_new, ids, ctx, source_sha256):
    """Write a golden file that can replace the CPU oracle later."""
    path = _resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"schema": SCHEMA, "check": check, "prefix_ids": list(prefix),
            "n_new": int(n_new), "ctx": int(ctx), "source_sha256": source_sha256,
            "expected_ids": [int(value) for value in ids]}
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def extract_json(text):
    """Read the first JSON object in command output, ignoring leading log lines."""
    start = str(text).find("{")
    if start < 0:
        raise SetupError("the Qwen4 reference printed no JSON object")
    try:
        return json.JSONDecoder().raw_decode(str(text)[start:])[0]
    except ValueError as exc:
        raise SetupError("the Qwen4 reference printed invalid JSON: %s" % exc) from exc


def _run_bonsai(check, pack, ctx, prefix, n_new, args):
    import numpy as np

    from kindi import cpu, intel_engine

    info = manifest(pack)
    _require_pack(check, info)
    expected: list[int] | None = None
    oracle = "cpu"
    if args.golden:
        expected = load_golden(args.golden, check, prefix, n_new, args.ctx,
                               info.get("source_sha256"))
        oracle = "golden"
    elif args.expected_ids:
        expected = parse_ids(args.expected_ids, "expected ids")
        assert expected is not None
        oracle = "given"
        if len(expected) != n_new:
            raise SetupError("--expected-ids has %d ids, but --n-new is %d"
                             % (len(expected), n_new))

    saved = _env_saved()
    _env_clean()
    # Always write the value: unset now means `auto`, so an explicit 0 must stay 0.
    os.environ["KINDI_INTEL_ATTN_SPLIT"] = split_setting(args.attn_split)
    engine = reference = None
    try:
        try:
            engine = intel_engine.ArcEngine(str(pack), ctx=ctx, log=lambda *a: None)
        except SystemExit as exc:
            raise SetupError(str(exc) or "the Arc engine refused this pack") from exc
        except Exception as exc:
            raise SetupError("could not open the Arc engine: %s" % exc) from exc
        if oracle == "cpu":
            try:
                reference = cpu.Engine(str(pack), ctx=ctx, threads=args.threads, log=None)
            except Exception as exc:
                raise SetupError("could not open the CPU oracle: %s" % exc) from exc

        wall = time.perf_counter()
        started = time.perf_counter()
        for pos, token in enumerate(prefix[:-1]):
            engine.feed(token, pos)
        prefill_s = time.perf_counter() - started
        cpu_prefill_s = None
        if reference is not None:
            started = time.perf_counter()
            for pos, token in enumerate(prefix[:-1]):
                reference.feed(token, pos)
            cpu_prefill_s = time.perf_counter() - started

        got = []
        expected_ids = []
        step_s = []
        cpu_step_s = []
        dlogits = []
        logits_ok = True
        current = int(prefix[-1])
        pos = len(prefix) - 1
        for _ in range(n_new):
            started = time.perf_counter()
            have = int(engine.step(current, pos))
            step_s.append(time.perf_counter() - started)
            got.append(have)
            if reference is not None:
                started = time.perf_counter()
                want = int(reference.step(current, pos))
                cpu_step_s.append(time.perf_counter() - started)
                expected_ids.append(want)
                delta = float(np.max(np.abs(
                    np.asarray(engine.ylog, dtype=np.float64)
                    - np.asarray(reference.logits, dtype=np.float64))))
                dlogits.append(delta)
                logits_ok = logits_ok and bool(
                    np.allclose(engine.ylog, reference.logits, atol=ATOL, rtol=RTOL))
                current = want
            else:
                current = have
            pos += 1
        wall_s = time.perf_counter() - wall
        logits_file = None
        if args.save_logits:
            path = _resolve(args.save_logits)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.asarray(engine.ylog, dtype=np.float32))
            logits_file = path.name
        if reference is None:
            assert expected is not None
            expected_ids = list(expected)
        result = compare_ids(expected_ids, got)
        engine_report = getattr(engine, "report", None) or {}
        checks = {
            "generated_n": len(got) == n_new,
            "ids_exact": bool(result["ok"]),
            "logits_within_tolerance": (bool(logits_ok) if reference is not None else None),
        }
        report = {
            "schema": SCHEMA,
            "measured": _today(),
            "platform": platform.platform(),
            "check": check,
            "ok": all(value is not False for value in checks.values()),
            "oracle": oracle,
            "pack": info,
            "ctx": ctx,
            "prefix_ids": list(prefix),
            "prefix_len": len(prefix),
            "n_new": n_new,
            "expected_ids": expected_ids,
            "got_ids": got,
            "first_diff": result["first_diff"],
            "ids_sha256": ids_sha256(got),
            "max_abs_dlogit": (max(dlogits) if dlogits else None),
            "attn_split": int(engine_report.get("attn_split", 0)),
            "attn_split_requested": str(args.attn_split),
            "attn_split_auto": bool(engine_report.get("attn_split_auto", False)),
            "attn_split_calls": int(engine_report.get("attn_split_calls", 0)),
            "attn_split_modes": list(engine_report.get("attn_split_modes", [])),
            "gemv_f16_scales": bool(engine_report.get("gemv_f16_scales", False)),
            "logits_file": logits_file,
            "timings": {
                "wall_s": round(wall_s, 6),
                "prefill_s": round(prefill_s, 6),
                "cpu_prefill_s": (round(cpu_prefill_s, 6)
                                  if cpu_prefill_s is not None else None),
                "first_step_s": round(step_s[0], 6),
                "decode_s": [round(value, 6) for value in step_s[1:]],
                "cpu_step_s": [round(value, 6) for value in cpu_step_s],
            },
            "device": device_report(engine),
            "checks": checks,
        }
        if args.save_golden:
            if oracle != "cpu":
                raise SetupError("--save-golden needs the CPU oracle, not --expected-ids/--golden")
            save_golden(args.save_golden, check, prefix, n_new, expected_ids, args.ctx,
                        info.get("source_sha256"))
        return report
    except SetupError:
        raise
    except Exception as exc:
        raise SetupError("the %s check failed: %s" % (check, exc)) from exc
    finally:
        if reference is not None:
            try:
                reference.close()
            except Exception:
                pass
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        _env_restore(saved)


def _qwen4_options(args):
    options = ["--device", args.device, "--prompt", args.prompt]
    if args.hot_gb is not None:
        options += ["--hot-gb", str(args.hot_gb)]
    return options


def _qwen4_command(args, model, n_new):
    """The one place that builds the Qwen4 reference command."""
    return ([sys.executable, str(ROOT / "tools" / "qwen4_arc_reference.py"),
             "--model", str(model)] + _qwen4_options(args)
            + ["--n-new", str(n_new), "--json"])


def _run_qwen4(args):
    model = _resolve(args.qwen4_model)
    if not model.is_file():
        raise SetupError("the Qwen4 model %s does not exist" % model.name)
    n_new = args.n_new if args.n_new is not None else QWEN4_NEW
    if n_new < 1:
        raise SetupError("--n-new must be at least 1")
    if args.golden or args.save_golden:
        raise SetupError("the Qwen4 case uses fixed ids; --golden/--save-golden are for the Bonsai cases")
    expected = parse_ids(args.expected_ids, "expected ids") if args.expected_ids else list(QWEN4_IDS)
    if len(expected) != n_new:
        raise SetupError("the Qwen4 expected ids have %d entries, but --n-new is %d"
                         % (len(expected), n_new))
    command = _qwen4_command(args, model, n_new)
    env = os.environ.copy()
    for name in CLEAR_ENV:
        env.pop(name, None)
    env["KINDI_ROWS_PREFETCH"] = "0"
    started = time.perf_counter()
    try:
        proc = subprocess.run(command, cwd=str(ROOT), env=env, capture_output=True,
                              text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired as exc:
        raise SetupError("the Qwen4 reference exceeded %d s" % args.timeout) from exc
    wall_s = time.perf_counter() - started
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-1:] or [""]
        print("qwen4 stderr: %s" % tail[0], file=sys.stderr)
        raise SetupError("the Qwen4 reference exited %d" % proc.returncode)
    data = extract_json(proc.stdout)
    tokens = data.get("tokens")
    if not isinstance(tokens, list) or any(not isinstance(value, int) for value in tokens):
        raise SetupError("the Qwen4 reference returned no integer token list")
    result = compare_ids(expected, tokens)
    checks = {"generated_n": len(tokens) == n_new, "ids_match": bool(result["ok"])}
    return {
        "schema": SCHEMA,
        "measured": _today(),
        "platform": platform.platform(),
        "check": "qwen4",
        "ok": all(value is not False for value in checks.values()),
        "oracle": "fixed",
        "model": {"name": model.name, "layers": data.get("layers")},
        "prompt": args.prompt,
        "prompt_ids": data.get("prompt_ids"),
        "n_new": n_new,
        "expected_ids": expected,
        "got_ids": tokens,
        "text": data.get("text"),
        "first_diff": result["first_diff"],
        "ids_sha256": ids_sha256(tokens),
        "timings": {
            "wall_s": round(wall_s, 6),
            "load_s": data.get("load_s"),
            "prompt_s": data.get("prompt_s"),
            "decode_s": data.get("token_s"),
        },
        "hot": data.get("hot"),
        "device": {"name": args.device},
        "checks": checks,
    }


def _run_case(check, args):
    if check == "qwen4":
        return _run_qwen4(args)
    pack = {"2b": args.pack_2b, "4b": args.pack_4b, "9b": args.pack_9b,
            "27b": args.pack_27b}[check]
    if not pack:
        raise SetupError("set --pack-%s or KINDI_ARC_%s_PACK"
                         % (check, check.upper()))
    pack = _resolve(pack)
    if not pack.is_dir():
        raise SetupError("the %s pack %s is not a directory" % (check, pack.name))
    prefix = extend_ids(parse_ids(args.prefix_ids or DEFAULT_PREFIX, "prefix ids"),
                        args.fill_to)
    n_new = args.n_new if args.n_new is not None else BONSAI_NEW
    if n_new < 1:
        raise SetupError("--n-new must be at least 1")
    if args.ctx < len(prefix) + n_new:
        raise SetupError("--ctx %d cannot hold %d prompt + %d new tokens"
                         % (args.ctx, len(prefix), n_new))
    return _run_bonsai(check, pack, args.ctx, prefix, n_new, args)


def aggregate(reports):
    rows = list(reports)
    ok = all(bool(row.get("ok")) for row in rows)
    return {
        "schema": SCHEMA,
        "measured": _today(),
        "platform": platform.platform(),
        "check": "all",
        "ok": ok,
        "cases": rows,
        "checks": {row.get("check"): bool(row.get("ok")) for row in rows},
    }


def _child_command(check, args, out):
    command = [sys.executable, str(Path(__file__).resolve()),
               "--check", check, "--ctx", str(args.ctx), "--threads", str(args.threads),
               "--json-out", str(out), "--quiet"]
    if args.prefix_ids:
        command += ["--prefix-ids", args.prefix_ids]
    if args.fill_to:
        command += ["--fill-to", str(args.fill_to)]
    if args.n_new is not None:
        command += ["--n-new", str(args.n_new)]
    if str(args.attn_split or "0").strip().lower() != "0":
        command += ["--attn-split", str(args.attn_split)]
    if check == "2b":
        command += ["--pack-2b", args.pack_2b]
    elif check == "4b":
        command += ["--pack-4b", args.pack_4b]
    elif check == "9b":
        command += ["--pack-9b", args.pack_9b]
    elif check == "27b":
        command += ["--pack-27b", args.pack_27b]
    else:
        command += (["--qwen4-model", args.qwen4_model] + _qwen4_options(args)
                    + ["--timeout", str(args.timeout)])
    return command


def _run_all(args):
    for check, value, is_dir in (("2b", args.pack_2b, True),
                                 ("4b", args.pack_4b, True),
                                 ("9b", args.pack_9b, True),
                                 ("27b", args.pack_27b, True),
                                 ("qwen4", args.qwen4_model, False)):
        if not value:
            raise SetupError("--check all needs --pack-2b, --pack-4b, --pack-9b, "
                             "--pack-27b and --qwen4-model")
        path = _resolve(value)
        if is_dir and not path.is_dir():
            raise SetupError("the %s pack %s is not a directory" % (check, path.name))
        if not is_dir and not path.is_file():
            raise SetupError("the Qwen4 model %s does not exist" % path.name)
        if is_dir:
            _require_pack(check, manifest(path))
    if args.expected_ids or args.golden or args.save_golden:
        raise SetupError("--expected-ids/--golden/--save-golden are per case; run one check")
    reports = []
    with tempfile.TemporaryDirectory(prefix="kindi-arc-regression-") as temp:
        for check in ("2b", "4b", "9b", "27b", "qwen4"):
            out = Path(temp) / ("%s.json" % check)
            try:
                proc = subprocess.run(_child_command(check, args, out), cwd=str(ROOT),
                                      capture_output=True, text=True,
                                      timeout=args.timeout)
            except subprocess.TimeoutExpired:
                print("%s timed out after %d s" % (check, args.timeout), file=sys.stderr)
                reports.append({"schema": SCHEMA, "measured": _today(), "check": check,
                                "ok": False, "setup_error": True,
                                "error": "the %s subprocess exceeded %d s"
                                         % (check, args.timeout)})
                continue
            if out.is_file():
                try:
                    reports.append(json.loads(out.read_text(encoding="utf-8")))
                    continue
                except ValueError:
                    pass
            if proc.stderr:
                print("%s stderr: %s" % (check, proc.stderr.strip().splitlines()[-1]),
                      file=sys.stderr)
            reports.append({"schema": SCHEMA, "measured": _today(), "check": check,
                            "ok": False, "setup_error": True,
                            "error": "the %s subprocess exited %d" % (check, proc.returncode)})
    return aggregate(reports)


def _write(path, report):
    path = _resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _print_summary(report, quiet=False):
    if quiet:
        return
    if report.get("cases"):
        for row in report["cases"]:
            state = "PASS" if row.get("ok") else "FAIL"
            ids = row.get("got_ids") or []
            print("%-5s %s ids=%s" % (row.get("check"), state, ids))
            if row.get("error"):
                print("  %s: %s" % (row.get("check"), row["error"]), file=sys.stderr)
        print("OVERALL %s" % ("PASS" if report.get("ok") else "FAIL"))
        return
    print("%s %s ids=%s" % (report.get("check"), "PASS" if report.get("ok") else "FAIL",
                            report.get("got_ids") or []))
    if report.get("error"):
        print(report["error"], file=sys.stderr)


def build_parser():
    parser = argparse.ArgumentParser(description="Deterministic Arc A770 regression checks.")
    parser.add_argument("--check", choices=("2b", "4b", "9b", "27b", "qwen4", "all"),
                        default="all")
    parser.add_argument("--pack-2b", default=os.environ.get("KINDI_ARC_2B_PACK")
                        or os.environ.get("KINDI_ARC_PACK"))
    parser.add_argument("--pack-4b", default=os.environ.get("KINDI_ARC_4B_PACK"))
    parser.add_argument("--pack-9b", default=os.environ.get("KINDI_ARC_9B_PACK"))
    parser.add_argument("--pack-27b", default=os.environ.get("KINDI_ARC_27B_PACK"))
    parser.add_argument("--qwen4-model", default=os.environ.get("KINDI_QWEN4_MODEL")
                        or os.environ.get("KINDI_QWEN4_TEST_FILE"))
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--prefix-ids", default=",".join(str(value) for value in DEFAULT_PREFIX))
    parser.add_argument("--fill-to", type=int, default=None)
    parser.add_argument("--n-new", type=int, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--expected-ids", default=None)
    parser.add_argument("--attn-split", default="0",
                        help="B1: 0 keeps attn_decode_wg; 2..16 split keys/head; "
                             "auto uses the measured K (32 on the 8-head 2B and 24-head "
                             "27B, 16 on the 16-head 4B/9B)")
    parser.add_argument("--save-logits", default=None)
    parser.add_argument("--golden", default=None)
    parser.add_argument("--save-golden", default=None)
    parser.add_argument("--prompt", default=QWEN4_PROMPT)
    parser.add_argument("--device", default="Arc")
    parser.add_argument("--hot-gb", type=float, default=None,
                        help="Qwen4 expert hot-set budget in GiB (default: auto-sized from the device)")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.ctx < 1:
            raise SetupError("--ctx must be at least 1")
        if args.threads < 1:
            raise SetupError("--threads must be at least 1")
        if args.timeout < 1:
            raise SetupError("--timeout must be at least 1")
        split = str(args.attn_split or "0").strip().lower()
        if split != "auto" and split != "0":
            try:
                value = int(split)
            except ValueError as exc:
                raise SetupError("--attn-split must be 0, auto or 2..16") from exc
            if not 2 <= value <= 16:
                raise SetupError("--attn-split must be 0, auto or 2..16")
        report = _run_all(args) if args.check == "all" else _run_case(args.check, args)
        code = 2 if any(row.get("setup_error") for row in report.get("cases", [])) else (
            0 if report.get("ok") else 1)
    except SetupError as exc:
        report = {"schema": SCHEMA, "measured": _today(), "check": args.check,
                  "ok": False, "setup_error": True, "error": str(exc)}
        code = 2
    if args.json_out:
        _write(args.json_out, report)
    _print_summary(report, args.quiet)
    return code


if __name__ == "__main__":
    sys.exit(main())
