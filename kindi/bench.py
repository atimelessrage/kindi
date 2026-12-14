"""kindi bench: generation speed at several context positions, prompt-reading speed, the prefill/
decode share of one whole request, and GPU memory.
With KINDI_DEVICE=cpu (or without CuPy) it times the CPU engine with the host clock.

`--json FILE` additionally records the numbers in a machine-readable JSON file, so a recorded
run does not have to be scraped back out of the human log.
"""
import json
import os
import time

from . import runtime as runtime_view

POSITIONS = (100, 2000, 8000, 16000, 24000)
CURVE = (100, 2000, 8000, 16000, 24000)


def curve_positions(ctx):
    """the positions of the generation curve that fit a ctx-token context (each step takes 20 positions), plus the
    deepest 100th position that fits when the context reaches well past the last fixed one (a 43,008-token context
    ends the curve at 42,900); and the fixed positions that do not fit. Issue #33: the curve went missing without a
    word when the context was smaller than the fixed positions."""
    pos = [x for x in CURVE if x + 20 < ctx]
    end = (ctx - 21) // 100 * 100
    if pos and end >= pos[-1] + 4000:
        pos.append(end)
    return pos, [x for x in CURVE if x + 20 >= ctx]
# A request is a prompt plus a reply, so the two rates decide different things: a 4K prompt with a
# 128-token reply spends most of its wall clock in prefill, and tuning decode would not move it.
# `--split-at` times that whole request and reports each phase's share of the clock.
SPLIT_PROMPTS = (4096, 8192)
SPLIT_GENERATED = 128


def _cupy():
    if os.environ.get("KINDI_DEVICE", "gpu") == "cpu":
        return None
    try:
        import cupy as cp
        return cp
    except ImportError:
        return None


def split_prompts(cfg):
    """The prompt lengths `--split-at` asked for ("none"/empty turns the report off).

    Every other token must be a positive integer.  A token used to be dropped when it was
    zero or negative, and text raised a bare ``ValueError``; both now name the valid choices
    before a model is loaded.
    """
    raw = cfg.get("split_at", SPLIT_PROMPTS)
    if isinstance(raw, (list, tuple)):
        values = list(raw)
    else:
        text = str(raw).strip().lower()
        if text in ("", "none", "off"):
            return []
        values = [part.strip() for part in text.split(",") if part.strip()]
    out = []
    for value in values:
        try:
            n = int(str(value).strip())
        except (TypeError, ValueError):
            raise ValueError("prompt lengths must be comma-separated positive integers, or "
                             "none/off (got %r)" % (value,))
        if n <= 0:
            raise ValueError("prompt lengths must be comma-separated positive integers, or "
                             "none/off (got %r)" % (value,))
        out.append(n)
    return out


def request_split(eng, sync, prompt, generated, warmup=True):
    """Time one whole request: a real `prompt`-token prefill, then `generated` greedy steps.

    The batch prefill goes through `feed_batch` when the engine has one - the chunked path the
    server uses. The last prompt token is the first-token step: it produces the sample that the
    next step consumes, so it is timed in `prefill_s` and TTFT, and decode covers the remaining
    `generated - 1` steps. Returns (prefill_s, decode_s, ttft_s), all in seconds; both blocks are
    synced before the clock is read.
    """
    ids = [1 + (i % 977) for i in range(prompt)]

    def feed_all(tokens, start=0):
        if hasattr(eng, "feed_batch"):
            eng.feed_batch(tokens, start)
        else:
            for i, tok in enumerate(tokens):
                eng.feed(tok, start + i)

    if warmup and prompt:
        eng.reset()
        n = min(8, prompt)
        if n > 1:
            feed_all(ids[:n - 1])
        eng.step(ids[n - 1], n - 1)
        sync()
    eng.reset()
    sync()
    request_start = time.perf_counter()
    if generated:
        if prompt > 1:
            feed_all(ids[:-1])
        sync()
        tok = eng.step(ids[-1], prompt - 1)
        sync()
        ttft_s = time.perf_counter() - request_start
        prefill_s = ttft_s
        t0 = time.perf_counter()
        for i in range(1, generated):
            tok = eng.step(tok, prompt + i - 1)
        sync()
        decode_s = time.perf_counter() - t0
    else:
        feed_all(ids)
        sync()
        prefill_s = ttft_s = time.perf_counter() - request_start
        decode_s = 0.0
    return prefill_s, decode_s, ttft_s


def bench_json(result, path):
    """Write one benchmark result as JSON (per-run row)."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)      # a new directory is cheaper than losing a 27B run
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    return path


def run(cfg, log=print):
    """Run one benchmark; an explicit `--dcache` is the engine's slot budget for this run only."""
    dcache = cfg.get("dcache")
    previous = os.environ.get("KINDI_LT_DCACHE")
    if dcache is not None:
        os.environ["KINDI_LT_DCACHE"] = str(int(dcache))
    try:
        return _run(cfg, log=log)
    finally:
        if dcache is not None:
            if previous is None:
                os.environ.pop("KINDI_LT_DCACHE", None)
            else:
                os.environ["KINDI_LT_DCACHE"] = previous


def _run(cfg, log=print):
    try:
        requested_splits = split_prompts(cfg)
    except ValueError as exc:
        log("kindi bench: %s" % exc)
        return 2
    import numpy as np
    cp = _cupy()
    from .engine import make_engine
    pack = cfg["pack"]
    mp = os.path.join(pack, "kindi_pack.json")
    if not os.path.exists(mp):
        log("kindi bench: no pack at %s (kindi_pack.json is missing). Run kindi convert MODEL.gguf first, or select an "
            "installed model with kindi use" % pack)
        return 2
    man = __import__("json").load(open(mp)) if os.path.exists(mp) else {}
    if man.get("backend") in ("kindi_nanbeige", "kindi_kq"):
        if cp is None:
            log("kindi bench: the Nanbeige backend runs only on an NVIDIA GPU (KINDI_DEVICE=cpu is set or CuPy is missing)")
            return 2
        from .nanbeige_cli import bench
        return bench(cfg, man, log=log)
    if man.get("backend") == "kindi_lightning":
        if cp is None:
            log("kindi bench: the Lightning backend runs only on an NVIDIA GPU (KINDI_DEVICE=cpu is set or CuPy is missing)")
            return 2
        from .lightning_cli import bench
        return bench(cfg, man, log=log)
    if man.get("backend") == "kindi_inkling2":
        from .inkling2_cli import bench
        return bench(cfg, man, log=log)
    if man.get("backend") == "kindi_cascade":
        log("kindi bench: the Cascade backend is converter/validator only; GPU K-quant Nemotron-H kernels are pending")
        return 2
    if man.get("backend") == "kindi_gemma4":
        log("kindi bench: the Gemma 4 engine is not wired into this benchmark (the dense loop below drives "
            "prefill/step on Bonsai engines); its gate is `kindi verify`, which has a Gemma 4 reference")
        return 2
    if man.get("backend") == "kindi_dsv41":
        log("kindi bench: DeepSeek V4.1 runs under `python -m kindi.dsv41_server` and its release gate is "
            "dsv41.verify; this benchmark does not drive that engine")
        return 2
    from .vram import VramMonitor
    # sample the card the engine will run on (the cupy device ordinal), not unconditionally GPU 0
    dev = 0
    if cp is not None:
        try:
            dev = int(cp.cuda.Device().id)
        except Exception:                                              # noqa: BLE001 - no usable device: GPU 0
            dev = 0
    vram = VramMonitor(cfg.get("vram_sample_s", 0.5), device=dev) if cfg.get("sample_vram") else None
    if vram is not None:
        vram.start()
    cl = os.path.join(pack, "head_clusters.npz")
    eng = make_engine(pack, ctx=cfg["ctx"], clusters=dict(np.load(cl, allow_pickle=False)) if os.path.exists(cl) else None, log=log,
                       tandem=cfg.get("tandem", "off"), cpu_layers=cfg.get("tandem_cpu_layers"),
                       gpu=cfg.get("tandem_gpu"), kv_cache=cfg.get("kv_cache"))
    if vram is not None:
        vram.mark("loaded")
    # the speculation mode is named before any timing (REQ-0026 A1/A2, same resolver as verify's
    # spec_state and /health): a requested mode whose drafter did not attach is a refusal with exit
    # 2 and no JSON row, never a plain-engine measurement with a spec label.
    from .verify import spec_state
    spec_info_requested = os.environ.get("KINDI_SPEC", "0") or "0"
    spec_mode, spec_line, refusal = spec_state(eng, spec_info_requested)
    log(spec_line)
    if refusal:
        log("FAIL: %s" % refusal)
        if vram is not None:
            vram.stop()
        return 2
    from . import spec as _sp
    _st = _sp.effective_state(eng, spec_info_requested) if spec_mode is not None else None
    _head = (_st or {}).get("head") or {}
    spec_info = {"requested": spec_info_requested, "mode": spec_mode,
                 "head": _head.get("file") if _head.get("state") == "loaded" else None,
                 "head_sha256": (_head.get("sha256") or "")[:12] if _head.get("state") == "loaded" else None,
                 "drafted": None, "accepted": None, "acceptance_ratio": None, "k": None}
    # eng.ctx is the *actual* context (the loader reduces it to fit); the requested one is
    # recorded separately so a reduced run is never mistaken for the requested context.
    result = {"pack": pack, "model": man.get("model"), "ctx": eng.ctx,
              # exact: eng.ctx is the requested context unless the loader reduced it to fit (the
              # 256-token rounding is inside the fit, so any shortfall is a real reduction)
              "ctx_reduced": cfg["ctx"] > eng.ctx, "ctx_requested": cfg["ctx"],
              "tandem": cfg.get("tandem", "off"), "cpu_layers": cfg.get("tandem_cpu_layers"),
              "vram_budget_mib": cfg.get("tandem_vram_mb") or None,
              "vram_reserve_mib": cfg.get("tandem_reserve_mb"),
              "device": "gpu" if cp is not None else "cpu", "read_tok_s": None, "gen_tok_s": {},
              "spec": spec_info,
              "runtime": runtime_view.describe(cfg, eng)}
    if hasattr(eng, "cpu_range"):
        result["cpu_range"] = list(eng.cpu_range)
        result["gpu_range"] = list(eng.gpu_range)
    if cp is not None:
        free, total = cp.cuda.runtime.memGetInfo()
        log("GPU memory: %.0f MiB free of %.0f with a %d-token context" % (free / 2 ** 20, total / 2 ** 20, eng.ctx))
        result["free_mib_after_load"] = round(free / 2 ** 20)
        result["total_mib"] = round(total / 2 ** 20)
        sync = cp.cuda.Device().synchronize
    else:
        log("CPU engine: %s threads, %d-token context" % (os.environ.get("OMP_NUM_THREADS", os.cpu_count()), eng.ctx))
        sync = lambda: None                    # noqa: E731 - the CPU engine returns when the work is done
    eng.reset()

    def timed(fn, n):
        fn(0)                                  # warm-up (first launches compile/load kernels)
        sync()
        t0 = time.perf_counter()
        for i in range(n):
            fn(i)
        sync()
        return (time.perf_counter() - t0) / n * 1000

    ms = timed(lambda i: eng.feed(1000 + i, 10 + i), 20)
    result["read_tok_s"] = round(1000 / ms, 1)
    log("prompt reading:       %5.1f tokens/s" % (1000 / ms))
    # the generation curve is the spec row: under a mode it runs inside spec_begin/spec_end like a
    # server request, so drafted/accepted are counted. Prompt reading and the split below stay plain.
    if spec_mode is not None:
        begin = getattr(eng, "spec_begin", None)
        if begin is not None:
            begin(True)                          # greedy, exactly the server's request path
    modes = [("exact", 0)] + ([("fast", cfg["fast_clusters"])] if eng.hsl is not None else [])
    pos, skip = curve_positions(eng.ctx)
    log("generation curve: positions %s (context %d)" % (", ".join(str(p) for p in pos), eng.ctx))
    if skip:
        log("generation curve: positions %s are past the %d-token context and are not measured" % (
            ", ".join(str(p) for p in skip), eng.ctx))
    for name, M in modes:
        eng.shortlist = M
        for p in pos:
            ms = timed(lambda i: eng.step(2000 + i, p + i), 10)
            result["gen_tok_s"]["%s:%d" % (name, p)] = round(1000 / ms, 1)
            log("generation (%s head) at position %5d: %5.1f tokens/s" % (name, p, 1000 / ms))
    eng.shortlist = 0
    if spec_mode is not None:
        end = getattr(eng, "spec_end", None)
        stats = (end() if end is not None else None) or {}
        drafted = int(stats.get("drafted", 0))
        accepted = int(stats.get("accepted", 0))
        ratio = round(accepted / drafted, 4) if drafted else None
        spec_k = int(getattr(eng, "spec_k", 0) or 0)
        spec_info["drafted"] = drafted
        spec_info["accepted"] = accepted
        spec_info["acceptance_ratio"] = ratio
        spec_info["k"] = spec_k
        log("speculation %s: %d/%d drafts accepted (%.1f%%, k=%d)"
            % (spec_mode, accepted, drafted, (ratio or 0.0) * 100.0, spec_k))
    generated = int(cfg.get("split_generated", SPLIT_GENERATED) or 0)
    splits = {}
    for prompt in requested_splits:
        if generated and prompt + generated > eng.ctx:
            log("request split at %d prompt tokens skipped: %d + %d does not fit the %d-token context"
                % (prompt, prompt, generated, eng.ctx))
            continue
        prefill_s, decode_s, ttft_s = request_split(eng, sync, prompt, generated)
        # Ratings are tokens/s and seconds TTFT; the split does not report ms/step. Keep the
        # seconds unrounded so a fast fake/short run cannot round a real duration to zero.
        total = prefill_s + decode_s
        row = {"prompt_tokens": prompt, "generated_tokens": generated,
               "prefill_s": prefill_s, "decode_s": decode_s, "ttft_s": ttft_s,
               "prefill_share": round(prefill_s / total * 100.0, 1) if total else 0.0,
               "decode_share": round(decode_s / total * 100.0, 1) if total else 0.0,
               "prefill_tok_s": round(prompt / prefill_s, 1) if prefill_s > 0 else None,
               "decode_tok_s": round((generated - 1) / decode_s, 1)
               if decode_s > 0 and generated > 1 else None}
        splits[str(prompt)] = row
        log("request split: %d prompt + %d generated = %.2f s; prefill %.2f s (%4.1f%%) at %.1f "
            "tokens/s, decode %.2f s (%4.1f%%) at %.1f tokens/s, TTFT %.2f s"
            % (prompt, generated, total, prefill_s, row["prefill_share"],
               row["prefill_tok_s"] or 0.0, decode_s, row["decode_share"],
               row["decode_tok_s"] or 0.0, ttft_s))
    if splits:
        result["split"] = splits
    timing = eng.timing_summary() if hasattr(eng, "timing_summary") else None
    if timing is not None:
        result["tandem_timing"] = timing
        log("tandem timing/token: cpu %.1f ms (%d layers) + gpu %.1f ms (%d) + transfer %.2f ms "
            "(%0.1f/token) + head %.1f ms = %.1f ms over %d tokens"
            % (timing["cpu_ms_per_token"], timing["cpu_layers"], timing["gpu_ms_per_token"],
               timing["gpu_layers"], timing["transfer_ms_per_token"], timing["transfers_per_token"],
               timing["head_ms_per_token"], timing["total_ms_per_token"], timing["tokens"]))
    if vram is not None:
        vram.stop()
        s = vram.summary()
        if s.get("available"):
            result["vram_peak"] = s
            log("VRAM peak (sampled, device-wide): %d MiB used (%d MiB over idle), %d MiB free, peak in %s, %d samples"
                % (s["peak_used_mib"], s["peak_delta_mib"], s["peak_free_mib"], s["peak_phase"], s["sample_count"]))
        else:
            result["vram_peak"] = {"available": False, "interval_s": vram.interval}
            log("VRAM peak (sampled): nvidia-smi unavailable, no samples taken")
    if cfg.get("json"):
        try:
            bench_json(result, cfg["json"])
            log("wrote %s" % cfg["json"])
        except OSError as e:                     # the numbers above are still the result
            log("could not write %s (%s); the numbers above are the run" % (cfg["json"], e))
    return 0
