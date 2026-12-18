"""kindi - command line.

  kindi convert MODEL.gguf      build the weight pack from a PTQ1_0/PQ2_0/Q2_0 GGUF (once; ~1 minute)
  kindi fast-head               build the cluster file for the fast head (optional; ~2 minutes)
  kindi verify                  check greedy output against llama.cpp's reference (token for token)
  kindi selftest                prove the pack, tokenizer, engine and HTTP route work (one short generation)
  kindi bench                   measure speed and GPU memory
  kindi kld                     teacher-forced KLD quality gate for lossy K/V caches (vs fp16)
  kindi calibrate               measure the per-machine tuning once (5-trit configs, placement, draft length)
  kindi plan                    dry-run placement report (no weights loaded; --assume-vram-gib tests a card's split)
  kindi serve                   run the OpenAI-compatible server
  kindi chat                    chat in the terminal (no server needed; saves the session unless --no-record;
                                --resume SESSION_ID continues a saved session in place)
  kindi sessions                list, triage, tag and export chat sessions as raw markdown
  kindi head exact|fast         choose the output head of a running server (next request, no restart)
  kindi info                    show the configuration, the pack and the GPU
  kindi caps                    what each card and this CPU can do (and which Kindi paths that enables)
  kindi autotune                measure the placements for this model here and rank them (one bench each)
  kindi backends                list backend plugins registered in the plugin registry
  kindi connect [AGENT]         point a coding agent (opencode, claude, codex, pi, hermes, openclaw) at the server;
                                --dry-run shows the change, --undo AGENT puts the old settings back
Global options: --config FILE, --pack DIR, --state-dir DIR, --ctx N.
Tandem: verify/bench/serve/chat accept --tandem cpu-first|gpu-first --tandem-cpu-layers N|LIST|gdn:N
        and --tandem-gpu auto|plan|plain (the plan engine owner frees the offloaded layers' VRAM),
where LIST is an explicit layer set (0,1,2,4 or 0-2,4-6) and gdn:N moves the first N gated-delta
(non-attention) layers to the CPU, which keeps decode flat with context."""
import argparse
import json
import os
import re
import sys
import time

from . import __version__
from . import config as C
from .jsonio import load_json


def log(msg):
    sys.stdout.write("[kindi %s] %s\n" % (time.strftime("%H:%M:%S"), msg))
    sys.stdout.flush()


def _session_store(cfg):
    """The configured session store: the server and the CLI share the same count/byte budgets."""
    from .sessions import SessionStore
    return SessionStore.from_config(cfg, cfg["state_dir"])


def cmd_sessions(cfg, a):
    """kindi sessions list|show|export|triage|tag|status|import (host-only; reads state_dir/sessions)."""
    from .sessions import STATUSES, SessionQuotaExceeded
    st = _session_store(cfg)

    def _flags(r):
        out = ""
        if r.get("unread"):
            out += "  [unread]"
        if r.get("protected"):
            out += "  [protected]"
        return out
    if a.action == "list":
        rows = st.list(status=a.status, tag=a.tag)
        if not rows:
            log("no sessions")
            return 0
        for r in rows:
            log("%s  %-24s %-13s %d msgs  %s%s" % (r["id"], r["title"][:24], r["status"],
                                               len(r.get("messages") or []),
                                               ",".join(r.get("tags") or []), _flags(r)))
        return 0
    if a.action == "show":
        if not a.id:
            raise SystemExit("kindi sessions show: give a session id")
        rec = st.get(a.id[0])
        try:
            st.mark_read(a.id[0])
        except SessionQuotaExceeded:
            pass      # showing a transcript must still work when the write budget is full
        sys.stdout.write(st.export_markdown(rec))
        return 0
    if a.action == "triage":
        rows = st.triage()
        if not rows:
            log("triage queue is empty")
            return 0
        for r in rows:
            log("%s  %-24s %-13s %d msgs  %s%s" % (r["id"], r["title"][:24], r["status"],
                                               len(r.get("messages") or []),
                                               ",".join(r.get("tags") or []), _flags(r)))
        return 0
    if a.action == "protect":
        if not a.id:
            raise SystemExit("kindi sessions protect: give a session id")
        rec = st.set_protected(a.id[0], on=not a.off)
        log("session %s %sprotected" % (a.id[0], "un" if a.off else ""))
        return 0
    if a.action == "export":
        if not a.id:
            raise SystemExit("kindi sessions export: give at least one session id")
        for sid in a.id:
            path = st.export_file(st.get(sid), a.out or os.getcwd())
            log("exported %s -> %s" % (sid, path))
        return 0
    if a.action == "tag":
        if not a.id or not a.tag:
            raise SystemExit("kindi sessions tag: give a session id and --tag")
        st.add_tag(a.id[0], a.tag)
        log("tagged %s with %s" % (a.id[0], a.tag))
        return 0
    if a.action == "status":
        if not a.id or not a.status:
            raise SystemExit("kindi sessions status: give a session id and --status")
        if a.status not in STATUSES:
            raise SystemExit("kindi sessions: status must be one of %s (got %r)" % (STATUSES, a.status))
        st.set_status(a.id[0], a.status)
        log("session %s -> %s" % (a.id[0], a.status))
        return 0
    if a.action == "import":
        if not a.id:
            raise SystemExit("kindi sessions import: give a markdown file (or - for stdin)")
        text = sys.stdin.read() if a.id[0] == "-" else open(a.id[0], encoding="utf-8").read()
        try:
            rec = st.import_markdown(text)
        except SessionQuotaExceeded as e:
            raise SystemExit("kindi: %s" % e) from None
        log("imported %s (%d msgs)" % (rec["id"], len(rec["messages"])))
        return 0
    if a.action == "prune":
        rows = st.prune(older_than_days=a.days, statuses=None if a.all else ("resolved",),
                        dry_run=bool(a.dry_run))
        if not rows:
            log("no sessions older than %d days" % a.days)
            return 0
        kept = sum(1 for r in rows if r.get("protected"))
        for r in rows:
            log("%s  %-24s %-13s updated %s%s" % (r["id"], r["title"][:24], r["status"], r["updated"],
                                                  "  (protected: kept)" if r.get("protected") else ""))
        log("%s %d session(s)" % ("would prune" if a.dry_run else "pruned", len(rows) - kept))
        if kept:
            log("%d protected session(s) kept" % kept)
        return 0
    if a.action == "stats":
        stats = st.stats()
        if a.json:
            import json as _json
            sys.stdout.write(_json.dumps(stats, indent=2) + "\n")
            return 0
        log("sessions: %d (open %d, needs-review %d, resolved %d, unread %d, protected %d)" % (
            stats["sessions"], stats["by_status"]["open"],
            stats["by_status"]["needs-review"], stats["by_status"]["resolved"],
            stats["unread"], stats["protected"]))
        log("messages: %d, stored bytes: %d" % (stats["messages"], stats["bytes"]))
        if stats["sessions"]:
            log("oldest updated %s, newest updated %s" % (stats["oldest_updated"], stats["newest_updated"]))
        return 0
    raise SystemExit("kindi sessions: unknown action")


def _record_chat(cfg, msgs):
    """Save a chat transcript as a session (host-only; no GPU touched)."""
    from .sessions import SessionQuotaExceeded
    convo = [m for m in msgs if m.get("role") in ("user", "assistant") and str(m.get("content") or "").strip()]
    if not convo:
        return None
    title = next((str(m["content"]).strip().splitlines()[0][:60] for m in convo if m["role"] == "user"), "chat")
    try:
        rec = _session_store(cfg).create(title=title, messages=[(m["role"], m["content"]) for m in convo])
    except SessionQuotaExceeded as e:
        raise SystemExit("kindi: %s" % e) from None
    return rec["id"]


def _resume_chat(cfg, sid):
    """Load a stored session's turns as the chat seed; unknown or malformed ids refuse loudly."""
    if not sid or not re.fullmatch(r"[0-9a-f]{12}", str(sid)):
        raise SystemExit("kindi chat --resume: the session id must be 12 hex characters (got %r)" % sid)
    st = _session_store(cfg)
    try:
        rec = st.get(sid)
    except KeyError:
        raise SystemExit("kindi chat --resume: no session %s (kindi sessions list)" % sid) from None
    return rec, [{"role": m["role"], "content": m["content"]}
                  for m in rec.get("messages", [])
                  if m.get("role") in ("system", "user", "assistant")]


def _append_chat(cfg, sid, msgs):
    """Append the new turns of a resumed chat back to its stored session."""
    from .sessions import SessionQuotaExceeded
    convo = [m for m in msgs if m.get("role") in ("user", "assistant") and str(m.get("content") or "").strip()]
    if not convo:
        return None
    try:
        rec = _session_store(cfg).append_messages(sid, [(m["role"], m["content"]) for m in convo])
    except SessionQuotaExceeded as e:
        raise SystemExit("kindi: %s" % e) from None
    return rec["id"]


def _setup_gpu_env(cfg):
    """Kernel caches under state_dir, set before CUDA starts: CuPy's (CUDA C -> PTX) and the driver's JIT cache
    (PTX -> sm_30 code, ~1 minute on a K420 - without a writable cache the driver redoes it on every start)."""
    kdir = os.path.join(cfg["state_dir"], "kernels")
    jdir = os.path.join(cfg["state_dir"], "kernels", "driver")
    os.makedirs(jdir, exist_ok=True)
    os.environ.setdefault("CUPY_CACHE_DIR", kdir)
    os.environ.setdefault("CUDA_CACHE_PATH", jdir)
    os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(512 * 1024 * 1024))
    # The tandem engine reads these before it builds the GPU owner. The config loader has already
    # applied file < environment < CLI precedence; writing them here makes that one decision the
    # value every backend sees, including a direct TandemEngine construction.
    os.environ["KINDI_TANDEM_VRAM_MB"] = str(int(cfg.get("tandem_vram_mb", 0) or 0))
    os.environ["KINDI_TANDEM_RESERVE_MB"] = str(int(cfg.get("tandem_reserve_mb", 512) or 0))


def cmd_convert(cfg, a):
    if not a.gguf:
        raise SystemExit("kindi convert: give the model GGUF")
    from .convert import convert_atomic, file_refusal
    out = a.out or cfg["pack"]
    if os.path.isfile(a.gguf):
        reason = file_refusal(a.gguf)      # the file type decides, not the destination
        if reason:
            raise SystemExit("kindi convert: " + reason)
    if os.path.exists(os.path.join(out, "kindi_pack.json")) and not a.force:
        raise SystemExit("kindi: %s already holds a pack (use --force to rebuild)" % out)
    manifest = convert_atomic(a.gguf, out, log=log, trit_pack=a.trit_pack)
    if manifest.get("backend") == "kindi_gemma4":
        log("Gemma 4 model ready for Kindi native CUDA inference")
    else:
        log("next: kindi verify")
    return 0


def cmd_fast_head(cfg, a):
    _setup_gpu_env(cfg)
    manifest_path=os.path.join(cfg["pack"],"kindi_pack.json")
    manifest=load_json(manifest_path) if os.path.isfile(manifest_path) else {}
    if manifest.get("backend")=="kindi_gemma4":
        from .gemma4 import build_fast_head
        build_fast_head(manifest["model_path"],cfg["pack"],K=a.clusters,iters=a.iters,log=log)
    else:
        from .cluster import build
        build(cfg["pack"], K=a.clusters, iters=a.iters, log=log)
    log("restart `kindi serve`, then `kindi head fast` to use it")
    return 0


def cmd_verify(cfg, a):
    spec = getattr(a, "spec", None)
    if spec:
        os.environ["KINDI_SPEC"] = spec          # the mode's own variables (KINDI_MTP_HEAD, KINDI_SPEC_PACK) stay as set
    _setup_gpu_env(cfg)
    from .verify import run
    rc = run(cfg, log=log, reference=getattr(a, "reference", None))
    pack = cfg.get("pack")
    if rc in (0, 1) and pack:            # PASS or FAIL (2: no reference): kept for kindi plan (the verify-once cache)
        from .fingerprint import record_verify
        record_verify(pack, rc, log=log)
    return rc


def _server_up(cfg):
    """the address of a Kindi server that answers on this machine's configured port, or None"""
    import urllib.request
    if not cfg.get("port"):             # no configured port: no server here
        return None
    url = "http://127.0.0.1:%d/health" % int(cfg["port"])
    try:
        with urllib.request.urlopen(url, timeout=0.5) as r:
            return url if b'"kindi"' in r.read(4096) else None
    except Exception:  # noqa: BLE001 - nothing answers: no server here
        return None


def cmd_bench(cfg, a):
    spec = getattr(a, "spec", None)
    if spec:
        os.environ["KINDI_SPEC"] = spec          # the mode's own variables (KINDI_MTP_HEAD, KINDI_SPEC_PACK) stay as set
    up = _server_up(cfg)
    if up:
        log("note: a Kindi server answers at %s. It holds GPU memory, and kindi bench loads its own engine: on a card "
            "that the server uses, stop the server first (docker stop NAME, or stop kindi serve), then start it after "
            "the bench" % up)
    _setup_gpu_env(cfg)
    from .bench import run
    return run(cfg, log=log)


def cmd_selftest(cfg, a):
    from .selftest import run, run_url
    if a.url:
        return run_url(a.url, log=log, max_tokens=a.max_tokens, json_path=a.json)
    _require_pack(cfg)
    _setup_gpu_env(cfg)
    return run(cfg, log=log, max_tokens=a.max_tokens, json_path=a.json)


def cmd_cards(cfg, a):
    from . import cards
    return cards.main(["--json"] if getattr(a, "json", False) else [])


def cmd_place(cfg, a):
    from .place import main as place_main
    return place_main(a.rest)


def cmd_route(cfg, a):
    from .route import main as route_main
    return route_main(a.rest)


def cmd_plan(cfg, a):
    from . import plan as _plan
    return _plan.run(cfg, a)


def cmd_kld(cfg, a):
    _setup_gpu_env(cfg)
    from .kld import run, write_json
    results = run(cfg, log=log)
    if getattr(a, "json", None):
        write_json(results, a.json)
        log("wrote %s" % a.json)
    return 0


def cmd_calibrate(cfg, a):
    _setup_gpu_env(cfg)
    from .calibrate import run
    return run(cfg, log=log)


def _require_pack(cfg):
    """Fail before CUDA starts when the configured pack directory or manifest is missing."""
    pack = cfg["pack"]
    manifest = os.path.join(pack, "kindi_pack.json")
    source = cfg.get("source") or "the config file"
    if source.startswith("("):
        source = "the config file"
    if not os.path.isdir(pack):
        raise SystemExit(
            "kindi: the configured pack directory does not exist:\n"
            "  %s\n"
            "Set 'pack' in %s or KINDI_PACK, or run `kindi use <model>`." % (pack, source))
    if not os.path.isfile(manifest):
        raise SystemExit(
            "kindi: the configured pack is incomplete:\n"
            "  %s\n"
            "kindi_pack.json is missing. Run `kindi use <model>` or "
            "`kindi convert MODEL.gguf --out %s`." % (pack, pack))
    return pack


def cmd_turbo(cfg, a):
    from .turbo import table
    print(table())
    return 0


def cmd_io(cfg, a):
    from . import io_probe
    mib = a.mib if a.mib is not None else io_probe.DEFAULT_MIB
    return io_probe.run(mib, a.disk_dir, a.skip, a.json)


def cmd_serve(cfg, a):
    _require_pack(cfg)
    from . import turbo
    if getattr(a, "explain", False):
        print(turbo.table())
        return 0
    if turbo.active(cfg):
        os.environ["KINDI_TURBO"] = "1"          # the DeepSeek engines read it from the environment
        turbo.apply("serve", log=log, cfg=cfg)
    _setup_gpu_env(cfg)
    if getattr(a, "slots", None) is not None:
        if not 1 <= a.slots <= 8:
            raise SystemExit("kindi: slots must be between 1 and 8 (got %r)" % a.slots)
        cfg["slots"] = a.slots
    if int(cfg.get("slots") or 1) > 1:                  # decode slots: the engine reads KINDI_SLOTS (kindi/slots.py)
        os.environ["KINDI_SLOTS"] = str(int(cfg["slots"]))
    from .server import serve
    serve(cfg, log=log)
    return 0


def _chat_seed(a, seeded):
    """The initial message list for `kindi chat`, with exactly one leading system message.

    A resumed session can already carry a system message. Passing --system as well used to
    prepend a second one, which `chat.render` rejects ("System message must be at the
    beginning"). The command-line value replaces the stored one; without it the first stored
    system message is kept and later duplicates are dropped.
    """
    body = [m for m in seeded if m.get("role") != "system"]
    if a.system:
        system = {"role": "system", "content": a.system}
    else:
        system = next((m for m in seeded if m.get("role") == "system"), None)
    return ([system] if system is not None else []) + body


def cmd_chat(cfg, a):
    _require_pack(cfg)
    _setup_gpu_env(cfg)
    from .server import Kindi
    K = Kindi(cfg, log=log)
    msgs, seed_len = [], 0
    if a.resume:
        rec, seeded = _resume_chat(cfg, a.resume)
        msgs = _chat_seed(a, seeded)
        seed_len = len(msgs)
        print("resumed session %s (%d prior turns)" % (rec["id"], len(seeded)))
    elif a.system:
        msgs.append({"role": "system", "content": a.system})
    print("Kindi %s - type a message, /reset to start over, /exit to quit." % __version__)
    try:
        while True:
            try:
                line = input("\nyou> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if line.strip() in ("/exit", "/quit"):
                break
            if line.strip() == "/reset":
                # Keep only the leading system message, and move the append boundary with it:
                # the old seed_len pointed past the reset, so every post-reset turn was lost.
                msgs = msgs[:1] if msgs and msgs[0].get("role") == "system" else []
                seed_len = len(msgs)
                continue
            if not line.strip():
                continue
            msgs.append({"role": "user", "content": line})
            sys.stdout.write("kindi> ")
            reply = ""
            for kind, val in K.generate({"messages": msgs, "temperature": a.temperature, "max_tokens": a.max_tokens}):
                if kind == "text":
                    reply += val
                    sys.stdout.write(val)
                    sys.stdout.flush()
                elif kind == "done":        # "reasoning" pieces are plain strings and carry no timing
                    sys.stdout.write("\n  (%.1f tokens/s)" % val["timing"]["gen_tok_s"])
            msgs.append({"role": "assistant", "content": reply})
        if not a.no_record:
            if a.resume:
                sid = _append_chat(cfg, a.resume, msgs[seed_len:])
                if sid:
                    print("\nappended to session %s (kindi sessions list)" % sid)
            else:
                sid = _record_chat(cfg, msgs)
                if sid:
                    print("\nsaved session %s (kindi sessions list)" % sid)
    finally:
        close = getattr(K, "close", None)
        if close is not None:
            close()


def cmd_head(cfg, a):
    os.makedirs(cfg["state_dir"], exist_ok=True)
    if a.mode == "fast" and not os.path.exists(os.path.join(cfg["pack"], "head_clusters.npz")):
        raise SystemExit("kindi: the fast head needs the cluster file - run: kindi fast-head")
    with open(os.path.join(cfg["state_dir"], "head_mode"), "w") as f:
        f.write(a.mode + "\n")
    log("head mode: %s (the next request uses it)" % a.mode)
    return 0


def cmd_models(cfg, a):
    from .catalog import list_models
    list_models(cfg, log=log, as_json=getattr(a, "json", False))
    return 0


def cmd_use(cfg, a):
    from .catalog import use
    return use(cfg, a.model, gguf=a.gguf, log=log)


def _backend_limits(row):
    """What a backend does not do, so a proxy's gaps are visible before a request is sent."""
    missing = []
    if not row.get("supports_json_grammar"):
        missing.append("no-grammar")
    if str(row.get("cache_kind") or "none") == "none":
        missing.append("no-cache")
    if not row.get("supports_speculation"):
        missing.append("no-spec")
    if not row.get("supports_thinking"):
        missing.append("no-thinking")
    if not row.get("supports_tools"):
        missing.append("no-tools")
    return ",".join(missing) or "-"


def cmd_backends(cfg, a):
    """List the backend plugin registry (host-only; no pack or GPU touched)."""
    from .backends import list_backends, load_configured_backends
    load_configured_backends()
    rows = list_backends()
    if getattr(a, "json", False):
        print(json.dumps(rows, indent=2, sort_keys=True))
        return 0
    if not rows:
        log("no backend plugins registered")
        return 0
    for row in rows:
        log("%-16s devices=%-10s architectures=%-20s model_ids=%-24s limits=%s" % (
            row.get("name", ""),
            ",".join(row.get("devices") or []) or "-",
            ",".join(row.get("architectures") or []) or "-",
            ",".join(row.get("model_ids") or []) or "-",
            _backend_limits(row)))
    return 0


def cmd_caps(cfg, a):
    from . import caps as _caps
    report = _caps.probe()
    if getattr(a, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    for line in _caps.render(report):
        print(line)
    return 0


def cmd_intel_info(cfg, a):
    """Read-only Intel M1 probe; it never loads a backend or enters an engine path."""
    from . import intel
    report = intel.probe()
    if getattr(a, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(intel.render(report))
    return 0


def cmd_intel_smoke(cfg, a):
    """Level Zero device-memory round trip on an Intel GPU; no kernel or model."""
    from . import intel_l0

    report = intel_l0.run_smoke(a.mib, loader=a.loader, device=a.device)
    if a.json:
        print(intel_l0.dumps(report))
    else:
        for line in intel_l0.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_intel_cl(cfg, a):
    """Runtime-compiled OpenCL vector-add and GEMM on an Intel GPU; no model."""
    from . import intel_cl

    report = intel_cl.run_smoke(a.n, dim=a.dim, repeats=a.repeats, loader=a.loader,
                                device=a.device, device_name=a.device_name)
    if a.json:
        print(intel_cl.dumps(report))
    else:
        for line in intel_cl.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_intel_support(cfg, a):
    """Model metadata -> the Arc path, resident bytes and context fit."""
    from . import intel_support

    reports = []
    ctx = getattr(a, "ctx", None)
    ctx = int(ctx) if ctx is not None else int(cfg.get("ctx") or 4096)
    for path in a.paths:
        try:
            reports.append(intel_support.inspect_path(
                path, ctx=ctx, loops=a.loops, device_name=a.device_name))
        except (OSError, ValueError) as exc:
            raise SystemExit("kindi: %s" % exc)
    if a.json:
        print(intel_support.dumps(reports[0] if len(reports) == 1 else reports))
    else:
        print("\n\n".join(intel_support.render(report) for report in reports))
    return 0


def cmd_mmproj(cfg, a):
    """Vision projector (mmproj) tier: inventory and placement; no encoder, no image path."""
    from . import mmproj
    place, source = mmproj.resolve_place(a.place, cfg)
    if place is None:
        print("kindi: %s" % source, file=sys.stderr)
        return 2
    report = mmproj.load(a.path, place=place, max_mb=a.max_mb)
    report["place_source"] = source
    if getattr(a, "record", None):
        record = mmproj.record(a.record, a.path, place=place)
        report["record"] = record
        if not a.json:
            for line in mmproj.render_record(record):
                print(line)
            for line in mmproj.render(report):
                print(line)
            return 0 if report["result"] == "pass" and record["result"] == "pass" else 1
    if a.json:
        print(mmproj.dumps(report))
    else:
        for line in mmproj.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_intel_ternary(cfg, a):
    """Packed ternary GEMV probe on an Intel GPU; no backend, model or support claim."""
    from . import intel_ternary

    report = intel_ternary.run_probe(a.rows, cols=a.cols, repeats=a.repeats, loader=a.loader,
                                     device=a.device, parts=a.parts, device_name=a.device_name,
                                     kernel=a.kernel)
    if a.json:
        print(intel_ternary.dumps(report))
    else:
        for line in intel_ternary.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_intel_step(cfg, a):
    """cmd_kindi `intel-step`: one full decode step of the pack on an Intel GPU, tested against the CPU engine."""
    from . import intel_step

    if getattr(a, "resident", False):
        os.environ["KINDI_INTEL_RESIDENT"] = "1"
    report = intel_step.run_step(a.pack, None, a.steps, loader=a.loader, device=a.device,
                                 device_name=a.device_name)
    if a.json:
        print(intel_step.dumps(report))
    else:
        print(intel_step.render(report))
    return 0 if report.get("ok") else 1


def cmd_intel_run(cfg, a):
    """cmd_kindi `intel-run`: greedy decode of a prompt on an Intel GPU (no CPU engine)."""
    from . import intel_step

    tok = intel_step.load_tokenizer(a.pack)
    text = a.prompt
    if a.chat:
        from . import chat
        with open(os.path.join(a.pack, "kindi_pack.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        variant = chat.template_variant(manifest)
        body, generation = chat.render([{"role": "user", "content": a.prompt}], variant=variant,
                                       enable_thinking=False)
        text = body + generation
    ids = tok.encode(text)
    if not ids:
        raise SystemExit("intel-run: the prompt encodes to no tokens")
    if getattr(a, "resident", False):
        os.environ["KINDI_INTEL_RESIDENT"] = "1"
    report = intel_step.run_generate(a.pack, ids, a.tokens, loader=a.loader, device=a.device,
                                     device_name=a.device_name, ctx=a.ctx, tok=tok)
    report["prompt"] = a.prompt
    report["chat"] = bool(a.chat)
    if a.json:
        print(intel_step.dumps(report))
    else:
        print(intel_step.render_generate(report))
    return 0 if report.get("ok") else 1


def cmd_intel_pack(cfg, a):
    """Time a converted pack's ternary shapes on an Intel GPU; no model run or support claim."""
    from . import intel_pack

    report = intel_pack.run_pack(a.pack, repeats=a.repeats, loader=a.loader, device=a.device,
                                 device_name=a.device_name, parts=a.parts, persist=not a.no_persist)
    if a.json:
        print(intel_pack.dumps(report))
    else:
        for line in intel_pack.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_intel_norm(cfg, a):
    """Time the decode step's norm+fold and the embedding row on an Intel GPU; no model run."""
    from . import intel_layer

    report = intel_layer.run_norm(a.pack, repeats=a.repeats, loader=a.loader, device=a.device,
                                  device_name=a.device_name, trials=a.trials)
    if a.json:
        print(intel_layer.dumps(report))
    else:
        for line in intel_layer.render(report):
            print(line)
    return 0 if not report["errors"] else 1


def cmd_intel_sycl(cfg, a):
    """SYCL vector-add smoke on an Intel GPU; no backend or support claim."""
    from . import intel_sycl

    report = intel_sycl.smoke(root=a.oneapi_root, compiler=a.compiler, vcvars=a.vcvars,
                              selector=a.selector, device_name=a.device_name)
    if a.json:
        print(intel_sycl.dumps(report))
    else:
        for line in intel_sycl.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_intel_caps(cfg, a):
    """Device-capability probe for the Arc decode hypotheses; no kernel or model."""
    from . import intel_caps

    report = intel_caps.run_probe(loader=a.loader, device=a.device,
                                  device_name=a.device_name)
    if a.json:
        print(intel_caps.dumps(report))
    else:
        print(intel_caps.render(report))
    return 0 if report["result"] == "pass" else 1


def cmd_intel_tier(cfg, a):
    """Cold-tier gate probe: device-to-host copy rate vs a disk baseline."""
    from . import intel_tier

    report = intel_tier.run_probe(a.mib, repeats=a.repeats, loader=a.loader,
                                  device=a.device, device_name=a.device_name,
                                  disk_dir=a.disk_dir)
    if a.json:
        print(intel_tier.dumps(report))
    else:
        print(intel_tier.render(report))
    return 0 if report["result"] == "pass" else 1


def cmd_intel_gemm(cfg, a):
    """Ternary GEMM in the engine's q8 shape on an Intel GPU; no backend or support claim."""
    from . import intel_gemm

    report = intel_gemm.run_probe(rows=a.rows, tokens=a.tokens, cols=a.cols, repeats=a.repeats,
                                  loader=a.loader, device=a.device, staging=a.staging,
                                  device_name=a.device_name)
    if a.json:
        print(intel_gemm.dumps(report))
    else:
        for line in intel_gemm.render(report):
            print(line)
    return 0 if report["result"] == "pass" else 1


def cmd_loop_info(cfg, a):
    """Inspect a looped-transformer GGUF map without loading any tensor data (REQ-0031)."""
    from . import looped
    from .gguf import GGUF

    try:
        g = GGUF(a.gguf)
    except Exception as e:  # noqa: BLE001 - a malformed GGUF is a CLI error, not a traceback
        raise SystemExit("kindi loop-info: %s" % e) from None
    changed = looped.mismatch(g)
    if changed:
        raise SystemExit("kindi loop-info: " + changed)
    report = looped.layout(g)
    if report is None:
        from . import dory

        changed = dory.mismatch(g)
        if changed:
            raise SystemExit("kindi loop-info: " + changed)
        spec = dory.spec_from_gguf(g)
        if spec is None:
            raise SystemExit("kindi loop-info: %s is not a recognized looped GGUF (REQ-0031)" % a.gguf)
        try:
            loops = spec.loops if a.loops is None else a.loops
            plan = dory.plan(spec, loops)
        except ValueError as e:
            raise SystemExit("kindi loop-info: %s" % e) from None
        if a.json:
            print(json.dumps(dory.report_dict(spec, loops), indent=2, sort_keys=True))
        else:
            for line in dory.render(spec, loops):
                print(line)
        return 0 if len(plan) == dory.spec_virtual_layers(spec, loops) else 1
    if a.json:
        print(json.dumps(looped.report_dict(report), indent=2, sort_keys=True))
    else:
        for line in looped.render(report):
            print(line)
    return 1 if (report.missing or report.unexpected) else 0


def cmd_autotune(cfg, a):
    from . import autotune
    return autotune.run(cfg, a, log=log)


def cmd_info(cfg, a):
    print("Kindi %s" % __version__)
    from . import cpu as cpu_backend
    report = cpu_backend.feature_report()
    print("CPU: %s, %s physical / %s logical cores" %
          (report["model"], report["physical"], report["logical"] if report["logical"] is not None else "?"))
    print("CPU engine: %s" % ", ".join(
        "%s=%s" % (label, "unknown" if report["features"].get(name) is None else
                   ("yes" if report["features"][name] else "no"))
        for name, label in cpu_backend.CPU_FEATURES))
    tier = cpu_backend.cpu_tier(report)
    print("CPU engine path: %s" % cpu_backend.CPU_TIER_LABELS.get(tier, tier))
    forced = os.environ.get("KINDI_CPU_ISA", "")
    build = cpu_backend.select_isa(report)
    print("CPU engine build: %s%s" % (build or "native (-march=native)",
                                      " (KINDI_CPU_ISA)" if forced and forced != "auto" else ""))
    from . import mtp_heads
    # the requested mode and the head's registry verdict, which is what can be known before an engine
    # loads; the effective mode is the serve log's "speculation: requested ... effective ..." (REQ-0024)
    print("speculation: %s" % mtp_heads.report())
    from . import runtime as runtime_view
    print(runtime_view.render(runtime_view.describe(cfg)))
    print("config: %s" % cfg["source"])
    print("pack selected by: %s" % cfg.get("pack_source", "?"))
    for k in sorted(C.DEFAULTS):
        v = cfg[k]
        print("  %-17s %s" % (k, "(set)" if k == "api_key" and v else v))
    man = os.path.join(cfg["pack"], "kindi_pack.json")
    if os.path.exists(man):
        m = load_json(man)
        print("pack: %s - %s, from %s" % (cfg["pack"], m.get("model"), m.get("source_file")))
        if m.get("backend") == "kindi_cascade":
            print("backend: Kindi Cascade (Nemotron Cascade 2 converter/validator; GPU kernels pending)")
        elif m.get("backend") == "kindi_lightning":
            print("backend: Kindi Lightning CUDA (Nemotron-H MoE), exact head")
        elif m.get("backend") == "kindi_nanbeige":
            print("backend: Kindi Nanbeige CUDA (llama K/I-quant), exact head")
        elif m.get("backend") == "kindi_dsv41":
            print("backend: Kindi DeepSeek V4.1 (compiled CPU engine)")
        elif m.get("backend") == "kindi_inkling2":
            print("backend: Kindi Inkling 2 (looped MoE: CPU, hybrid or full-VRAM CUDA)")
        elif m.get("backend") == "kindi_gemma4":
            print("backend: Kindi Gemma 4 CUDA")
            print("fast head: %s" % ("available" if os.path.exists(os.path.join(cfg["pack"],"head_clusters.npz"))
                                     else "not built (kindi fast-head)"))
        else:
            print("fast head: %s" % ("available" if os.path.exists(os.path.join(cfg["pack"], "head_clusters.npz"))
                                     else "not built (kindi fast-head)"))
    else:
        print("pack: none at %s (kindi convert MODEL.gguf)" % cfg["pack"])
    try:
        import cupy as cp
        d = cp.cuda.Device()
        free, total = cp.cuda.runtime.memGetInfo()
        name = cp.cuda.runtime.getDeviceProperties(d.id)["name"]
        name = name.decode() if isinstance(name, bytes) else name
        print("GPU: %s, compute %s, %.0f of %.0f MiB free" % (name, d.compute_capability, free / 2 ** 20, total / 2 ** 20))
    except Exception as e:  # noqa: BLE001
        print("GPU: not available (%s)" % e)
    return 0


def _malloc_tuning():
    """Checkpoints are dozens of 2 MB host arrays per state copy. glibc raises its mmap threshold as large blocks are
    freed, after which such arrays come from the heap of each thread and are never given back (a 9B server grew by
    ~60 MB per request). A fixed 1 MB threshold keeps every such array in its own mapping, returned when freed."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").mallopt(-3, 1 << 20)       # M_MMAP_THRESHOLD = -3
    except (OSError, AttributeError):
        pass                                               # not glibc: nothing to tune


def _split_at_arg(text):
    from .bench import split_prompts
    try:
        split_prompts({"split_at": text})
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return text


def _tandem_layers_arg(text):
    from .tandem import _parse_layers
    try:
        _parse_layers(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return text


def _mib_arg(text):
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be an integer number of MiB") from None
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def _vram_args(s):
    """A per-card ceiling and free-memory reserve for the dense tandem planner."""
    s.add_argument("--vram-budget-mib", type=_mib_arg, default=None, metavar="N",
                   help="ceiling in MiB for the tandem GPU side (0: no ceiling); the planner uses "
                        "min(free - reserve, this budget), so a 6 GiB P106 can be capped at 6144 "
                        "and a display card can keep a lower barrier")
    s.add_argument("--vram-reserve-mib", type=_mib_arg, default=None, metavar="N",
                   help="free card memory the tandem planner leaves for the display/driver "
                        "(default: 512; KINDI_TANDEM_RESERVE_MB)")


def _tandem_args(s):
    """The dense CPU+GPU split flags, available on the commands that build an engine."""
    s.add_argument("--tandem", choices=("off", "cpu-first", "gpu-first"), default=None,
                   help="split the Bonsai layers between the CPU and one GPU (default: off)")
    s.add_argument("--tandem-cpu-layers", type=_tandem_layers_arg, default=None,
                   help="layers the CPU owns in a tandem split: a count (cpu-first prefix / "
                        "gpu-first suffix), an explicit list such as 0,1,2,4,5,6 / 0-2,4-6, "
                        "gdn:N (the first N non-attention layers), auto[:MiB] (the smallest "
                        "set that makes the context fit, or refuse when no split is needed) "
                        "or rate[:FLOOR] (default: a quarter of the model)")
    s.add_argument("--tandem-gpu", choices=("auto", "plan", "plain"), default=None,
                   help="engine that owns the GPU side of a tandem split: auto (the plan engine, "
                        "which loads only the GPU-owned layers and uses q8_0 K/V), plan or plain "
                        "(also q8_0 K/V; the only owner for a two-card split)")
    _vram_args(s)


def _build_parser():
    """The complete command-line grammar: global options plus every subcommand."""
    p = argparse.ArgumentParser(prog="kindi", description="Kindi %s - native CUDA inference for ternary models and Gemma 4" % __version__)
    p.add_argument("--config")
    p.add_argument("--pack")
    p.add_argument("--state-dir", dest="state_dir")
    p.add_argument("--ctx", type=int)
    p.add_argument("--lora", action="append",
                   help="LoRA adapter: [name=]FILE[:scale] (a GGUF LoRA, a PEFT folder, or the hash of one converted "
                        "into the pack); repeat for more adapters (A3B / Flash-Next engine: chosen per request by "
                        "the adapter field or the model alias MODEL+NAME)")
    p.add_argument("--version", action="version", version="kindi " + __version__)
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("convert", help="build the weight pack from the GGUF")
    s.add_argument("gguf", nargs="?")
    s.add_argument("--out", help="pack directory (default: the configured pack)")
    s.add_argument("--force", action="store_true")
    s.add_argument("--trit-pack", type=int, choices=(4, 5), default=4,
                   help="trits per code byte in the pack (default 4; 5 writes 26 bytes per 128 "
                        "weights instead of 32)")
    s = sub.add_parser("fast-head", help="build the fast-head cluster file")
    s.add_argument("--clusters", type=int, default=1024)
    s.add_argument("--iters", type=int, default=12)
    s = sub.add_parser("verify", help="check against llama.cpp's reference output")
    _tandem_args(s)
    s.add_argument("--reference", default=None, metavar="FILE",
                   help="verify against this reference file instead of the bundled one (the shape the "
                        "bundled files use: a JSON \"prompts\" list, each row with \"ids\" and \"expected\"); "
                        "this is the route for a release with no bundled reference, such as Bonsai 2.5 27B")
    s.add_argument("--spec", default=None, choices=("ngram", "mtp", "draft2b", "both", "dspine", "auto", "0"),
                   help="verify under this speculation mode (same as KINDI_SPEC; the mode's own variables, "
                        "KINDI_MTP_HEAD or KINDI_SPEC_PACK, are read as usual); the effective mode is printed "
                        "and a drafter that did not attach exits non-zero")
    s = sub.add_parser("selftest", help="prove the pack, tokenizer, engine and HTTP route work")
    s.add_argument("--max-tokens", dest="max_tokens", type=int, default=8,
                   help="tokens to generate in the one smoke request (default 8)")
    s.add_argument("--json", default=None, metavar="FILE", help="also record the report in a machine-readable JSON file")
    s.add_argument("--url", default=None, metavar="URL",
                   help="check a server that is already running at URL instead of loading the pack (no engine load)")
    s = sub.add_parser("bench", help="measure speed")
    _tandem_args(s)
    s.add_argument("--json", default=None, metavar="FILE", help="also record the numbers in a machine-readable JSON file")
    s.add_argument("--sample-vram", action="store_true", help="sample device-wide VRAM and log the peak during the run")
    s.add_argument("--dcache", type=int, default=None, metavar="N",
                   help="MoE decode LRU slots per layer for this run (KINDI_LT_DCACHE; default 10)")
    s.add_argument("--split-at", type=_split_at_arg, default=None, metavar="LIST",
                   help="positive prompt lengths (comma-separated) to time as one whole request and "
                        "report the prefill/decode share of wall clock (default: 4096,8192; "
                        "'none' or 'off' turns it off)")
    s.add_argument("--split-generated", type=int, default=None, metavar="TOKENS",
                   help="tokens generated in each --split-at request (default: 128)")
    s.add_argument("--spec", default=None, choices=("ngram", "mtp", "draft2b", "both", "dspine", "auto", "0"),
                   help="benchmark under this speculation mode (same as KINDI_SPEC; the mode's own variables, "
                        "KINDI_MTP_HEAD or KINDI_SPEC_PACK, are read as usual); the generation curve runs "
                        "under spec_begin/spec_end and the JSON carries the effective mode and acceptance")
    s = sub.add_parser("kld", help="teacher-forced KLD quality gate for lossy K/V caches against fp16")
    s.add_argument("--json", default=None, metavar="FILE", help="also record the numbers in a machine-readable JSON file")
    s = sub.add_parser("calibrate", help="measure the per-machine tuning once and persist it")
    s.add_argument("--vram-sample-s", type=float, default=None, help="VRAM sampling interval in seconds (default: 0.5)")
    _tandem_args(s)
    s = sub.add_parser("plan", help="dry-run placement report without loading weights (--assume-* for an absent card)")
    # Global `--ctx` and this flag share one namespace: with default=None the plan-level
    # flag would overwrite a global `--ctx N` with None. SUPPRESS leaves the attribute
    # unset when absent, so the global value survives and both positions keep working.
    s.add_argument("--ctx", type=int, default=argparse.SUPPRESS)
    s.add_argument("--device", choices=("auto", "intel"), default=None,
                   help="plan against an Intel Arc card's probed memory instead of CUDA "
                        "(capacity estimate; the server follow-up is limited to the "
                        "measured Bonsai 2.5 27B pack)")
    _tandem_args(s)
    s.add_argument("--assume-vram-gib", type=float, default=None, help="the card's free VRAM, instead of probing it")
    s.add_argument("--assume-ram-gib", type=float, default=None, help="the host RAM, instead of probing it")
    s.add_argument("--assume-cores", type=int, default=None, help="the CPU cores, instead of probing them")
    s.add_argument("--portfolio", action="store_true",
                   help="compare full-GPU, cpu-first and gpu-first dense placements in one dry run "
                        "(no weights loaded; capacity-first recommendation, not a throughput claim)")
    s.add_argument("--usage", default=None, help="an MoE usage file (kindi.moe Usage JSON); defaults to the shipped lightning-experts.json")
    s.add_argument("--io-report", default=None, metavar="FILE",
                   help="reuse a saved `kindi io --json FILE` report instead of measuring the rates "
                        "again (also KINDI_IO_REPORT); a missing report falls back to one probe")
    s.add_argument("--moe-cache-mib", type=int, default=None, help="cap the MoE experts' card budget (planner only; the engine derives it from free VRAM)")
    s.add_argument("--dcache", type=int, default=None, help="MoE decode LRU slots per layer (KINDI_LT_DCACHE; default 10)")
    s.add_argument("--moe-chunk", type=int, default=None, metavar="TOKENS",
                   help="also report what MoeTandem would do for a TOKENS-token sample prompt chunk "
                        "(lane split, distinct copies, bytes); planner only, no bytes moved")
    s.add_argument("--moe-lane", choices=("copy", "cpu"), default=None,
                   help="the tandem lane the --moe-chunk report plans for (default copy)")
    s.add_argument("--json", default=None, metavar="FILE", help="also record the report in a machine-readable JSON file")
    s = sub.add_parser("inkling", help="run experimental Inkling 2 Mini text inference")
    s.add_argument("gguf", help="local Inkling 2 Mini GGUF")
    s.add_argument("prompt")
    s.add_argument("--max-tokens", type=int, default=128)
    s.add_argument("--ctx", type=int, default=2048, help="context length (default 2048)")
    s.add_argument("--raw", action="store_true", help="use a raw completion prompt")
    s = sub.add_parser("serve", help="run the OpenAI-compatible server")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--api-key", dest="api_key")
    s.add_argument("--head", choices=("exact", "fast"))
    s.add_argument("--turbo", action="store_true",
                   help="faster settings with slightly different output (kindi turbo lists them)")
    s.add_argument("--explain", action="store_true", help="with --turbo: print what turbo changes and exit")
    s.add_argument("--slots", type=int, help="requests written at the same time (decode slots; one card, KINDI_TC=1)")
    # docs/LORA.md and the 0.9 CHANGELOG write `kindi serve --lora ...`: the same option after the
    # subcommand (its own dest, since a subparser's default would overwrite the value given before it)
    s.add_argument("--lora", action="append", dest="serve_lora", metavar="[NAME=]FILE[:SCALE]",
                   help="LoRA adapter (as kindi --lora); repeat for more adapters")
    _tandem_args(s)
    sub.add_parser("turbo", help="list the turbo settings: speed and output change for each")
    s = sub.add_parser("chat", help="chat in the terminal")
    s.add_argument("--system", default="")
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--max-tokens", dest="max_tokens", type=int, default=1024)
    s.add_argument("--no-record", action="store_true", help="do not save this chat as a session (state_dir/sessions)")
    s.add_argument("--resume", metavar="SESSION_ID", help="continue a saved session (kindi sessions list) instead of starting a new one; new turns append back to it")
    _tandem_args(s)
    s = sub.add_parser("sessions", help="list, triage, tag and export chat sessions (state_dir/sessions)")
    s.add_argument("action", choices=("list", "show", "export", "triage", "tag", "status", "import", "prune", "stats", "protect"))
    s.add_argument("--off", action="store_true", help="protect: clear the protection flag instead of setting it")
    s.add_argument("id", nargs="*", help="session id (show/export/tag/status) or file (import, - for stdin)")
    s.add_argument("--out", help="export directory (default: current directory)")
    s.add_argument("--tag", help="tag filter (list) or tag to add (tag)")
    s.add_argument("--status", help="status filter (list) or new status (status)")
    s.add_argument("--days", type=int, default=30, help="prune: delete sessions not updated for this many days")
    s.add_argument("--all", action="store_true", help="prune: delete sessions of any status (default: resolved only)")
    s.add_argument("--dry-run", action="store_true", help="prune: list what would be deleted without deleting")
    s.add_argument("--json", action="store_true", help="stats: print the summary as JSON")
    s = sub.add_parser("head", help="exact or fast output head for a running server")
    s.add_argument("mode", choices=("exact", "fast"))
    sub.add_parser("info", help="show configuration, pack and GPU")
    s = sub.add_parser("caps", help="what each card and this CPU can do, and which Kindi paths that enables")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")


    s = sub.add_parser("intel-norm", help="time the norm+fold and the embedding row of a decode "
                         "step on an Intel GPU (no model run or support claim)")
    s.add_argument("--pack", required=True, help="a pack directory written by kindi convert")
    s.add_argument("--repeats", type=int, default=9, help="timed calls per width (default 9, max 20)")
    s.add_argument("--trials", type=int, default=12,
                   help="random vectors for the sigma comparison (default 12, max 64)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-info", help="read-only Intel M1 probe: CPU, display, NPU, Level Zero and OpenVINO (a probe: no backend)")
    s.add_argument("--json", action="store_true", help="print the whole probe as JSON")
    s = sub.add_parser("intel-smoke", help="Level Zero device-memory round trip on an Intel GPU (no kernel, no backend)")
    s.add_argument("--mib", type=int, default=1, help="device USM allocation in MiB (default 1, max 256)")
    s.add_argument("--device", type=int, default=0, help="Level Zero device index (default 0)")
    s.add_argument("--loader", default=None, help="Level Zero loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-sycl", help="SYCL vector-add smoke on an Intel GPU (no backend)")
    s.add_argument("--compiler", default=None, help="oneAPI DPC++ compiler (default: discovered)")
    s.add_argument("--oneapi-root", default=None,
                   help="oneAPI install root (default: KINDI_ONEAPI_ROOT, then ONEAPI_ROOT, then the "
                        "standard install location)")
    s.add_argument("--vcvars", default=None, help="vcvars64.bat (default: found with vswhere)")
    s.add_argument("--selector", default="level_zero:gpu",
                   help="ONEAPI_DEVICE_SELECTOR for the child (default level_zero:gpu)")
    s.add_argument("--device-name", default="A770",
                   help="the device name the child must report (default A770)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-caps", help="device caps behind the Arc decode hypotheses (no kernel, model or backend)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device; "
                        "the driver's device order is not stable")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-support", help="what a Bonsai pack, Dory/Qwen4/Inkling GGUF can do on one Arc (metadata only)")
    s.add_argument("paths", nargs="+", metavar="MODEL",
                   help="a Kindi pack directory or a Dory/Inkling GGUF")
    s.add_argument("--ctx", type=int, default=argparse.SUPPRESS,
                   help="context tokens for the K/V estimate (default: the configured --ctx)")
    s.add_argument("--loops", type=int, default=2,
                   help="Dory recurrent loops for the K/V envelope (default 2)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the Intel GPU whose name contains SUBSTR (e.g. Arc)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-tier", help="cold-tier gate: device-to-host copy rate vs a disk baseline (no model or backend)")
    s.add_argument("--mib", type=int, default=64, help="copy chunk in MiB (default 64, 1-1024)")
    s.add_argument("--repeats", type=int, default=5, help="timed copies per side (default 5, max 20)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device; "
                        "the driver's device order is not stable")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--disk-dir", default=None, help="where to write the disk-baseline temp file "
                   "(default: the system temp dir; the path is never recorded)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-gemm", help="ternary GEMM in the engine's q8 shape on an Intel GPU (no backend)")
    s.add_argument("--rows", type=int, default=128, help="matrix rows, a multiple of 128 (default 128)")
    s.add_argument("--tokens", type=int, default=128,
                   help="prompt tokens in the tile, a multiple of 128 (default 128)")
    s.add_argument("--cols", type=int, default=512, help="matrix columns, a multiple of 128 (default 512)")
    s.add_argument("--staging", choices=("local", "global"), default="local",
                   help="stage each group's tiles in local memory (default) or read them "
                        "from global memory at every use (the first measured shape)")
    s.add_argument("--repeats", type=int, default=5, help="timed GEMM launches (default 5, max 50)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device; "
                        "the driver's device order is not stable")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("mmproj", help="vision projector (mmproj-*.gguf) tier: inventory and its "
                                      "placement as a host-RAM expert; no encoder")
    s.add_argument("path", help="the projector GGUF, e.g. Ternary-Bonsai-2.5-27B-mmproj-f16.gguf")
    s.add_argument("--place", default=None,
                   help="ram (default): hold the weights in host RAM and keep the card for the "
                        "language model and its K/V cache; vram: account them for the card; "
                        "auto: ram, because the projector is off the decode path")
    s.add_argument("--max-mb", type=int, default=0,
                   help="refuse a projector larger than this many MiB (0: no limit)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s.add_argument("--record", default=None, metavar="PACK",
                   help="record this projector's size (bytes, sha256, policy) in PACK's "
                        "kindi_pack.json, so `kindi plan` and /health report its placement; the "
                        "weights stay outside the pack")
    s = sub.add_parser("intel-ternary", help="packed ternary GEMV probe on an Intel GPU (no backend)")
    s.add_argument("--rows", type=int, default=64, help="matrix rows (default 64, 1-4096)")
    s.add_argument("--cols", type=int, default=1024, help="matrix columns, a multiple of 128 (default 1024)")
    s.add_argument("--parts", type=int, default=None,
                   help="phase groups run in parallel, one work-item per (row, part) "
                        "(default: one per 128-weight phase, capped at 64)")
    s.add_argument("--repeats", type=int, default=5, help="timed launches (default 5, max 50)")
    s.add_argument("--kernel", default="auto", choices=["auto", "scalar", "rows4"],
                   help="GEMV kernel: one work-item per row (scalar), one per four rows with "
                        "4-byte vector loads (rows4), or auto (rows4 when four rows fit)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device; "
                        "the driver's device order is not stable")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")

    s = sub.add_parser("intel-pack", help="time a converted pack's ternary shapes on an Intel GPU "
                         "(no model run, engine or support claim)")
    s.add_argument("--pack", required=True, help="a pack directory written by kindi convert")
    s.add_argument("--repeats", type=int, default=5, help="timed launches per shape (default 5, max 20)")
    s.add_argument("--parts", type=int, default=None,
                   help="phase groups run in parallel (default: one per 128-weight phase, capped at 64)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--no-persist", action="store_true",
                   help="skip the persistent eight-row kernel (one launch per chunk over every tensor)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-step", help="one full decode step on an Intel GPU (norm/fold + pack GEMV on the device, host math for the rest); compared against the CPU engine")
    s.add_argument("--pack", required=True, help="a pack directory written by kindi convert")
    s.add_argument("--steps", type=int, default=4, help="decode steps per prompt (default 4)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--resident", action="store_true",
                   help="keep the residual and layer intermediates on the card (opt-in; requires device attention)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-run", help="greedy-decode a prompt on an Intel GPU: the Arc step in a loop, no CPU engine, so packs larger than RAM can run")
    s.add_argument("--pack", required=True, help="a pack directory written by kindi convert")
    s.add_argument("--prompt", required=True, help="prompt text (with --chat it is wrapped in the pack's chat template)")
    s.add_argument("--tokens", type=int, default=16, help="tokens to generate (default 16)")
    s.add_argument("--chat", action="store_true", help="render the prompt as a user message with the pack's chat template")
    s.add_argument("--ctx", type=int, default=2048, help="context length (default 2048; the pack's KV cost grows with it)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--resident", action="store_true",
                   help="keep the residual and layer intermediates on the card (opt-in; requires device attention)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("intel-cl", help="compile and run OpenCL vector-add/GEMM on an Intel GPU (no model, no backend)")
    s.add_argument("--n", type=int, default=1048576, help="vector-add elements (default 1048576, max 16777216)")
    s.add_argument("--dim", type=int, default=128, help="square GEMM dimension (default 128, 8-512)")
    s.add_argument("--repeats", type=int, default=5, help="timed GEMM launches (default 5, max 50)")
    s.add_argument("--device", type=int, default=0, help="Intel OpenCL GPU index (default 0)")
    s.add_argument("--device-name", default=None, metavar="SUBSTR",
                   help="pick the GPU whose name contains SUBSTR (e.g. Arc) instead of --device; "
                        "the driver's device order is not stable")
    s.add_argument("--loader", default=None, help="OpenCL loader name/path (default: the host loader)")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s = sub.add_parser("loop-info", help="inspect a looped-transformer GGUF map (no tensor data loaded)")
    s.add_argument("gguf")
    s.add_argument("--json", action="store_true", help="print the whole report as JSON")
    s.add_argument("--loops", type=int, default=None,
                   help="Dory: plan this loop count (1-4, default: the file's dory.num_loops)")
    s = sub.add_parser("io", help="measure this host's memory-tier rates: RAM copy, disk read, PCIe copies")
    s.add_argument("--mib", type=int, default=128, help="buffer/file size per probe in MiB (default 128)")
    s.add_argument("--disk-dir", default=None, help="where to create the temporary disk-probe file (default: the system temp dir)")
    s.add_argument("--skip", default="", help="comma-separated probes to skip: ram,disk,pcie")
    s.add_argument("--json", nargs="?", const=True, default=False, metavar="FILE",
                   help="print the report as JSON; with FILE, also save it for plan/autotune reuse")
    s = sub.add_parser("autotune", help="measure the placements for this model and rank them (one bench per candidate)")
    _vram_args(s)
    s.add_argument("--max-runs", type=int, default=6, help="how many configurations to measure (default 6)")
    s.add_argument("--dry-run", action="store_true", help="print the candidate list and stop (loads nothing)")
    s.add_argument("--io-report", default=None, metavar="FILE",
                   help="reuse a saved `kindi io --json FILE` report instead of measuring the rates "
                        "again (also KINDI_IO_REPORT); a missing report falls back to one probe")
    s.add_argument("--include-cpu", action="store_true", help="also measure the CPU engine, even with a card present")
    s.add_argument("--timeout-s", type=float, default=600.0, help="per-candidate time limit (default 600 s)")
    s.add_argument("--json", default=None, metavar="FILE", help="record the candidates, every run and the winner")
    s = sub.add_parser("backends", help="list registered backend plugins")
    s.add_argument("--json", action="store_true", help="print registered backends as JSON")
    s = sub.add_parser("models", help="list the models and what fits this machine")
    s.add_argument("--json", action="store_true", help="one JSON list (id, what, size_gb, fits, downloaded)")
    s = sub.add_parser("cards", help="list every GPU: VRAM, free memory, PCIe link, bandwidth, supported or not")
    s.add_argument("--json", action="store_true", help="print the card inventory as JSON")
    s = sub.add_parser("place", help="place models on the cards and write the plan file (kindi place --help)",
                       add_help=False)
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s = sub.add_parser("route", help="one OpenAI endpoint in front of the plan's servers (kindi route --help)",
                       add_help=False)
    s.add_argument("rest", nargs=argparse.REMAINDER)
    sub.add_parser("kv", help="save and restore a running server's sessions (kindi kv --help)", add_help=False)
    sub.add_parser("connect", help="point a coding agent at the running server (kindi connect --help)", add_help=False)
    s = sub.add_parser("arc", help="Intel Arc engine (preview): kindi arc MODEL.gguf --gate / --bench (kindi arc --help)",
                       add_help=False)
    s.add_argument("rest", nargs=argparse.REMAINDER)
    s = sub.add_parser("use", help="download a model, build its pack and select it")
    s.add_argument("model")
    s.add_argument("--gguf", help="use this GGUF file instead of downloading it")
    return p


def _apply_overrides(a):
    """Merge the global CLI options into the config; command-only values stay on `a`."""
    ov = {k: getattr(a, k, None) for k in ("pack", "state_dir", "ctx", "host", "port", "api_key", "head",
                                       "lora")}
    if getattr(a, "serve_lora", None):
        ov["lora"] = (ov.get("lora") or []) + a.serve_lora
    lora = ov.get("lora")
    if isinstance(lora, list):
        ov["lora"] = ",".join(str(x) for x in lora)
    cfg = C.load(a.config, ov)
    if getattr(a, "tandem", None) is not None:
        cfg["tandem"] = a.tandem
    if getattr(a, "tandem_cpu_layers", None) is not None:
        cfg["tandem_cpu_layers"] = a.tandem_cpu_layers
    if getattr(a, "tandem_gpu", None) is not None:
        cfg["tandem_gpu"] = a.tandem_gpu
    if getattr(a, "vram_budget_mib", None) is not None:
        cfg["tandem_vram_mb"] = int(a.vram_budget_mib)
    if getattr(a, "vram_reserve_mib", None) is not None:
        cfg["tandem_reserve_mb"] = int(a.vram_reserve_mib)
    if getattr(a, "json", None) is not None:
        cfg["json"] = a.json
    if getattr(a, "sample_vram", False):
        cfg["sample_vram"] = True
    if getattr(a, "dcache", None) is not None:
        cfg["dcache"] = a.dcache
    if getattr(a, "split_at", None) is not None:
        cfg["split_at"] = a.split_at
    if getattr(a, "split_generated", None) is not None:
        cfg["split_generated"] = a.split_generated
    if getattr(a, "vram_sample_s", None) is not None:
        cfg["vram_sample_s"] = a.vram_sample_s
    return cfg


_COMMANDS = {
    "convert": cmd_convert,
    "fast-head": cmd_fast_head,
    "verify": cmd_verify,
    "selftest": cmd_selftest,
    "bench": cmd_bench,
    "kld": cmd_kld,
    "calibrate": cmd_calibrate,
    "plan": cmd_plan,
    "serve": cmd_serve,
    "turbo": cmd_turbo,
    "chat": cmd_chat,
    "head": cmd_head,
    "info": cmd_info,
    "caps": cmd_caps,
    "intel-info": cmd_intel_info,
    "intel-smoke": cmd_intel_smoke,
    "intel-cl": cmd_intel_cl,
    "intel-gemm": cmd_intel_gemm,
    "intel-sycl": cmd_intel_sycl,
    "mmproj": cmd_mmproj,
    "intel-caps": cmd_intel_caps,
    "intel-support": cmd_intel_support,
    "intel-tier": cmd_intel_tier,
    "intel-ternary": cmd_intel_ternary,
    "intel-pack": cmd_intel_pack,
    "intel-norm": cmd_intel_norm,
    "intel-run": cmd_intel_run,
    "intel-step": cmd_intel_step,
    "loop-info": cmd_loop_info,
    "io": cmd_io,
    "autotune": cmd_autotune,
    "backends": cmd_backends,
    "cards": cmd_cards,
    "place": cmd_place,
    "route": cmd_route,
    "models": cmd_models,
    "use": cmd_use,
    "sessions": cmd_sessions,
}


def _dispatch(cfg, a):
    """Call the selected command through the module global, so it stays replaceable."""
    return getattr(sys.modules[__name__], _COMMANDS[a.cmd].__name__)(cfg, a)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] == "kv":                    # saved sessions of a running server (kindi/kvsave.py)
        from . import kvsave
        return kvsave.cli(args[1:])
    if args and args[0] == "arc":                    # the 1.0 Intel Arc engine (Battlemage only upstream)
        if args[1:2] == ["pack"]:
            from .arc import backend as arc_backend
            return arc_backend.pack(args[2:])
        if args[1:2] == ["mtp"]:                     # the A3B MTP head for the Arc engine (kindi/arc/mtpget.py)
            from .arc import mtpget
            return mtpget.main(args[2:])
        from .arc import run as arc_run
        return arc_run.main(args[1:])
    if args and args[0] == "connect":               # point a coding agent at the server (kindi/connect.py)
        from . import connect
        try:
            cfg = C.load()                           # the configured host and port, when there is a kindi.conf
        except (SystemExit, Exception):  # noqa: BLE001 - connect also works without a usable config
            cfg = {}
        return connect.main(args[1:], cfg)
    if args and args[0] == "plan" and len(args) > 1 and not args[1].startswith("-"):
        from . import fingerprint  # kindi plan FILE: the model-family fingerprint
        return fingerprint.main(args[1:])
    if args and args[0] in ("place", "route"):     # their own options (kindi place --help), no config needed
        if args[0] == "place":
            from . import place
            return place.main(args[1:])
        from . import route
        return route.main(args[1:])
    _malloc_tuning()
    p = _build_parser()
    a = p.parse_args(argv)
    if not a.cmd:
        p.print_help()
        return 1
    if a.cmd == "inkling":
        from .inkling2_cli import run
        if a.max_tokens < 1 or (a.ctx is not None and a.ctx < 512):
            p.error("inkling requires --max-tokens >= 1 and --ctx >= 512")
        return run(a)
    if a.cmd == "serve" and getattr(a, "turbo", False):
        # upstream 0.8.0 sets the variable before the config load, which maps it to cfg["turbo"]; without
        # this line the flag parses and does nothing (found by the cli-level equivalence test, 2026-11-28)
        os.environ["KINDI_TURBO"] = "1"
    from .sessions import SessionQuotaExceeded
    try:
        return _dispatch(_apply_overrides(a), a)
    except SessionQuotaExceeded as e:
        # Every session-writing command, not only chat/import, gets the same one-line exit.
        raise SystemExit("kindi: %s" % e) from None


if __name__ == "__main__":
    sys.exit(main())
