"""Kindi configuration.

Precedence (later wins): built-in defaults < config file < environment (KINDI_<KEY>) < command-line flags.
The config file is INI with a [kindi] section; it is looked for at --config, $KINDI_CONFIG, ./kindi.conf and
~/.kindi/kindi.conf, in that order. See kindi.conf.example for every key.
"""
import configparser
import json
import ctypes
import math
import os
import re

from .jsonio import load_json

BONSAI25_HEAD = "bonsai25-mtp.npz"   # an MTP head copied into the pack (kindi/bonsai25_mtp.py)

DEFAULTS = {
    # where things live
    "pack": "~/.kindi/pack",            # the converted model (kindi convert)
    "state_dir": "~/.kindi/state",      # saved prompt openings, head mode, kernel cache
    # server
    "host": "127.0.0.1",                # 0.0.0.0 to serve the LAN
    "port": "8093",
    "api_key": "",                      # if set, clients must send Authorization: Bearer <api_key>
    "model_name": "auto",              # infer the reported id from the selected pack
    "max_body_mb": "16",                # largest request body the HTTP server accepts
    "queue_max": "8",                   # requests that may wait behind the active one
    "rate_limit_per_min": "0",          # generation requests per source address per minute (0: off)
    "log_json": "0",                    # 1: one JSON access-log line per inference request
    "turbo": "0",                       # 1: the faster settings with slightly different output (kindi turbo lists them)
    # engine
    "ctx": "24576",                     # requested context; each backend clamps it to available device memory
    "slots": "1",                       # requests at the same time (plan engine shares a batched pass; CPU/Arc engines use one engine per slot)
    "lora": "",                         # LoRA adapter: a PEFT folder / file, or the hash of one converted into the pack
    "head": "exact",                    # exact | fast (shortlist head, ~15% faster, approximate)
    "mmproj_place": "ram",              # vision projector (mmproj-*.gguf): ram (host RAM, off the card) | vram | auto (ram)
    "fast_clusters": "256",             # clusters scored by the fast head
    "tandem_vram_mb": "0",              # tandem GPU ceiling in MiB (0: no ceiling)
    "tandem_reserve_mb": "512",         # free card memory the tandem planner leaves for the display/driver
    # prompt cache
    "checkpoint_every": "256",          # recurrent-state checkpoint spacing (tokens)
    "prefix_max": "8",                  # saved prompt openings kept on disk
    "opening_disk_mb": "4096",          # saved openings: total disk budget in MiB (0: unlimited)
    "prefix_min": "512",                # smallest opening worth saving (tokens)
    "park_max": "3",                    # other conversations kept in host RAM
    "checkpoint_budget_mb": "0",        # host RAM for checkpoints and parked conversations (0: 20% of the RAM)
    "turn_save": "1",                   # 1: save the state at the end of each turn to disk, in the background (dense Runner path)
    "turn_keep": "4",                   # saved turns: conversations kept on disk (the newest turn of each)
    "turn_disk_mb": "4096",             # saved turns: disk space they may use
    "turn_min": "64",                   # saved turns: shortest conversation worth saving (tokens)
    "session_max": "0",                 # chat sessions kept on disk (0: unlimited)
    "session_disk_mb": "0",             # chat sessions' total disk budget in MiB (0: unlimited)
    "repeat_stop": "0",                 # 1: stop a reply caught in a repeating loop (close it while thinking)
    "lookup": "5",                      # Nanbeige: prompt-lookup drafting, up to this many tokens per check (0: off)
    "mtp_head": "",                     # Nanbeige: an MTP head file, a second draft source (empty: none)
    "draft_model": "",                  # dense Llama-family files: a smaller GGUF of the same vocabulary for lossless speculative decoding (empty: off)
    "draft_k": "4",                     # dense speculative decoding: drafted tokens per round
    "kv_cache": "auto",                 # Nanbeige: the K/V cache, auto, f16 or q8_0 (auto: f16 when it fits, else q8_0)
    "reasoning_effort": "",             # 27B template: xhigh | medium | low (empty: the template default, xhigh)
    # generation defaults (a request's own values win)
    "max_tokens": "1024",
    "temperature": "0.7",
    "top_p": "0.8",
    "top_k": "20",
    "min_p": "0",                       # 0: off; else drop the tokens below min_p times the best one's probability
    "repeat_penalty": "1.0",            # 1.0: off; llama.cpp's repeat penalty (the output is then not token-exact)
    "repeat_last_n": "64",              # the tokens that repeat_penalty looks at (-1: the whole context)
    "presence_penalty": "0",            # OpenAI's additive presence penalty: -2..2, 0 = off (Bonsai backends)
    "sampling_profile": "default",       # default | publisher: the model publisher's sampling values (Bonsai only)
}

INT_KEYS = {"repeat_stop", "lookup", "draft_k", "port", "ctx", "slots", "fast_clusters", "tandem_vram_mb", "tandem_reserve_mb",
            "checkpoint_every", "checkpoint_budget_mb", "prefix_max", "opening_disk_mb",
            "prefix_min", "park_max",
            "turn_save", "turn_keep", "turn_disk_mb", "turn_min",
            "session_max", "session_disk_mb",
            "max_tokens", "top_k", "repeat_last_n", "max_body_mb", "queue_max", "rate_limit_per_min", "log_json"}
FLOAT_KEYS = {"temperature", "top_p", "min_p", "repeat_penalty", "presence_penalty"}
PATH_KEYS = {"pack", "state_dir"}



# A stream keepalive is a progress signal, not a request timeout. The ceiling rejects
# an absurd/typo value that would disable progress for practical purposes; it is not a
# promise for every client. A client with a shorter idle deadline (Node's is 300 s)
# must choose a smaller interval.
KEEPALIVE_MAX_S = 3600.0


def env_seconds(name, default, maximum=None):
    """A positive number of seconds from the environment, or `default` when unset or empty.

    `float(os.environ.get(name, "10"))` died with a bare `could not convert string to float: 'abc'`
    (naming neither the variable nor a fix) and accepted `0`, which is not a period at all: a server
    that reads it as a keepalive interval then loops on its own timeout. A caller that passes
    `maximum` refuses values above that bound too; the keepalive uses one hour.
    """
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        value = float(default)
    else:
        try:
            value = float(raw)
        except ValueError:
            raise ValueError("kindi: %s must be a number of seconds (got %r)" % (name, raw)) from None
    if not value > 0:
        raise ValueError("kindi: %s must be greater than 0 seconds (got %r)"
                         % (name, raw if raw is not None else default))
    if maximum is not None and value > maximum:
        raise ValueError("kindi: %s must be at most %g seconds (got %r)"
                         % (name, maximum, raw if raw is not None else default))
    return value


def env_seconds_or_exit(name, default, maximum=None):
    """The module-level startup form of `env_seconds`: a bad value is a one-line SystemExit.

    A server reads its keepalive while it is being imported. Letting the parser's ValueError
    escape there prints a traceback before the actionable message, unlike the constructor's
    startup refusals; this wrapper keeps the same parser and the same tests for the library
    form, while module import fails cleanly.
    """
    try:
        return env_seconds(name, default, maximum)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def _validate(cfg):
    """Reject impossible values before a backend or socket touches them.

    Type conversion alone is not enough: a negative context, a port outside the socket range or
    ``top_p=0`` otherwise fails deep inside an engine or the HTTP server, with a traceback instead
    of an actionable configuration error.
    """
    limits = (
        ("port", 1, 65535),
        ("max_body_mb", 1, None),
        ("queue_max", 0, None),
        ("rate_limit_per_min", 0, None),
        ("log_json", 0, 1),
        ("ctx", 1, None),
        ("fast_clusters", 1, None),
        ("tandem_vram_mb", 0, None),
        ("tandem_reserve_mb", 0, None),
        ("checkpoint_every", 1, None),
        ("prefix_max", 0, None),
        ("opening_disk_mb", 0, None),
        ("prefix_min", 0, None),
        ("park_max", 0, None),
        ("checkpoint_budget_mb", 0, None),
        ("session_max", 0, None),
        ("session_disk_mb", 0, None),
        ("slots", 1, 8),
        ("turn_save", 0, 1),
        ("turn_keep", 0, None),
        ("turn_disk_mb", 0, None),
        ("turn_min", 0, None),
        ("repeat_stop", 0, 1),
        ("draft_k", 1, None),
        ("max_tokens", 1, None),
        ("top_k", 0, None),
        ("repeat_last_n", -1, None),
        ("lookup", 0, None),
        ("temperature", 0, None),
    )
    for key, low, high in limits:
        value = cfg[key]
        if value < low or (high is not None and value > high):
            if high is None:
                raise SystemExit("kindi: %s must be at least %s (got %r)" % (key, low, value))
            raise SystemExit("kindi: %s must be between %s and %s (got %r)" % (key, low, high, value))
    if not 0 < cfg["top_p"] <= 1:
        raise SystemExit("kindi: top_p must be greater than 0 and at most 1 (got %r)" % cfg["top_p"])
    if not 0 <= cfg["min_p"] <= 1:
        raise SystemExit("kindi: min_p must be between 0 and 1 (got %r)" % cfg["min_p"])
    if cfg["repeat_penalty"] <= 0:
        raise SystemExit("kindi: repeat_penalty must be greater than 0 (got %r)" % cfg["repeat_penalty"])
    if not -2 <= cfg["presence_penalty"] <= 2:
        raise SystemExit("kindi: presence_penalty must be between -2 and 2 (got %r)" % cfg["presence_penalty"])


class Config(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def path(self, k, *more):
        return os.path.join(self[k], *more)


def _candidates(explicit):
    if explicit:
        return [explicit]
    out = []
    if os.environ.get("KINDI_CONFIG"):
        out.append(os.environ["KINDI_CONFIG"])
    out += ["kindi.conf", os.path.expanduser("~/.kindi/kindi.conf")]
    return out


def _sm_major():
    """the compute capability major of the first visible CUDA card (0 when there is none), without a context"""
    try:
        from .gpudrv import libcuda
        cu, dev, major = libcuda(), ctypes.c_int(0), ctypes.c_int(0)
        if cu.cuInit(0) or cu.cuDeviceGet(ctypes.byref(dev), 0) or cu.cuDeviceGetAttribute(ctypes.byref(major), 75, dev):
            return 0
        return major.value
    except (OSError, AttributeError):
        return 0


def _bonsai_release(man):
    """The catalog id of a Ternary-Bonsai-2 release pack ("bonsai-27b"), found by its source sha256; else None."""
    from .catalog_id import variant_for
    v = variant_for(man)
    mid = v.get("model_id") if v and v.get("family") == "bonsai-ternary" else None
    return mid if mid and mid.startswith("bonsai-") else None


def _bonsai25_mtp(cfg):
    """Bonsai 2.5 27B with its MTP head in the pack (python -m kindi.bonsai25_mtp) on an sm_80+ card: two-draft MTP
    on the tensor-core plan engine by default (0.8, RTX 3090: write 85-87 -> 135-167 tok/s, the same greedy tokens).
    Any KINDI_SPEC setting (KINDI_SPEC=0: off) wins. The pack's id is bonsai2.5-27b here, bonsai25-27b upstream."""
    head = os.path.join(cfg.get("pack") or "", BONSAI25_HEAD)
    if cfg.get("model_name") not in ("bonsai2.5-27b", "bonsai25-27b") or "KINDI_SPEC" in os.environ \
            or not os.path.isfile(head):
        return
    if os.environ.get("KINDI_DEVICE", "gpu") == "cpu" or _sm_major() < 8:
        return
    for k, v in (("KINDI_TC", "1"), ("KINDI_FD", "1"), ("KINDI_SPEC", "mtp"), ("KINDI_SPEC_K", "2"),
                 ("KINDI_MTP_HEAD", head),
                 # this head is generated from this pack's own GGUF, so it is not in the download
                 # registry; its base_sha256 is still checked against the pack (mtp_heads.check_base)
                 ("KINDI_MTP_HEAD_ALLOW_UNREGISTERED", "1")):
        os.environ.setdefault(k, v)


SELECTION = "kindi-use.json"      # written by `kindi use` next to packs/ when KINDI_PACK in the environment is a folder


def pack_home(pack):
    """the folder that holds models/ and packs/ for PACK (/data for /data/pack-27b and for /data/packs/ID)"""
    base = os.path.dirname(os.path.normpath(os.path.expanduser(pack)))
    if os.path.basename(base) == "packs":
        base = os.path.dirname(base)
    return base or "."


def _use_selection(env_pack, env_name):
    """the `kindi use` choice that replaces KINDI_PACK=ENV_PACK, or None.

    A container keeps the KINDI_PACK that the installer gave it, so `kindi use` cannot change the environment. It
    records the pack it selected and the KINDI_PACK value it replaces in PACK_HOME/kindi-use.json. That choice wins only
    while KINDI_PACK still has that value: a new KINDI_PACK (a new install, or a container made again) wins over it."""
    path = os.path.join(pack_home(env_pack), SELECTION)
    try:
        with open(path) as f:
            sel = json.load(f)
    except (OSError, ValueError):
        return None
    norm = lambda p: os.path.abspath(os.path.expanduser(p or ""))
    if norm(sel.get("replaces_pack")) != norm(env_pack) or not os.path.isfile(os.path.join(sel.get("pack", ""),
                                                                                           "kindi_pack.json")):
        return None
    sel["path"] = path
    sel["keep_name"] = env_name is not None and env_name != sel.get("replaces_model_name")
    return sel


def load(explicit=None, overrides=None):
    vals = dict(DEFAULTS)
    explicit_keys = set()          # the keys the user actually set: a sampling profile does not override them
    source, file_pack = None, False
    for p in _candidates(explicit):
        if p and os.path.exists(p):
            cp = configparser.ConfigParser()
            cp.read(p)
            if cp.has_section("kindi"):
                for k, v in cp.items("kindi"):
                    if k not in DEFAULTS:
                        raise SystemExit("kindi: unknown config key %r in %s" % (k, p))
                    vals[k] = v
                    explicit_keys.add(k)
            file_pack = cp.has_option("kindi", "pack")
            source = p
            break
        if explicit:
            raise SystemExit("kindi: config file not found: %s" % p)
    pack_source = "config file %s" % source if file_pack else "built-in default"
    for k in DEFAULTS:
        e = os.environ.get("KINDI_" + k.upper())
        if e is not None:
            vals[k] = e
            explicit_keys.add(k)
    if "KINDI_PACK" in os.environ:
        pack_source = "KINDI_PACK in the environment"
        sel = _use_selection(os.environ["KINDI_PACK"], os.environ.get("KINDI_MODEL_NAME"))
        if sel:
            vals["pack"] = sel["pack"]
            if not sel["keep_name"]:
                vals["model_name"] = "auto"
            pack_source = "kindi use %s (%s), which replaces KINDI_PACK=%s" % (sel.get("model", "?"), sel["path"],
                                                                              os.environ["KINDI_PACK"])
    for k, v in (overrides or {}).items():
        if v is not None:
            vals[k] = str(v)
            explicit_keys.add(k)
            if k == "pack":
                pack_source = "--pack on the command line"
    cfg = Config()
    for k, v in vals.items():
        raw = v
        v = v.strip()
        if k in INT_KEYS:
            try:
                cfg[k] = int(v)
            except ValueError:
                raise SystemExit("kindi: %s must be an integer (got %r)" % (k, raw))
        elif k in FLOAT_KEYS:
            try:
                num = float(v)
            except ValueError:
                raise SystemExit("kindi: %s must be a number (got %r)" % (k, raw))
            if not math.isfinite(num):      # "nan"/"inf" parse but make every later comparison false
                raise SystemExit("kindi: %s must be a finite number (got %r)" % (k, raw))
            cfg[k] = num
        elif k in PATH_KEYS:
            cfg[k] = os.path.abspath(os.path.expanduser(v))
        elif k == "lora" and v:
            cfg[k] = os.path.expanduser(v)
        else:
            cfg[k] = v
    _validate(cfg)
    if cfg["model_name"] == "auto":
        manifest = os.path.join(cfg["pack"], "kindi_pack.json")
        m = load_json(manifest) if os.path.isfile(manifest) else {}
        # which family claims the pack is the adapters' answer, not a second list here: the
        # literal tuple that used to live at this line forgot nanbeige and dsv41, so those packs
        # reported a Bonsai id (2026-11-16 audit, F3).
        from .modelids import adapter_model_id

        claimed = adapter_model_id(m)
        if claimed:
            cfg["model_name"] = m.get("model_id") or claimed
        elif m.get("backend") == "kindi_qwen4exp":
            cfg["model_name"] = m.get("model_id") or "flashnext"
        elif m.get("backend") == "kindi_inkling2":
            cfg["model_name"] = m.get("model_id") or "inkling2"
        elif _bonsai_release(m):
            # a Ternary-Bonsai-2 release file, known by its sha256 whatever its file name (kindi.catalog_id)
            cfg["model_name"] = _bonsai_release(m).replace("bonsai-", "bonsai2-", 1)
        else:
            # the GGUF's general.name, then its file name: some files name the model only "Hf"
            size = None
            for text in (m.get("model") or "", m.get("source_file") or ""):
                size = re.search(r"(\d+(?:\.\d+)?)b(?:\b|-|_)", text.lower())   # Ternary-Bonsai-2-9B -> 9b
                if size:
                    break
            cfg["model_name"] = "bonsai2-%sb" % (size.group(1) if size else "2")
    _bonsai25_mtp(cfg)
    if cfg["head"] not in ("exact", "fast"):
        raise SystemExit("kindi: head must be exact or fast, not %r" % cfg["head"])
    if cfg["sampling_profile"].lower() not in ("default", "publisher"):
        raise SystemExit("kindi: sampling_profile must be default or publisher, not %r" % cfg["sampling_profile"])
    cfg["sampling_profile"] = cfg["sampling_profile"].lower()
    cfg["explicit"] = frozenset(explicit_keys)
    cfg["source"] = source or "(built-in defaults)"
    cfg["pack_source"] = pack_source
    return cfg
