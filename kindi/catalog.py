"""The models Kindi runs: `kindi models` lists them and what fits this machine, `kindi use ID` downloads one (with
resume and a sha256 check), builds its pack and selects it.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import configparser
import hashlib
import json
import os
import urllib.request

HF = "https://huggingface.co"

# id: file, download URL (None: give the file with --gguf), sha256, size in bytes, card memory in MiB for one card
# (and for each of two cards in tensor parallel, 0 when the model does not split), and a short description
MODELS = {
    "bonsai-2b": dict(file="Ternary-Bonsai-2-2B-PTQ1_0.gguf", repo="prism-ml/Ternary-Bonsai-2-2B-gguf",
                      sha="36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa", size=429183456,
                      one=900, two=0, what="Ternary-Bonsai-2 2B (ternary weights)", cpu=True),
    "bonsai-4b": dict(file="Ternary-Bonsai-2-4B-PTQ1_0.gguf", repo="prism-ml/Ternary-Bonsai-2-4B-gguf",
                      sha="56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60", size=949549920,
                      one=1900, two=0, what="Ternary-Bonsai-2 4B (ternary weights)", cpu=True),
    "bonsai-9b": dict(file="Ternary-Bonsai-2-9B-PTQ1_0.gguf", repo="prism-ml/Ternary-Bonsai-2-9B-gguf",
                      sha="3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b", size=1997486976,
                      one=3800, two=0, what="Ternary-Bonsai-2 9B (ternary weights)", cpu=True),
    "bonsai-27b": dict(file="Ternary-Bonsai-2-27B-PTQ1_0.gguf", repo="prism-ml/Ternary-Bonsai-2-27B-gguf",
                       sha="53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3", size=5946648928,
                       one=7600, two=3800, what="Ternary-Bonsai-2 27B (ternary weights)", cpu=True),
    # Ternary Bonsai 2.5 27B (released 2026-11-24): the same Qwen3.8-27B geometry and 5.9 GB PTQ1_0 file as the
    # 27B above, retrained for agentic coding and multi-turn tool use; see docs/BONSAI-2-SUPPORT.md section 1a.
    "bonsai-2.5-27b": dict(file="Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", repo="prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
                           sha="929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe", size=5993834848,
                           one=7600, two=3800, what="Ternary-Bonsai-2.5 27B (agentic, ternary weights)",
                           cpu=True),
    # The same release with its MTP draft head in the file (a 65th block). The converter builds the
    # same 64-layer pack and records the head in the manifest; Kindi does not draft with it yet.
    "bonsai-2.5-27b-mtp": dict(file="Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
                               repo="prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
                               sha="e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431",
                               size=6232818944, one=7600, two=3800,
                               what="Ternary-Bonsai-2.5 27B with MTP draft head (agentic)", cpu=True),
    # The 0.8.0 id for the same file, kept because upstream's own code names it: `bonsai25_mtp.py` reads its
    # sha as base_sha256, `verify.py` picks the bundled reference by it and `convert.py` stamps the pack with
    # it. Our ids above are what the fork's docs, profiles and tests use, so a pack may carry either.
    "bonsai25-27b": dict(file="Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", repo="prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
                         sha="929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe", size=5993834848,
                         one=7600, two=3800, what="Ternary-Bonsai-2.5 27B (0.8.0 id; same file as bonsai-2.5-27b)",
                         cpu=True),
    "nemotron-e4b": dict(file="NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q3_K_XL.gguf", repo="unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF",
                         sha="3f8032b9d2c18536c4ac51b97959a563cc27434de99823640c98147edc62ce9b", size=4219133120,
                         one=3300, two=2400, what="NVIDIA Nemotron 3.5 Bolt E4B (Gemma 4), UD-Q3_K_XL"),
    "nanbeige-33b": dict(file="AH-Nanbeige4.3-33B-IQ3_XXS.gguf", repo="ahtx/AH-Nanbeige4.3-33B-IQ3_XXS-GGUF",
                         sha="9d4f18e8a22573c94b18a455147e807a8b9d2cd4b30302f2a4639c2db0a6c239", size=13108685952,
                         one=16200, two=0, split=(15500, 700), what="AH-Nanbeige4.3-33B, IQ3_XXS",
                         card="https://huggingface.co/ahtx/AH-Nanbeige4.3-33B-IQ3_XXS-GGUF"),
    # Nota AI's ternary Nemotron 3.5 Lightning 30B-A3B, GGUF by boro64; licence: OpenMDW 1.1 (openmdw.ai/license/1-1)
    # One card of 10 GB holds all of it; on 6 to 8 GB cards the least used experts stay in host memory.
    "lightning-30b": dict(file="Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf",
                          repo="boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF",
                          sha="38854de649212dc2761006b75afbc41412e7531f763c3ff965bd31f969bb14f3", size=9472656320,
                          one=5800, two=0, what="Nemotron 3.5 Lightning 30B-A3B, ternary (Nota AI), Q2_0",
                          card="https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF"),
    # k09 models (0.9): the publishers' own Q4_K_M GGUFs
    "minicpm5-2b": dict(file="MiniCPM5-2B-Q4_K_M.gguf", repo="openbmb/MiniCPM5-2B-GGUF",
                        sha="ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd", size=1561318368,
                        one=2400, two=0, what="OpenBMB MiniCPM5-2B, Q4_K_M (Apache-2.0)",
                        card="https://huggingface.co/openbmb/MiniCPM5-2B"),
    "lfm3-1.7b": dict(file="LFM3-1.7B-Q4_K_M.gguf", repo="LiquidAI/LFM3-1.7B-GGUF",
                      sha="3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4", size=1099627808,
                      one=1500, two=0, what="Liquid AI LFM3-1.7B, Q4_K_M (LFM Open License v1.0)",
                      card="https://huggingface.co/LiquidAI/LFM3-1.7B"),
}


def _cards():
    """(name, MiB) of each visible GPU; [] without a GPU"""
    try:
        import cupy as cp
        out = []
        for i in range(cp.cuda.runtime.getDeviceCount()):
            p = cp.cuda.runtime.getDeviceProperties(i)
            n = p["name"].decode() if isinstance(p["name"], bytes) else str(p["name"])
            out.append((n, int(p["totalGlobalMem"]) >> 20))
        return out
    except Exception:  # noqa: BLE001 - device listing probe: no GPU/CuPy means no cards
        return []


def _intel_cards():
    """(name, MiB) of a visible A770, separate from the CUDA `fits` arithmetic.

    The A770 is the only Arc with a live server/hardware run, so only its rows
    carry the Arc label; other Arc cards remain unmeasured. Arc must not be
    counted as a CUDA card: a 16 GB A770 would otherwise make every CUDA-fits
    row claim "one card" while `ArcEngine` has no CUDA kernels at all.
    """
    try:
        from .cards import intel_cards

        # One Intel inventory source: cards.intel_cards already handles a missing
        # loader and records the Arc/non-Arc verdict.
        return [(c["name"], int(c.get("vram_mib") or 0))
                for c in intel_cards()
                if c.get("verdict") == "arc" and "a770" in str(c.get("name")).lower()]
    except Exception:  # noqa: BLE001 - no Intel loader is not a catalog failure
        return []


def fits(m, cards):
    """'one card', 'two cards' (or 'N cards' for a model that splits its layers over any number) or '' for this
    machine"""
    if any(mb >= m["one"] for _, mb in cards):
        return "one card"
    if m.get("split"):                    # (total MiB, MiB on each card): the largest cards first
        need, each, have = m["split"][0], m["split"][1], 0
        for n, mb in enumerate(sorted((mb for _, mb in cards), reverse=True), 1):
            have += mb
            if have >= need + each * n:
                return "%d cards" % n
        return ""
    if m["two"] and len(cards) >= 2 and sorted(mb for _, mb in cards)[-2] >= m["two"]:
        return "two cards"
    return ""


def model_dir(cfg):
    base = os.path.dirname(os.path.normpath(os.path.expanduser(cfg["pack"])))
    if os.path.basename(base) == "packs":   # a pack that `kindi use` made (KINDI_HOME/packs/ID): the same home
        base = os.path.dirname(base)
    return os.path.join(base or ".", "models")


def _download_state(path, m):
    """A cheap, honest presence label for `kindi models`.

    Existence alone used to be reported as "downloaded" even when the local
    copy was truncated or damaged. `kindi use` is the hash-verifying path;
    this label only checks presence and size so a listing never claims more
    than it knows.
    """
    if not os.path.isfile(path):
        return ""
    if os.path.getsize(path) != m["size"]:
        return "present (wrong size)"
    return "present (size ok, unchecked)"


def _pack_dir(d, mid):
    return os.path.join(os.path.dirname(os.path.normpath(d)), "packs", mid)


def _server_pack(d, mid):
    """Whether the installed pack, if any, is the artifact the Arc gate accepts.

    `kindi models` is a catalog listing, so no local pack means the catalog
    artifact's measured SHA decides (the row stays labelled).  When a pack is
    installed under the id, its own manifest decides: a local PQ2/Q2 or five-trit
    pack must not be advertised as an Arc server just because the catalog row
    has the same name.
    """
    from .intel_gate import server_supported
    from .jsonio import load_json

    pack = _pack_dir(d, mid)
    manifest = os.path.join(pack, "kindi_pack.json")
    if not os.path.exists(pack):
        return True
    if not os.path.isdir(pack) or not os.path.isfile(manifest):
        return False
    try:
        man = load_json(manifest)
        return isinstance(man, dict) and bool(server_supported(man))
    except (OSError, TypeError, ValueError):
        return False


def _no_card_label(m):
    """What this machine can do with a model when no card fits it (the human listing only).

    With no card at all the listing called every model "too large", including the 2B/4B/9B that the
    CPU engine runs on this same host (2026-11-24, on a GPU-less Windows machine): "too large" reads
    as "this machine cannot run it", which was wrong for three of the seven. `fits()` stays the
    card-only answer (tests and Kindi Monitor read it), so the CPU lane is a display label naming
    the engine that would run the model, not a fit claim - the pack still has to fit host RAM, which
    this listing does not measure.

    The 27B rows are in that lane too, since 2026-11-26: the CPU engine ran the 27B (4/4
    token-exact, `docs/CPU-SUPPORT.md`) and both 2.5 27B files (load and generate,
    `docs/BONSAI-2-SUPPORT.md` section 1a), so on a cardless host "GPU only" was wrong for them as
    well. A 27B label without a RAM figure would read as runnable on a 16 GiB host, so the big
    packs name the host RAM the measured CPU run needed (~32 GiB); the listing still does not
    measure this host's RAM, it only stops implying the pack is small.
    """
    if not m.get("cpu"):
        return "GPU only"
    return "CPU engine (~32 GiB RAM)" if m["size"] > 5_000_000_000 else "CPU engine"


def list_models(cfg, log=print, as_json=False):
    cards = _cards()
    if as_json:                      # for programs (Kindi Monitor's model selector): stdout only, no log lines
        d = model_dir(cfg)
        print(json.dumps([{"id": mid, "what": m["what"], "size_gb": round(m["size"] / 1e9, 1),
                           "fits": fits(m, cards) or "", "downloaded": os.path.isfile(os.path.join(d, m["file"]))}
                          for mid, m in MODELS.items()]))
        return
    log("GPUs: %s" % (", ".join("%s (%d MiB)" % c for c in cards) or "none (the CPU engine runs the Bonsai models)"))
    intel = _intel_cards()
    if intel:
        log("Intel Arc: %s; `kindi intel-support PACK|GGUF` reports the Bonsai/Dory fit and the "
            "Inkling CPU-only limit" % ", ".join("%s (%d MiB)" % c for c in intel))
    d = model_dir(cfg)
    for mid, m in MODELS.items():
        state = _download_state(os.path.join(d, m["file"]), m)
        where = fits(m, cards) or _no_card_label(m)
        from .intel_gate import SERVER_PACK_IDS

        if intel and mid in SERVER_PACK_IDS and _server_pack(d, mid):
            # The 2.5 27B artifact (and its -mtp variant, whose base model is the
            # same) and Bonsai 2's 2B pack have the live Arc server check.  The
            # `bonsai-2b` row's catalog SHA is the gate's measured PTQ1_0 source
            # (pinned by a test); Bonsai 2's 27B row stays CPU until its own pack
            # is run on the card.
            where = "Arc server" if where == "GPU only" else "Arc server / CPU"
        log("  %-13s %-52s %5.1f GB  %-10s %s" % (mid, m["what"], m["size"] / 1e9, where, state))
    log("kindi use ID  downloads a model, builds its pack and selects it")


def _sha256_file(path):
    """SHA-256 of a file, streaming so a multi-gigabyte GGUF is never fully in memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _verified_marker(path):
    return path + ".verified.json"


def _matches_catalog(path, m):
    """True when an already-downloaded file is the catalog bytes, by size and SHA-256.

    `use` used to trust any file that merely existed, so a truncated or damaged
    local copy could be converted as if it were the catalog model. This is the
    presence check for the download path.

    The result is cached next to the file (size + mtime_ns + sha256): re-reading a
    9.5-13 GB GGUF on every `kindi use` costs 40-90 s on a desktop disk even when
    nothing changed. A different size or mtime invalidates the marker, so a
    replaced or truncated file is hashed again.
    """
    if not os.path.isfile(path):
        return False
    st = os.stat(path)
    if st.st_size != m["size"]:
        return False
    marker = _verified_marker(path)
    try:
        with open(marker) as f:
            seen = json.load(f)
        if (seen.get("size") == st.st_size and seen.get("mtime_ns") == st.st_mtime_ns
                and seen.get("sha256") == m["sha"]):
            return True
    except Exception:  # noqa: BLE001 - a missing or damaged marker just means "hash it"
        pass
    if _sha256_file(path) != m["sha"]:
        return False
    try:
        with open(marker, "w") as f:
            json.dump({"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": m["sha"]}, f)
    except OSError:
        pass
    return True


def _download(url, path, size, sha, log):
    """resume a partial download, then check the sha256"""
    part = path + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > size:
        # A `.part` larger than the catalog entry cannot be a prefix of it (an interrupted write or a
        # replaced entry). Hashing it produced "wrong sha256 (delete it and retry)"; say what happened
        # and restart from zero, which also truncates the stale file.
        log("  partial file is larger than expected (%.1f of %.1f GB); restarting the download"
            % (have / 1e9, size / 1e9))
        have = 0
    if have < size:
        req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have} if have else {})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
            if have and r.status != 206:
                raise SystemExit("kindi: the server does not resume downloads; delete %s and retry" % part)
            got, step = have, 1 << 30
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b); got += len(b)
                if got // step != (got - len(b)) // step:
                    log("  %.1f of %.1f GB" % (got / 1e9, size / 1e9))
    log("checking sha256")
    h = hashlib.sha256()
    with open(part, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    if h.hexdigest() != sha:
        raise SystemExit("kindi: %s has the wrong sha256 (delete it and retry)" % part)
    os.replace(part, path)


def _select(cfg, pack, log):
    """write pack = PACK into the config file in use (or ~/.kindi/kindi.conf)"""
    src = cfg.get("source", "")
    path = src if src and os.path.isfile(src) else os.path.expanduser("~/.kindi/kindi.conf")
    c = configparser.ConfigParser()
    if os.path.isfile(path):
        c.read(path)
    if not c.has_section("kindi"):
        c.add_section("kindi")
    c.set("kindi", "pack", pack)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        c.write(f)
    log("selected: pack = %s in %s" % (pack, path))
    env = os.environ.get("KINDI_PACK")
    if env and os.path.abspath(os.path.expanduser(env)) != os.path.abspath(pack):
        link = os.path.expanduser(env)
        if os.path.islink(link) or not os.path.exists(link):    # the installer's layout: KINDI_PACK is a link
            tmp = link + ".new"
            if os.path.lexists(tmp):
                os.remove(tmp)
            try:
                os.symlink(pack, tmp); os.replace(tmp, link)
            except (OSError, NotImplementedError) as exc:
                # Windows without Developer Mode or admin cannot create symlinks
                # (WinError 1314), and a platform without symlink support at all raises
                # NotImplementedError. The config file above is already written, so a
                # link failure must not fail the command that selected the model.
                try:
                    if os.path.lexists(tmp):
                        os.remove(tmp)
                except OSError:
                    pass                      # a leftover .new must not fail the selection either
                log("note: cannot update the KINDI_PACK symlink %s (%s); the config file "
                    "was updated instead" % (link, exc))
            else:
                log("KINDI_PACK (%s) now points to %s" % (link, pack))
        else:                                                    # a folder (the installer's containers): record the
            from .config import SELECTION, pack_home            # choice next to it; it wins while KINDI_PACK is unchanged
            sel = os.path.join(pack_home(env), SELECTION)
            rec = {"model": os.path.basename(os.path.normpath(pack)), "pack": os.path.abspath(pack),
                   "replaces_pack": env, "replaces_model_name": os.environ.get("KINDI_MODEL_NAME")}
            tmp = sel + ".new"
            with open(tmp, "w") as f:
                json.dump(rec, f, indent=1)
            os.replace(tmp, sel)
            log("KINDI_PACK=%s is set in the environment. %s records this choice; it wins over KINDI_PACK=%s "
                "until KINDI_PACK changes (delete %s to go back)" % (env, sel, env, sel))


def use(cfg, mid, gguf=None, log=print):
    if mid not in MODELS:
        raise SystemExit("kindi: unknown model %r (kindi models lists them)" % mid)
    m = MODELS[mid]
    if m.get("card"):
        log("model card: %s" % m["card"])
    cards = _cards()
    if cards and not fits(m, cards) and m.get("split"):
        log("note: %s needs %d MiB on one card, or %d MiB in total on several (NVIDIA sm_80 and later); this machine "
            "may not hold it" % (mid, m["one"], m["split"][0] + 2 * m["split"][1]))
    elif cards and not fits(m, cards):
        log("note: %s needs a card with %d MiB%s; this machine may not hold it" %
            (mid, m["one"], " (or two with %d MiB each)" % m["two"] if m["two"] else ""))
    if not gguf:
        d = model_dir(cfg); os.makedirs(d, exist_ok=True)
        gguf = os.path.join(d, m["file"])
        if not _matches_catalog(gguf, m):
            if not m["repo"]:
                raise SystemExit("kindi: %s has no download address in this version; download %s and run "
                                 "kindi use %s --gguf FILE" % (mid, m["file"], mid))
            if os.path.isfile(gguf):
                log("existing %s does not match the catalog size/SHA-256; checking the download again" % m["file"])
            else:
                log("downloading %s (%.1f GB)" % (m["file"], m["size"] / 1e9))
            _download("%s/%s/resolve/main/%s" % (HF, m["repo"], m["file"]), gguf, m["size"], m["sha"], log)
    pack = _pack_dir(model_dir(cfg), mid)
    from .convert import convert_atomic
    if not os.path.isfile(os.path.join(pack, "kindi_pack.json")):
        convert_atomic(gguf, pack, log=log)
    _select(cfg, pack, log)
    log("restart kindi serve to load %s" % mid)
    return 0
