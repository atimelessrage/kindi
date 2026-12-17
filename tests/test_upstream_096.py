# SPDX-License-Identifier: AGPL-3.0-only
"""The behaviours official Kindi 0.9.5/0.9.6 added, and the Qwen4 text family they brought.

These are requirement-level tests: the observable output of the tool-call parser, the
server's error accounting, the prompt-read retry and the Qwen4 identity/reference data.
No model pack, CUDA device or PyTorch install is needed.
"""
import contextlib
import json
import sys
import types
from unittest import mock

import pytest

from kindi import lightning_chat, lightning_gen, nanbeige_gen, qwen4exp_cli, qwen4exp_gen, server
from kindi.lightning_tokenizer import LightningTokenizer

# --- Qwen4 (0.9.5) -------------------------------------------------------------------------

def test_a_qwen4_file_is_served_as_qwen4_not_flash_next():
    """Qwen4-35B-A3B is a qwen4exp file at 256 experts; Flash-Next has 512.

    The served id is what `kindi serve` reports and what selects the reference rows, so
    taking the architecture alone would publish Qwen4 under Flash-Next's id.
    """
    assert qwen4exp_cli.model_id({"general.architecture": "qwen4exp",
                                  "qwen4exp.expert_count": 512}) == "qwen38-flash-next"
    assert qwen4exp_cli.model_id({"general.architecture": "qwen4exp",
                                  "qwen4exp.expert_count": 256}) == "qwen4-35b-a3b"
    assert qwen4exp_cli.model_id({"general.architecture": "qwen4exp",
                                  "qwen4exp.expert_count": 256,
                                  "general.name": "Qwen4-35B-A3B"}) == "qwen4-35b-a3b"


def test_the_other_members_of_the_card_engine_keep_their_ids():
    assert qwen4exp_cli.model_id({"general.architecture": "qwen35moe",
                                  "general.name": "Ornith-1.5-35B-A3B"}) == "ornith-1.5-35b-a3b"
    assert qwen4exp_cli.model_id({"general.architecture": "qwen35"}) == "qwen38-27b"


def test_the_qwen4_reference_is_tracked_with_its_prompts_and_top2_rows():
    """A missing reference would make `kindi verify` silently fall back to Flash-Next's rows."""
    path = qwen4exp_cli.reference("qwen4-35b-a3b")
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    assert len(rows) == 9
    assert all(r["ids"] and r["gen"] for r in rows)
    assert all(len(g["top"]) in (0, 2) for r in rows for g in r["gen"])


def test_the_qwen4_cpu_variant_has_its_own_width():
    from kindi import fn_cpu
    assert fn_cpu.WIDTH == {"qwen4exp": 2560, "qwen4moe": 2048}
    assert "qwen4moe" in fn_cpu.VARIANT or fn_cpu.VARIANT == "qwen4exp"


def test_the_a3b_library_build_compiles_its_third_source(monkeypatch, tmp_path):
    """The A3B family builds moe_cpu.c + fnmodel.c + xstore.c; the zip must use names, not SOURCES."""
    from kindi import cpu_build, fn_cpu
    calls = []

    sources = {}

    def check_call(cmd, *args, **kwargs):
        calls.append(list(cmd))
        if "-o" in cmd:
            open(cmd[cmd.index("-o") + 1], "wb").close()
        if "-c" in cmd:
            with open(cmd[-1], encoding="utf-8") as f:
                sources[fn_cpu.os.path.basename(cmd[-1])] = f.read()

    monkeypatch.setattr(fn_cpu, "_lib", None)
    monkeypatch.setattr(fn_cpu, "VARIANT", "qwen35moe")
    monkeypatch.setenv("KINDI_CPU_CACHE", str(tmp_path))
    monkeypatch.setattr(cpu_build.subprocess, "check_call", check_call)
    monkeypatch.setattr(fn_cpu.ctypes, "CDLL", lambda path: mock.MagicMock())
    fn_cpu.lib()
    compiled = [c for c in calls if "-c" in c]
    assert len(compiled) == 3
    assert any(fn_cpu.os.path.basename(c[-1]).startswith("xstore") for c in compiled)
    assert any(name.startswith("fnmodel_") and "#define FM_A3B 1" in text
               for name, text in sources.items())


def test_the_qwen4_server_engine_dispatches_through_open_gpu(monkeypatch):
    """The server engine must use qwen35moe_gpu.open_gpu so Qwen4, A3B and dense files all dispatch."""
    import kindi.vramguard as vramguard
    calls = {}

    class FakeModel(object):
        mtp = False

    def open_gpu(path, **kwargs):
        calls["path"] = path
        calls.update(kwargs)
        return FakeModel()

    fake_gpu = types.SimpleNamespace(open_gpu=open_gpu)
    monkeypatch.setitem(sys.modules, "kindi.qwen35moe_gpu", fake_gpu)
    monkeypatch.setattr(vramguard, "check_torch", lambda *args, **kwargs: None)
    cuda = types.SimpleNamespace(
        mem_get_info=lambda device: (64 << 30, 64 << 30),
        get_device_capability=lambda device: (8, 0))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setenv("KINDI_FN_DRAFT", "0")
    monkeypatch.setenv("KINDI_FN_CPUS", "0")
    monkeypatch.setenv("KINDI_MTP", "0")
    monkeypatch.delenv("KINDI_QXG_LMAX", raising=False)
    eng = qwen4exp_gen.Engine("model.gguf", 4096, log=lambda *args: None, lora="adapter")
    assert calls["path"] == "model.gguf"
    assert calls["lora"] == "adapter"
    assert calls["devices"] == [0]
    assert eng.ctx == 4096 and eng.gm.mtp is False



# --- 0.9.6 tool calls and prompt reads -----------------------------------------------------

def test_the_added_tag_scan_runs_after_the_pretokenizer_is_set():
    """The scan calls _plain() while __init__ runs, so the pre-tokenizer must already exist."""
    kv = {"tokenizer.ggml.tokens": ["<tag>", "a", "b", "ab"],
          "tokenizer.ggml.token_type": [1, 1, 1, 1],
          "tokenizer.ggml.merges": ["a b"],
          "tokenizer.ggml.pre": "qwen2"}
    from kindi.tokenizer import pretoken as qwen_pretoken
    tok = LightningTokenizer(kv, added_tags=True)
    assert tok.added == ["<tag>"]
    assert tok.pretoken is qwen_pretoken


def test_nanbeige_tool_values_keep_their_extra_newlines():
    """0.9.5 stripped every newline, so a written file lost its last one."""
    assert nanbeige_gen._value("\nhello\n\n", "string") == "\nhello\n\n"
    assert nanbeige_gen._value("first\n\nsecond", "string") == "first\n\nsecond"


def test_nanbeige_reads_typed_values_as_json_with_outer_space_ignored():
    assert nanbeige_gen._value(' {"a": 1}\n', "object") == {"a": 1}
    assert nanbeige_gen._value("3\n", "integer") == 3
    assert nanbeige_gen._value("not json", "object") == "not json"


def test_a_tool_call_cut_by_the_token_limit_still_returns_when_its_arguments_are_complete():
    """0.9.6: do not echo the raw <tool_call> text when the call itself is complete.

    The reply must be a tool call, not a message containing literal markup the next turn
    sends back to the model.
    """
    done = _drive_tool_call(
        "<tool_call><function=write><parameter=path>a.txt</parameter>"
        "<parameter=content>hello</parameter></function>", limit=True)
    assert done["finish"] == "tool_calls"
    assert done["content"] == ""
    assert json.loads(done["tool_calls"][0]["function"]["arguments"]) == {
        "path": "a.txt", "content": "hello"}


def test_a_tool_call_cut_before_its_required_arguments_returns_no_raw_markup():
    done = _drive_tool_call(
        "<tool_call><function=write><parameter=path>a.txt</parameter>", limit=True)
    assert done["finish"] == "length"
    assert done["content"] == ""
    assert done["tool_calls"] == []


def test_a_file_written_through_a_tool_call_keeps_its_final_newline():
    done = _drive_tool_call(
        "<tool_call><function=write><parameter=path>a.txt</parameter>"
        "<parameter=content>hello\n\n</parameter></function></tool_call>", limit=False)
    assert json.loads(done["tool_calls"][0]["function"]["arguments"])["content"] == "hello\n"


def test_a_prompt_read_out_of_memory_is_retried_once_from_a_clean_state(monkeypatch):
    """0.9.6: drop the kept state, free the cached blocks and read the prompt again."""
    calls = []
    drops = []
    modes = []

    class OOM(Exception):
        pass

    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=OOM))
    monkeypatch.setitem(sys.modules, "torch", fake)
    backend = qwen4exp_gen.FlashNextBackend.__new__(qwen4exp_gen.FlashNextBackend)
    backend.name = "Flash-Next"
    backend.cpu = True
    backend.log = lambda *a: None
    backend.drop_state = lambda: drops.append(1)

    def read(ids, *, joint_checkpoints=True):
        calls.append(list(ids))
        modes.append(joint_checkpoints)
        if len(calls) == 1:
            raise OOM("CUDA out of memory")
        return 7, 0

    backend._read_once = read
    assert backend._read([1, 2, 3]) == (7, 0)
    assert calls == [[1, 2, 3], [1, 2, 3]]
    assert drops == [1]
    assert modes == [True, False]


def test_a_second_prompt_read_out_of_memory_is_a_named_error(monkeypatch):
    calls = []
    drops = []
    modes = []

    class OOM(Exception):
        pass

    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=OOM))
    monkeypatch.setitem(sys.modules, "torch", fake)
    backend = qwen4exp_gen.FlashNextBackend.__new__(qwen4exp_gen.FlashNextBackend)
    backend.name = "Flash-Next"
    backend.cpu = True
    backend.log = lambda *a: None
    backend.drop_state = lambda: drops.append(1)

    def read(ids, *, joint_checkpoints=True):
        calls.append(list(ids))
        modes.append(joint_checkpoints)
        raise OOM("still out of memory")

    backend._read_once = read
    with pytest.raises(RuntimeError, match="lower the context"):
        backend._read([1, 2, 3])
    assert len(calls) == 2 and drops == [1, 1]
    assert modes == [True, False]


def test_flashnext_does_not_stop_on_its_protocol_tags():
    """ggml-org's Qwen4 file marks </think>/<tool_call> as control tokens; they are reply text."""
    class Tok(object):
        eos = 1
        types = [4, 3, 3, 3, 3, 3]
        sid = {tag: i + 2 for i, tag in enumerate(qwen4exp_gen.PROTOCOL_TAGS)}

    stop = qwen4exp_gen._stop_ids(Tok())
    assert stop == {1}


def test_drop_state_releases_the_kept_prompt_snapshot_and_cached_blocks(monkeypatch):
    """The real 0.9.6 recovery path: after an OOM the next request must start from a clean card."""
    events = []

    class Cuda(object):
        @staticmethod
        def device(index):
            events.append(("device", index))
            return contextlib.nullcontext()

        @staticmethod
        def empty_cache():
            events.append(("empty_cache",))

    class Engine(object):
        live = True

        def reset(self):
            events.append(("reset",))

    engine = Engine()
    engine.gm = types.SimpleNamespace(devices=[0, 1])
    backend = object.__new__(qwen4exp_gen.FlashNextBackend)
    backend.cpu = False
    backend.eng = engine
    backend._prompt, backend.snap, backend.cached = [1, 2], [3], [4]
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=Cuda()))
    backend.drop_state()
    assert backend._prompt == [] and backend.snap == [] and backend.cached == []
    assert engine.live is False
    assert events == [("reset",), ("device", 0), ("empty_cache",),
                      ("device", 1), ("empty_cache",)]



# --- the server's error accounting ---------------------------------------------------------

def test_an_engine_error_is_counted_logged_and_drops_the_kept_state(monkeypatch, capsys):
    class Engine(object):
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    class Runner(object):
        def __init__(self):
            self.eng = Engine()
            self.tokens = [1, 2]
            self.ckpt = {0: object()}

    class Backend(object):
        def __init__(self):
            self.drops = 0

        def drop_state(self):
            self.drops += 1

    K = types.SimpleNamespace(stats={"errors": 0}, runner=Runner(), cp=None, nanbeige=Backend())
    monkeypatch.setenv("KINDI_DEVICE", "cpu")
    server._after_engine_error(K, RuntimeError("CUDA out of memory"))
    assert K.stats["errors"] == 1
    assert K.runner.eng.resets == 1            # the half-updated runner state is reset
    assert K.runner.tokens == [] and K.runner.ckpt == {}
    assert K.nanbeige.drops == 1               # the Flash-Next kept prompt state was dropped
    out = capsys.readouterr().out
    assert "engine error (CUDA out of memory)" in out
    assert "RuntimeError: CUDA out of memory" in out


def test_the_error_cleanup_mutates_the_engine_on_the_engine_thread(monkeypatch):
    """A stream error is handled on the pump thread; the reset must run on GPU_THREAD instead."""
    import threading

    seen = []

    class Engine(object):
        def reset(self):
            seen.append(threading.current_thread().name)

    class Runner(object):
        def __init__(self):
            self.eng = Engine()
            self.tokens = [1]
            self.ckpt = {}

    K = types.SimpleNamespace(stats={"errors": 0}, runner=Runner(), cp=None, nanbeige=None)
    monkeypatch.setenv("KINDI_DEVICE", "cpu")
    server._after_engine_error(K, RuntimeError("boom"))
    assert len(seen) == 1 and seen[0].startswith("kindi-gpu")


def test_error_cleanup_runs_before_a_queued_chat_job():
    """Cleanup is PRIO_TURN: an already-queued chat request must not see half-updated engine state."""
    import asyncio
    import threading

    started, release, chat_done = threading.Event(), threading.Event(), threading.Event()
    order = []
    server.SCHED.submit(lambda: (started.set(), release.wait(5)), server.PRIO_CHAT)
    assert started.wait(2)
    server.SCHED.submit(lambda: (order.append("chat"), chat_done.set()), server.PRIO_CHAT)

    class Engine(object):
        def reset(self):
            order.append("cleanup")

    class Runner(object):
        def __init__(self):
            self.eng = Engine()
            self.tokens = [1]
            self.ckpt = {}

    K = types.SimpleNamespace(stats={"errors": 0}, runner=Runner(), cp=None, nanbeige=None)

    async def main():
        task = asyncio.ensure_future(server._after_engine_error_async(K, RuntimeError("boom")))
        await asyncio.sleep(0.01)
        release.set()
        await asyncio.wait_for(task, 5)

    asyncio.run(main())
    assert chat_done.wait(5)
    assert order[:2] == ["cleanup", "chat"]


def test_the_async_error_path_does_not_block_the_event_loop():
    """A slow engine must not freeze every async handler while its error cleanup waits."""
    import asyncio
    import threading

    started, release = threading.Event(), threading.Event()
    server.GPU_THREAD.submit(lambda: (started.set(), release.wait(5)))
    assert started.wait(2)
    resets = []

    class Engine(object):
        def reset(self):
            resets.append(1)

    class Runner(object):
        def __init__(self):
            self.eng = Engine()
            self.tokens = [1]
            self.ckpt = {}

    K = types.SimpleNamespace(stats={"errors": 0}, runner=Runner(), cp=None, nanbeige=None)

    async def main():
        task = asyncio.ensure_future(server._after_engine_error_async(K, RuntimeError("boom")))
        await asyncio.sleep(0.01)       # the loop must get control while GPU_THREAD is still busy
        assert not task.done()
        release.set()
        await asyncio.wait_for(task, 5)

    asyncio.run(main())
    assert resets == [1]


def test_a_non_oom_error_does_not_drop_the_flashnext_state(monkeypatch):
    K = types.SimpleNamespace(stats={"errors": 0}, runner=None, cp=None, nanbeige=types.SimpleNamespace())
    monkeypatch.setenv("KINDI_DEVICE", "cpu")
    server._after_engine_error(K, RuntimeError("a bad packing"))
    assert K.stats["errors"] == 1


def test_a_qwen_prompt_check_does_not_activate_the_adapter(monkeypatch):
    """check_prompt only renders the prompt; copying an adapter to the card there is wasted work."""
    calls = []
    fake = types.SimpleNamespace(
        use_adapter=lambda req: calls.append(req),
        eng=types.SimpleNamespace(draft_on=False, end_drafted=lambda: None, dstats={}),
        _read=lambda *a, **k: None,
        _prompt=[],
    )

    def inner(self, K, req, cancel=None):
        return [1, 2]
        yield  # pragma: no cover - keeps this a generator

    monkeypatch.setattr(qwen4exp_gen.LightningBackend, "generate", inner)
    gen = qwen4exp_gen.FlashNextBackend.generate(fake, None, {"_kindi_check": True})
    with pytest.raises(StopIteration) as stop:
        next(gen)
    assert stop.value.value == [1, 2]
    assert calls == []

    list(qwen4exp_gen.FlashNextBackend.generate(fake, None, {"messages": []}))
    assert calls and calls[-1] == {"messages": []}


def test_the_intel_device_is_treated_as_having_no_cuda_context(monkeypatch):
    """The fork's Arc engine is not CUDA: it must return before the context probe."""
    touched = []

    class Cuda(object):
        class runtime(object):
            @staticmethod
            def deviceSynchronize():
                touched.append("sync")

            @staticmethod
            def memGetInfo():
                touched.append("mem")

    K = types.SimpleNamespace(stats={"errors": 0}, runner=None,
                              cp=types.SimpleNamespace(cuda=Cuda), nanbeige=None)
    monkeypatch.setenv("KINDI_DEVICE", "intel")
    server._after_engine_error(K, RuntimeError("boom"))
    assert touched == []


# --- helpers -------------------------------------------------------------------------------

class _Tok(object):
    vocab = [str(i) for i in range(1000)]

    def encode(self, text, special=True):
        return [1, 2]

    def decode_bytes(self, token):
        return bytes([token]) if token < 256 else b"?"

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class _Engine(object):
    ctx = 4096

    def __init__(self):
        self.pos = 0

    def step(self, token):
        self.pos += 1
        return 0

    def reset(self):
        pass


def _drive_tool_call(text, limit):
    """Run the real Lightning loop over a scripted character stream and return its done item."""
    backend = object.__new__(lightning_gen.LightningBackend)
    backend.name = "test"
    backend.path = ""
    backend.log = lambda *a: None
    backend.tok = _Tok()
    backend.eng = _Engine()
    backend.stop_ids = {999}
    backend.cached = []
    backend.snap = []
    backend._read = lambda ids: (0, 0)
    script = [ord(c) for c in text]
    backend._pick = lambda *a, **k: script.pop(0)

    old_render = lightning_chat.render
    lightning_chat.render = lambda *a, **k: "prompt"
    K = types.SimpleNamespace(
        cfg={"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
             "repeat_penalty": 1.0, "repeat_last_n": 64, "max_tokens": len(script) + 10,
             "repeat_stop": False, "thinking_budget": 0},
        busy={"active": False, "phase": "", "prompt_tokens": 0, "cached": 0,
              "read": 0, "generated": 0, "started": 0.0},
        stats={"requests": 0, "prompt_tokens": 0, "cached_tokens": 0,
               "completion_tokens": 0, "gen_seconds": 0.0})
    req = {"messages": [{"role": "user", "content": "hi"}],
           "max_tokens": len(script) if limit else len(script) + 10,
           "temperature": 0.0, "top_p": 1.0, "top_k": 0, "enable_thinking": False,
           "tools": [{"type": "function", "function": {
               "name": "write", "parameters": {
                   "type": "object",
                   "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                   "required": ["path", "content"]}}}]}
    try:
        items = list(backend.generate(K, req))
    finally:
        lightning_chat.render = old_render
    return next(v for kind, v in items if kind == "done")
