import multiprocessing
import sys
import threading
from pathlib import Path

import pytest

from kindi import cpu_build

sys.path.insert(0, str(Path(__file__).parent))


def test_two_cold_builders_use_private_directories_and_publish_one_library(monkeypatch, tmp_path):
    calls = []
    lock = threading.Lock()

    def fake_check(cmd):
        with lock:
            calls.append(list(cmd))
        target = Path(cmd[cmd.index("-o") + 1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"complete library")

    monkeypatch.setattr(cpu_build.subprocess, "check_call", fake_check)
    barrier = threading.Barrier(2)
    results, errors = [], []

    def build():
        try:
            barrier.wait()
            results.append(cpu_build.build_shared(
                str(tmp_path), "tag1", "demo", ["a.c"], ["int a;"],
                ["-O3", "-pthread"], ["-pthread"], ["-lm"]))
        except BaseException as exc:                 # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=build) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not errors
    final = tmp_path / "demo_tag1.so"
    assert final.read_bytes() == b"complete library"
    assert results and all(path == str(final) for path in results)
    # Both builders compiled in their own directory, so neither saw a partial object or
    # overwrote the other's source. Only the published library remains in the cache.
    assert len(calls) == 4                          # two compiles, two links
    links = [cmd for cmd in calls if "-shared" in cmd]
    assert len({str(Path(cmd[cmd.index("-o") + 1]).parent) for cmd in links}) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["demo_tag1.so"]


def test_a_failed_build_leaves_no_partial_inputs(monkeypatch, tmp_path):
    def fail(cmd):
        raise RuntimeError("compiler failed")

    monkeypatch.setattr(cpu_build.subprocess, "check_call", fail)
    with pytest.raises(RuntimeError, match="compiler failed"):
        cpu_build.build_shared(str(tmp_path), "tag2", "demo", ["a.c"], ["int a;"],
                               ["-O3"], [], [])
    assert list(tmp_path.iterdir()) == []


def _cross_process_build(cache):
    """A spawn child: fake gcc, then the real unique-directory/atomic-publish path."""
    import kindi.cpu_build as cb

    def fake_check(cmd):
        target = Path(cmd[cmd.index("-o") + 1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"complete library")

    cb.subprocess.check_call = fake_check
    cb.build_shared(cache, "tagp", "demo", ["a.c"], ["int a;"], ["-O3"], [], [])


def test_two_processes_cold_starting_publish_one_complete_library(tmp_path):
    """Threads share the interpreter; the report's race is between two servers, so use two processes."""
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=_cross_process_build, args=(str(tmp_path),)) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(30)
    assert [worker.exitcode for worker in workers] == [0, 0]
    assert (tmp_path / "demo_tagp.so").read_bytes() == b"complete library"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["demo_tagp.so"]
