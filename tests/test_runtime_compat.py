"""REQ-0033: the documented Python 3.10 runtime pins get a behavioral CI lane.

The normal CPU suite deliberately uses the modern FastAPI/Pydantic stack. This
contract keeps a separate, CPU-only job on the documented runtime pins so a
server-boundary regression cannot pass on only one dependency major.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "requirements-runtime.txt"
COMPAT = ROOT / "tests" / "requirements-runtime-server.txt"


def _pins(path):
    pins = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip()] = version.split(";", 1)[0].strip()
    return pins


def _job_block(ci, name):
    lines = ci.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == name + ":")
    block = []
    for line in lines[start + 1:]:
        if line.startswith("  ") and not line.startswith("    ") and line.strip():
            break
        block.append(line)
    return "\n".join(block)


def test_the_runtime_server_pins_match_the_documented_runtime_versions():
    compat = _pins(COMPAT)
    runtime = _pins(RUNTIME)
    for name in ("fastapi", "pydantic", "uvicorn", "jinja2", "numpy"):
        assert compat[name] == runtime[name]
    assert "cupy-cuda102" not in compat
    assert "fastrlock" not in compat
    assert compat["requests"], "Starlette 0.19 TestClient needs requests"
    assert compat["anyio"] == "3.7.1", "Starlette 0.19 needs the pre-4 anyio portal"
    assert compat["pytest"], "the runtime lane needs a test runner"


def test_the_runtime_compat_job_installs_the_pins_before_it_runs_tests():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = _job_block(ci, "runtime-compat")
    assert 'python-version: "3.10"' in job
    assert "requirements-runtime-server.txt" in job
    assert "tests/requirements-test.txt" not in job
    assert "python -m pip install" in job
    assert "python -m pip check" in job
    assert "python -m pytest" in job
    install = job.index("python -m pip install")
    check = job.index("python -m pip check")
    tests = job.index("python -m pytest")
    assert install < check < tests


def test_the_runtime_compat_job_exercises_the_server_boundary():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = _job_block(ci, "runtime-compat")
    for test_file in ("tests/test_runtime_server_compat.py", "tests/test_server_sessions.py"):
        assert test_file in job, test_file
    assert "runs-on: ubuntu-latest" in job


def test_the_runtime_compat_job_does_not_install_the_gpu_runtime():
    """The subset is CPU-only; a separate install step must not silently add the GPU half."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = _job_block(ci, "runtime-compat")
    executable = "\n".join(line for line in job.splitlines()
                           if not line.strip().startswith("#"))
    assert "requirements-runtime.txt" not in executable
    assert "cupy" not in executable.lower()
    assert "cuda" not in executable.lower()


def test_the_compat_install_is_deliberately_cpu_only():
    """CuPy is the runtime file's GPU half; this lane only imports the HTTP stack."""
    pins = _pins(COMPAT)
    assert not any("cupy" in name.lower() or "cuda" in name.lower() for name in pins)
