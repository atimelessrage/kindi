"""Unit tests for the per-module coverage floor gate (audit M4).

The gate logic is exercised against synthetic coverage JSON in tmp_path, so
these tests are fast and independent of how much of the suite actually ran.
"""
import json
import pathlib

from tools.check_coverage import check, read_coverage, read_floors

ROOT = pathlib.Path(__file__).resolve().parents[1]
FLOORS_PATH = ROOT / "tests" / "coverage_floors.json"
MEASURED_20261209 = {
    "kindi/intel_engine.py": 79,
    "kindi/intel_gate.py": 84,
    "kindi/backends/llamacpp.py": 82,
    "kindi/jsonbody.py": 80,
    "kindi/request_limits.py": 80,
    "kindi/convert.py": 39,
    "kindi/dory.py": 78,
}


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _coverage(tmp_path, files):
    """A coverage.py JSON report with the given {module: percent}."""
    payload = {"files": {name: {"summary": {"percent_covered": pct}}
                         for name, pct in files.items()}}
    return _write(tmp_path / "coverage.json", payload)


def test_check_passes_when_every_module_is_at_its_floor(tmp_path):
    coverage = read_coverage(_coverage(tmp_path, {"kindi/server.py": 46.0,
                                                  "kindi/cache.py": 56.0}))
    assert check(coverage, {"kindi/server.py": 40, "kindi/cache.py": 50}) == []


def test_check_reports_a_module_below_its_floor(tmp_path):
    coverage = read_coverage(_coverage(tmp_path, {"kindi/server.py": 30.0}))
    problems = check(coverage, {"kindi/server.py": 40})
    assert len(problems) == 1 and "kindi/server.py" in problems[0] and "30.0" in problems[0]


def test_check_reports_a_missing_module(tmp_path):
    # A floored module that the run never imported is a problem, not a silent pass.
    coverage = read_coverage(_coverage(tmp_path, {"kindi/server.py": 99.0}))
    problems = check(coverage, {"kindi/server.py": 40, "kindi/cache.py": 40})
    assert len(problems) == 1 and "kindi/cache.py" in problems[0]


def test_backslash_keys_from_a_windows_run_are_normalized(tmp_path):
    coverage = read_coverage(_coverage(tmp_path, {"kindi\\server.py": 46.0}))
    assert coverage == {"kindi/server.py": 46.0}
    assert check(coverage, {"kindi/server.py": 40}) == []


def test_floors_file_is_well_formed_and_names_real_modules(tmp_path):
    # The shipped floors file: every key must be a module that exists on disk,
    # so a typo or a renamed module fails here instead of silently gating nothing.
    floors = read_floors(FLOORS_PATH)
    assert floors, "the floors file must not be empty"
    root = ROOT
    for module, floor in floors.items():
        assert 0 < floor <= 100, module
        assert (root / module).is_file(), "floored module does not exist: %s" % module
        assert module.startswith("kindi/"), module


def test_floors_cover_the_deferred_session_dsv41_and_qwen4exp_modules():
    """SU-1: these modules have focused CPU tests but were left out of the floor ratchet."""
    floors = set(read_floors(FLOORS_PATH))
    required = {
        "kindi/sessions.py",
        "kindi/dsv41_server.py",
        "kindi/qwen4exp_arc.py",
        "kindi/qwen4exp_cli.py",
        "kindi/qwen4exp_gen.py",
        "kindi/qwen4exp_meta.py",
        "kindi/qwen4exp_quant.py",
    }
    assert required <= floors, "missing coverage floors: %s" % sorted(required - floors)


def test_the_20261209_cpu_reachable_modules_are_floored():
    """The test-gap audit named seven modules with tests but no floor; all seven are measured."""
    floors = set(read_floors(FLOORS_PATH))
    required = set(MEASURED_20261209)
    assert required <= floors, "missing coverage floors: %s" % sorted(required - floors)


def test_the_deferred_floors_cannot_be_lowered_below_their_measured_values():
    """A later edit may raise a floor after a measured run; it may not weaken this ratchet."""
    floors = read_floors(FLOORS_PATH)
    measured_minimums = {
        "kindi/sessions.py": 78,
        "kindi/dsv41_server.py": 34,
        "kindi/qwen4exp_arc.py": 78,
        "kindi/qwen4exp_cli.py": 7,
        "kindi/qwen4exp_gen.py": 11,
        "kindi/qwen4exp_meta.py": 78,
        "kindi/qwen4exp_quant.py": 47,
    }
    lowered = {module: (floors.get(module), floor) for module, floor in measured_minimums.items()
               if floors.get(module, 0) < floor}
    assert not lowered, "floors below their measured values: %s" % lowered


def test_the_20261209_floors_cannot_be_lowered_below_their_measured_values():
    """The 2026-12-09 full run measured these percentages; the floor is the 10-point margin."""
    floors = read_floors(FLOORS_PATH)
    measured_minimums = MEASURED_20261209
    lowered = {module: (floors.get(module), floor) for module, floor in measured_minimums.items()
               if floors.get(module, 0) < floor}
    assert not lowered, "floors below their measured values: %s" % lowered

