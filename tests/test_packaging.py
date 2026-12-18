"""REQ-0032: the source tree is installable metadata, not just a checkout.

The display version deliberately carries the fork suffix (`1.1.4-fork`), which is
not a valid PEP 440 version. The distribution version is derived from it in one
place, so `pip install -e .` and the repository cannot drift apart.
"""
import importlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10 test floor
    import tomli as tomllib

import pytest
from hypothesis import given
from hypothesis import strategies as st
from packaging.version import Version

from kindi import COMMIT, PACKAGE_VERSION, VERSION, __version__, _distribution_version

ROOT = Path(__file__).resolve().parents[1]


def _pyproject():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_the_distribution_version_is_valid_pep440_and_comes_from_the_display_version():
    assert PACKAGE_VERSION == "1.1.4+fork"
    assert Version(PACKAGE_VERSION)
    assert VERSION == "1.1.4-fork"


@pytest.mark.parametrize("display, expected", [
    ("1.1.4-fork", "1.1.4+fork"),
    ("1.1.1", "1.1.1"),
    ("1.2.3-rc.1", "1.2.3+rc.1"),
    ("10.20.30-fork.2", "10.20.30+fork.2"),
])
def test_the_pep440_conversion_is_local_only_and_keeps_the_display_identity(display, expected):
    assert _distribution_version(display) == expected
    assert Version(expected)
    if "-" not in display:
        assert _distribution_version(display) == display


@given(
    base=st.from_regex(
        r"(?:0|[1-9][0-9]{0,2})\.(?:0|[1-9][0-9]{0,2})\.(?:0|[1-9][0-9]{0,2})",
        fullmatch=True,
    ),
    suffix=st.from_regex(r"[a-z]{1,8}(?:\.(?:0|[1-9][0-9]{0,2}))?", fullmatch=True),
)
def test_property_the_pep440_conversion_is_the_display_base_plus_a_local_suffix(base, suffix):
    display = base + "-" + suffix
    package = _distribution_version(display)
    parsed = Version(package)
    assert package == base + "+" + suffix
    assert parsed.public == base
    assert parsed.local == suffix


def test_the_runtime_version_keeps_the_display_identity():
    """Packs and /health report this identity; only PACKAGE_VERSION is distribution metadata."""
    expected = VERSION
    if COMMIT and "-" in VERSION:
        expected += "+" + COMMIT[:7]
    assert __version__ == expected


def test_pyproject_declares_the_package_identity_and_build_backend():
    data = _pyproject()
    assert data["build-system"]["build-backend"] == "setuptools.build_meta"
    assert any(requirement.startswith("setuptools>=") for requirement in
               data["build-system"]["requires"])
    project = data["project"]
    assert project["name"] == "kindi"
    assert project["requires-python"] == ">=3.10"
    assert project["license"] == "AGPL-3.0-only"
    assert project["readme"] == "README.md"


def test_the_version_is_single_sourced_from_the_package():
    project = _pyproject()["project"]
    assert "version" not in project, "a static version would drift from kindi.VERSION"
    assert project["dynamic"] == ["version"]
    dynamic = _pyproject()["tool"]["setuptools"]["dynamic"]["version"]
    assert dynamic["attr"] == "kindi.PACKAGE_VERSION"


def test_only_the_kindi_package_is_discovered():
    finder = _pyproject()["tool"]["setuptools"]["packages"]["find"]
    assert finder["include"] == ["kindi*"]
    assert finder.get("exclude") in (None, [])


def test_the_console_script_points_at_the_existing_cli_main():
    scripts = _pyproject()["project"]["scripts"]
    assert scripts["kindi"] == "kindi.__main__:main"
    from kindi.__main__ import main
    assert callable(main)


def test_kernel_sources_and_bundled_references_ship_with_the_package():
    all_data = _pyproject()["tool"]["setuptools"]["package-data"]
    package_data = all_data["kindi"]
    for pattern in ("*.c", "*.cu", "*.cuh", "*.h", "*.json", "*.jsonl", "COMMIT"):
        assert pattern in package_data, "an installed Kindi would miss %s" % pattern
    assert "*.cl" in all_data["kindi.arc"], "an installed Kindi would miss the Arc kernels"
    for pattern in ("*.spv", "*.comp", "*.glsl"):
        assert pattern in all_data["kindi.vk.shaders"], "an installed Kindi would miss Vulkan shaders"


def test_a_built_wheel_carries_the_declared_artifact_contract(tmp_path):
    """Build from a copied source tree so a package-data or entry-point regression is caught."""
    source = tmp_path / "source"
    source.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE", "NOTICE"):
        shutil.copy2(ROOT / name, source / name)
    shutil.copytree(
        ROOT / "kindi", source / "kindi",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    wheel_dir = tmp_path / "wheel"
    wheel_dir.mkdir()
    script = "from setuptools import build_meta; print(build_meta.build_wheel(%r))" % str(wheel_dir)
    proc = subprocess.run(
        [sys.executable, "-c", script], cwd=str(source),
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    wheels = list(wheel_dir.glob("*.whl"))
    assert [wheel.name for wheel in wheels] == ["kindi-1.1.4+fork-py3-none-any.whl"]
    with zipfile.ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())
        for required in ("kindi/__init__.py", "kindi/__main__.py", "kindi/kcpu.c",
                         "kindi/kindi.cu", "kindi/families.json", "kindi/reference.json",
                         "kindi/reference-qwen4-35b-a3b.jsonl", "kindi/COMMIT",
                         "kindi/arc/attn.cl", "kindi/vk/shaders/ptq_gemv.spv"):
            assert required in names, required
        metadata = archive.read(next(name for name in names if name.endswith("METADATA"))).decode()
        assert "Version: 1.1.4+fork" in metadata
        assert "Requires-Python: >=3.10" in metadata
        assert 'Requires-Dist: jinja2<4,>=3.0; extra == "server"' in metadata
        entry_points = archive.read(
            next(name for name in names if name.endswith("entry_points.txt"))
        ).decode()
        assert "kindi = kindi.__main__:main" in entry_points

    venv = tmp_path / "venv"
    created = subprocess.run(
        [sys.executable, "-m", "venv", "--system-site-packages", str(venv)],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert created.returncode == 0, created.stderr
    bindir = "Scripts" if os.name == "nt" else "bin"
    python = venv / bindir / ("python.exe" if os.name == "nt" else "python")
    installed = subprocess.run(
        [str(python), "-m", "pip", "install", "--no-deps", "--no-build-isolation",
         "-e", str(source)],
        cwd=str(tmp_path), capture_output=True, text=True, timeout=180, check=False,
    )
    assert installed.returncode == 0, installed.stderr
    imported = subprocess.run(
        [str(python), "-c", "import kindi; print(kindi.__file__)"],
        cwd=str(tmp_path), capture_output=True, text=True, timeout=60, check=False,
    )
    assert imported.returncode == 0, imported.stderr
    assert str(source / "kindi") in imported.stdout
    console = venv / bindir / ("kindi.exe" if os.name == "nt" else "kindi")
    assert console.is_file(), console
    version = subprocess.run(
        [str(console), "--version"], cwd=str(tmp_path),
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert version.returncode == 0, version.stderr
    assert version.stdout.strip() == "kindi 1.1.4-fork"


def test_the_runtime_dependency_set_does_not_force_a_cuda_stack():
    project = _pyproject()["project"]
    assert project["dependencies"] == ["numpy>=1.19,<3"]
    server = project["optional-dependencies"]["server"]
    assert any(dependency.startswith("fastapi") for dependency in server)
    assert any(dependency.startswith("uvicorn") for dependency in server)
    assert not any("cupy" in dependency for dependency in project["dependencies"] + server)


def test_the_server_extra_declares_the_chat_renderers_jinja2_dependency():
    server = _pyproject()["project"]["optional-dependencies"]["server"]
    assert any(dependency.startswith("jinja2") for dependency in server)
    for module in ("kindi.gemma4_chat", "kindi.inkling2_chat", "kindi.lightning_chat"):
        importlib.import_module(module)
