# SPDX-License-Identifier: AGPL-3.0-only
"""The installer must verify the release source archive before extracting it.

The source-fetch block is extracted from install.sh and run with fake curl, sha256sum and tar
commands. This proves the order (download, hash, extract) and the mismatch path without needing
a network, Docker or a model pack.
"""
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = Path(os.environ.get("KINDI_INSTALLER", ROOT / "install.sh"))
MARK_BEGIN = "# source-archive: begin"
MARK_END = "# source-archive: end"


def installer_text():
    return INSTALLER.read_text(encoding="utf-8").replace("\r\n", "\n")


def source_block():
    text = installer_text()
    start = text.index(MARK_BEGIN)
    end = text.index(MARK_END, start) + len(MARK_END)
    return text[start:end]


def installer_function(name):
    """One shell function from install.sh, from `name() {` to its closing `}` in column 0."""
    text = installer_text()
    start = text.index("%s() {" % name)
    end = text.index("\n}\n", start) + 3
    return text[start:end]


def run_block(fake_hash):
    bash = shutil.which("bash")
    if bash is None:
        return None
    d = tempfile.mkdtemp(prefix="kindi-source-")
    try:
        marker = Path(d) / "tar-called"
        script = """#!/usr/bin/env bash
set -euo pipefail
exec 3>&1
DRY=0
SOURCE=""
SOURCE_URL="https://example.invalid/kindi-v0.5.0.tar.gz"
SOURCE_SHA256="{expected}"
KINDI_SOURCE_SHA256=""
tarball="$SOURCE_URL"
DIR={dir}
DOCKERFILE="docker/Dockerfile"
SRC="$DIR/src"
TAR_MARKER={marker}
export TAR_MARKER
curl() {{ printf 'archive' > "$4"; }}
sha256sum() {{ printf '%s  %s\\n' "$FAKE_HASH" "$1"; }}
tar() {{ : > "$TAR_MARKER"; }}
run() {{ "$@"; }}
die() {{ echo "STOP: $*" >&2; exit 1; }}
{helpers}
{block}
""".format(expected="a" * 64, dir=shlex.quote(d), marker=shlex.quote(str(marker)),
           helpers=installer_function("src_do") + installer_function("src_fetch"),
           block=source_block())
        path = Path(d) / "case.sh"
        path.write_text(script, encoding="utf-8", newline="\n")
        env = dict(os.environ, FAKE_HASH=fake_hash)
        proc = subprocess.run([bash, str(path)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=60)
        return (proc.returncode, proc.stdout.decode("utf-8", "replace"),
                proc.stderr.decode("utf-8", "replace"), marker.exists(),
                (Path(d) / "src.tar.gz.part").exists())
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_source_archive_has_a_pinned_release_sha256():
    text = installer_text()
    match = re.search(r'^SOURCE_SHA256="([0-9a-f]{64})"$', text, re.MULTILINE)
    assert match, "install.sh has no pinned 64-hex SOURCE_SHA256"
    assert match.group(1) != "0" * 64, "install.sh still has the build placeholder source hash"
    version = re.search(r'^KINDI_VERSION="([^"]+)"', text, re.MULTILINE).group(1)
    assert version.endswith("-fork"), "the fork installer must not claim an official version"
    assert ('SOURCE_URL="https://github.com/atimelessrage/kindi/releases/download/'
            'v${KINDI_VERSION}/kindi-${KINDI_VERSION}.tar.gz"') in text


def test_source_block_never_pipes_curl_into_tar():
    """Both the image build and the --place path load the archive through src_fetch, which
    downloads to a file, hashes it and only then extracts. `src_dir` used to pipe curl into tar,
    and the plan path runs before the image build, so the unchecked copy won."""
    block = source_block()
    fetch = installer_function("src_fetch")
    assert 'src_fetch "$tarball" "$SRC" "$DRY"' in block
    assert "| tar" not in block and "| tar" not in fetch
    assert 'curl -fsSL "$tarball" -o "$part"' in fetch
    assert 'sha256sum "$part"' in fetch
    assert 'tar -xzf "$part"' in fetch
    assert fetch.index('sha256sum "$part"') < fetch.index('tar -xzf "$part"')
    plan = installer_function("src_dir")
    assert 'src_fetch "${SOURCE:-$SOURCE_URL}" "$SRC" 0' in plan
    assert "| tar" not in plan


def test_the_bridge_copy_does_not_quote_a_path_into_sh_c():
    """A source folder whose name holds a single quote broke `sh -c "cd '$src' ..."`."""
    text = installer_text()
    assert 'run copy_tree "$src" "$BRIDGE_HOME/src"' in text
    assert "sh -c \"cd '$src'" not in text


def test_port_probe_does_not_require_ss():
    """The installer may run on a minimal host without iproute2; it must still avoid stealing a port."""
    text = installer_text()
    start = text.index("port_free() {")
    end = text.index("\n}", start) + 2
    block = text[start:end]
    assert "command -v ss" in block
    assert "/dev/tcp/127.0.0.1/$p" in block
    assert "treating it as free" in block


def test_verify_speed_parse_has_a_fallback():
    """An older verify log may omit the speed line; pipefail must not kill the installer there."""
    text = installer_text()
    assert "grep -o '[0-9.]* tokens/s over the run' \"$VERIFY_OUT\" | awk '{print $1}' || true" in text
    assert '[ -n "$sp" ] || sp="?"' in text


def test_matching_source_archive_is_extracted():
    got = run_block("a" * 64)
    if got is None:
        return
    code, _out, err, tar_called, part_left = got
    assert code == 0, err
    assert tar_called
    assert not part_left


def run_src_dir(fake_hash):
    """Call src_dir (the --place path) with fake curl/sha256sum/tar: it must verify before extract."""
    bash = shutil.which("bash")
    if bash is None:
        return None
    d = tempfile.mkdtemp(prefix="kindi-srcdir-")
    try:
        marker = Path(d) / "tar-called"
        script = """#!/usr/bin/env bash
set -euo pipefail
exec 3>&1
DRY=0
SOURCE=""
SOURCE_URL="https://example.invalid/kindi-v0.5.0.tar.gz"
SOURCE_SHA256="{expected}"
KINDI_SOURCE_SHA256=""
KINDI_VERSION="0.5.0-fork"
DIR={dir}
TAR_MARKER={marker}
export TAR_MARKER
curl() {{ printf 'archive' > "$4"; }}
sha256sum() {{ printf '%s  %s\\n' "$FAKE_HASH" "$1"; }}
tar() {{ : > "$TAR_MARKER"; }}
run() {{ "$@"; }}
die() {{ echo "STOP: $*" >&2; exit 1; }}
{helpers}
src_dir
echo "SRC=$SRC"
""".format(expected="a" * 64, dir=shlex.quote(d), marker=shlex.quote(str(marker)),
           helpers=(installer_function("src_do") + installer_function("src_fetch")
                    + installer_function("src_dir")))
        path = Path(d) / "case.sh"
        path.write_text(script, encoding="utf-8", newline="\n")
        proc = subprocess.run([bash, str(path)], env=dict(os.environ, FAKE_HASH=fake_hash),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        return (proc.returncode, proc.stdout.decode("utf-8", "replace"),
                proc.stderr.decode("utf-8", "replace"), marker.exists(),
                (Path(d) / "src-0.5.0-fork.tar.gz.part").exists())
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_the_plan_path_extracts_a_matching_archive():
    got = run_src_dir("a" * 64)
    if got is None:
        return
    code, out, err, tar_called, part_left = got
    assert code == 0, err
    assert tar_called and not part_left
    assert "SRC=" in out and "src-0.5.0-fork" in out


def test_the_plan_path_does_not_extract_a_mismatched_archive():
    got = run_src_dir("b" * 64)
    if got is None:
        return
    code, _out, err, tar_called, part_left = got
    assert code != 0
    assert "STOP:" in err and "source archive sha256" in err
    assert not tar_called
    assert not part_left


def test_source_archive_mismatch_is_not_extracted():
    got = run_block("b" * 64)
    if got is None:
        return
    code, _out, err, tar_called, part_left = got
    assert code != 0
    assert "STOP:" in err and "source archive sha256" in err
    assert not tar_called
    assert not part_left
def run_local_archive(fake_hash, pin):
    """src_fetch on a local archive (a --source tarball already on disk): hash it, then extract.

    The URL path is covered below; this branch is the one a `--source` tarball takes, and a wrong pin
    must leave it unextracted. curl exits 9 if the local path ever downloads instead."""
    bash = shutil.which("bash")
    if bash is None:
        return None
    d = tempfile.mkdtemp(prefix="kindi-local-")
    try:
        marker = Path(d) / "tar-called"
        script = """#!/usr/bin/env bash
set -euo pipefail
exec 3>&1
DRY=0
SOURCE_URL="https://example.invalid/kindi-v0.5.0.tar.gz"
SOURCE_SHA256="{expected}"
KINDI_SOURCE_SHA256="{pin}"
DIR={dir}
TAR_MARKER={marker}
export TAR_MARKER
printf 'archive' > "$DIR/local.tar.gz"
curl() {{ echo "curl must not run for a local archive" >&2; exit 9; }}
sha256sum() {{ printf '%s  %s\n' "$FAKE_HASH" "$1"; }}
tar() {{ : > "$TAR_MARKER"; }}
run() {{ "$@"; }}
die() {{ echo "STOP: $*" >&2; exit 1; }}
{helpers}
src_fetch "$DIR/local.tar.gz" "$DIR/out" 0
""".format(expected="a" * 64, pin=pin, dir=shlex.quote(d), marker=shlex.quote(str(marker)),
           helpers=installer_function("src_do") + installer_function("src_fetch"))
        path = Path(d) / "case.sh"
        path.write_text(script, encoding="utf-8", newline="\n")
        proc = subprocess.run([bash, str(path)], env=dict(os.environ, FAKE_HASH=fake_hash),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        return (proc.returncode, proc.stdout.decode("utf-8", "replace"),
                proc.stderr.decode("utf-8", "replace"), marker.exists())
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_a_local_archive_is_not_extracted_before_its_pin_matches():
    got = run_local_archive("b" * 64, "a" * 64)
    if got is None:
        return
    code, _out, err, tar_called = got
    assert code != 0, "a local archive with the wrong sha256 was accepted"
    assert "STOP:" in err and "sha256" in err
    assert not tar_called, "the archive was extracted before the pin was checked"


def test_a_local_archive_with_a_matching_pin_is_extracted_without_a_download():
    got = run_local_archive("a" * 64, "a" * 64)
    if got is None:
        return
    code, _out, err, tar_called = got
    assert code == 0, err
    assert tar_called
    assert "curl must not run" not in err
