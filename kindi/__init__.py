"""Kindi - custom CUDA inference for ternary and Gemma 4 language models.
Named after Abu Yusuf al-Kindi (c. 801-873), whose work on frequency analysis is the root of statistical
language modelling.
"""
import os

VERSION = "0.9.6-fork"


def _distribution_version(version):
    """The PEP 440 form of the display version: 0.9.6-fork -> 0.9.6+fork.

    The fork suffix is part of the product identity and stays in VERSION/`kindi --version`;
    PEP 440 local-version syntax is what package metadata requires. Keeping the conversion
    here means the installer, CLI and wheel cannot drift to different numbers.
    """
    head, separator, suffix = str(version).partition("-")
    return head + ("+" + suffix.replace("-", ".") if separator else "")


PACKAGE_VERSION = _distribution_version(VERSION)


def _commit():
    """the source commit (12 hex digits) or None: kindi/COMMIT, which git archive fills in (export-subst), else git"""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(here, "COMMIT"), encoding="utf-8") as f:
            c = f.read().strip()
        if c and not c.startswith("$"):
            return c[:12]
    except OSError:
        pass
    try:
        # imported here: the COMMIT file above is the normal path, and `subprocess` was 46% of this
        # module's import time for every CLI call and every test session (2026-11-29 audit).
        import subprocess

        # only Kindi's own checkout: a copy of the source inside another repository (a home folder in git, for
        # example) must not report that repository's commit
        r = subprocess.run(["git", "-C", here, "rev-parse", "--show-toplevel", "HEAD"], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, universal_newlines=True, timeout=5)
        lines = r.stdout.split()
        if len(lines) == 2 and os.path.realpath(lines[0]) == os.path.realpath(os.path.dirname(here)):
            return lines[1][:12]
        return None
    except (OSError, subprocess.SubprocessError):
        return None
COMMIT = _commit()
# Runtime/display identity: packs, /health and `kindi --version` report this, and it may
# carry the source commit. `PACKAGE_VERSION` above is the separate PEP 440 form for wheels.
__version__ = VERSION + ("+" + COMMIT[:7] if COMMIT and "-" in VERSION else "")
MODEL_ID = "bonsai2-2b"
