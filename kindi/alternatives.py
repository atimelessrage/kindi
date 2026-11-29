# SPDX-License-Identifier: AGPL-3.0-only
"""The 0.8.0 merge's A/B decisions in one place: what the alternatives are, how to select one, and
which implementation is selected when nothing says otherwise.

The merge plan (`docs/development/MERGE-PLAN-v0.8.0.md`) keeps both lines where they solved the same
problem differently. A decision is only "best of both" if the other side can still be run and
measured, so each one here names its environment variable, the options that exist in this tree, the
default, the code that consumes it, and what has actually been measured (if anything). Defaults are
the fork's implementation; selecting the other option is what a bench window is for, never the
shipped behaviour.

`choose()` validates like the rest of the CLI: an unknown value exits with the variable and the
allowed options instead of silently falling back.

    KINDI_TURING_BACKEND=upstream   # upstream 0.8.0's tc.cu/tca.cu + KINDI_TURING build, not the fork's .cu
    KINDI_ADMISSION=upstream        # upstream 0.8.0's ASGI Admission in front of the same app
"""
import os

DECISIONS = {
    "turing": {
        "env": "KINDI_TURING_BACKEND",
        "options": ("ours", "upstream"),
        "default": "ours",
        "what": "the Turing tensor-core build: the fork's tc_turing.cu/tca_turing.cu, or upstream "
                "0.8.0's tc.cu/tca.cu compiled with KINDI_TURING for compute_75",
        "where": "kindi/spec.py (_turing_module, SpecKernels)",
        "measured": "not runnable here (no sm_75 device); CPU contract tests only",
    },
    "admission": {
        "env": "KINDI_ADMISSION",
        "options": ("gate", "upstream"),
        "default": "gate",
        "what": "the admission layer: the fork's Gate/RateLimiter/body cap inside the endpoints, or "
                "upstream 0.8.0's admission.Admission ASGI middleware wrapped around the same app",
        "where": "kindi/server.py (create_app)",
        "measured": "decision parity on a request matrix: tools/alternatives_ab.py",
    },
}


def choose(name):
    """The selected implementation for decision ``name``, validated against its options."""
    d = DECISIONS[name]
    value = str(os.environ.get(d["env"]) or d["default"]).strip().lower()  # literal: config_reference scans it
    if value not in d["options"]:
        raise SystemExit("kindi: %s must be one of %s (got %r)"
                         % (d["env"], ", ".join(d["options"]), value))
    return value


def describe():
    """One row per decision, for docs/tools: (name, env, options, default, selected)."""
    return [(name, d["env"], d["options"], d["default"], choose(name))
            for name, d in DECISIONS.items()]
