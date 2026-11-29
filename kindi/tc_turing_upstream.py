# SPDX-License-Identifier: AGPL-3.0-only
"""Turing (sm_75) int8 tensor cores, upstream Kindi 0.8.0's build (PR #75, atimelessrage).

This is the other answer to the same problem as `kindi/tc_turing.py`: instead of a sibling
`tc_turing.cu`/`tca_turing.cu` pair, upstream compiles the *same* `tc.cu`/`tca.cu` with `KINDI_TURING`
defined, so every m16n8k32 int8 product becomes four m8n8k16 and the fp16 attention product two
m16n8k8. Both paths are off by default (`KINDI_TC_TURING=1` only); `KINDI_TURING_BACKEND=upstream`
selects this one (`kindi/alternatives.py`), and `kindi/spec.py` reads the declarations below so one
builder serves both.

Provenance: copied from `v0.8.0:kindi/tc_turing.py` (9 commits, merged at `8160225`) with only the
declarations `SpecKernels` reads added (`TURING`, `B2`, `TC_SOURCE`, `TCA_SOURCE`, `TC_PREFIX`,
`TCA_PREFIX`, `NAMES`) and the module docstring adapted. The kernel text is untouched; `tc.cu` and
`tca.cu` carry the `#ifdef KINDI_TURING` branches from the same release.

Its own measurements stay upstream's and stay scoped to that card: RTX 2070 SUPER, ctx 8448, write
2B 179.1 -> 333.7 tok/s at 2000 tokens (llama.cpp 345.9/336.9/314.9), 9B 76.3 -> 117.6, 2B verify
1/4 prompts differ (HP bug open), 4B `KeyError 'output.weight'` open. Nothing here was re-measured:
this host has no sm_75 card, so the module is selectable but unverified here.
"""
import os

import cupy as cp

from . import tc as _tc

NAMES = _tc.NAMES                 # the base kernels; KINDI_TURING changes their bodies, not their names
B2 = True                         # tc.cu's b2 layout is in this build (kindi/tc_turing.cu has none)
TURING = True
TC_SOURCE = "tc.cu"
TCA_SOURCE = "tca.cu"
TC_PREFIX = "#define KINDI_TURING 1\n"
TCA_PREFIX = "#define KINDI_TURING 1\n"

_TENSOR = ("RTX 20", "TITAN RTX", "QUADRO RTX", "TESLA T4", " T4 ", "CMP 40HX")


def tensor_cores(name):
    """True for an sm_75 device name of a TU10x part (one with int8 tensor cores)"""
    if isinstance(name, bytes):
        name = name.decode("ascii", "replace")
    return any(s in " " + name.upper().replace("-", " ") + " " for s in _TENSOR)


def forced():
    """KINDI_TC_TURING=force: the Turing build on any card from sm_75 up (arithmetic checks on a newer card)"""
    return os.environ.get("KINDI_TC_TURING", "0") == "force"


def supported(card=None):
    """KINDI_TC_TURING=1 and a TU10x card, or KINDI_TC_TURING=force and any NVIDIA card from sm_75 up"""
    v = os.environ.get("KINDI_TC_TURING", "0")
    if v not in ("1", "force") or cp.cuda.runtime.is_hip:
        return False
    p = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id if card is None else card)
    if v == "force":
        return (p["major"], p["minor"]) >= (7, 5)
    return (p["major"], p["minor"]) == (7, 5) and tensor_cores(p["name"])


def source(src):
    """the module source with the Turing build switched on"""
    return TC_PREFIX + src


def load_module(src):
    """compile for compute_75 with tc.py's loader: the PTX header says ISA 7.1 (m8n8k16 needs 6.5; a newer NVRTC
    writes a version the card's driver may not know) and .target sm_75; the driver builds it for the card"""
    return _tc._patched_module(src, "sm_75")
