# SPDX-License-Identifier: AGPL-3.0-only
"""Property harness for the Arc saved-cache identity (REQ-0020 M4).

A saved opening or turn is keyed by tokens, so the engine fingerprint is the
only thing separating two packs that share a state directory.  The independent
model below says when two manifests describe a different pack; the property
requires every such pair to produce a different Arc fingerprint.
"""
import json
import tempfile

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from kindi import intel_engine

MANIFEST = st.fixed_dictionaries({
    "model": st.sampled_from(["", "Bonsai 2.5 27B", "Ternary-Bonsai-2-5B", "other"]),
    "dimensions": st.fixed_dictionaries({
        "width": st.sampled_from([None, 0, 2048, 5120]),
        "layers": st.sampled_from([None, 0, 24, 64]),
    }),
    "source_format": st.sampled_from([None, "", "PTQ1_0", "Q2_0"]),
    "source_sha256": st.sampled_from([None, "", "a" * 64, "b" * 64]),
    "trit_pack": st.sampled_from([None, 0, 4, 5]),
})


class _Step(object):
    """The shape ArcEngine reads before it can fingerprint a pack."""

    def __init__(self, manifest):
        self.ctx, self.vocab, self.NL = 8, 4, 4
        self.attn_layers = []
        self.NV, self.HK, self.CC, self.D, self.W = 1, 1, 3, 4, 4
        self.kv, self.use_gates, self.use_delta, self.use_attn = "f16", True, True, False
        self.manifest = manifest
        self.report = {}
        self.M = {il: np.zeros((1, 1, 1), dtype=np.float32) for il in range(self.NL)}
        self.conv = {il: np.zeros(3, dtype=np.float32) for il in range(self.NL)}
        self.Kc, self.Vc = {}, {}

    def close(self):
        pass


def _identity(man):
    """What makes two manifests different packs, with the same normalization as the adapter."""
    dims = man["dimensions"]

    def value(v):
        return "" if v is None else str(v)

    return (value(man["model"]), value(dims["width"]), value(dims["layers"]),
            value(man["trit_pack"]), value(man["source_format"]),
            value(man["source_sha256"]))


def _fingerprint(manifest):
    with tempfile.TemporaryDirectory() as root:
        with open(root + "/vocab.json", "w", encoding="utf-8") as handle:
            json.dump(["a", "b", "c", "d"], handle)
        engine = intel_engine.ArcEngine(root, step=_Step(manifest), log=lambda *a: None)
        try:
            return engine.cache_fingerprint()
        finally:
            engine.close()


@settings(max_examples=50, deadline=None, derandomize=True, database=None)
@given(left=MANIFEST, right=MANIFEST)
def test_distinct_pack_identities_cannot_share_a_cache_fingerprint(left, right):
    if _identity(left) != _identity(right):
        assert _fingerprint(left) != _fingerprint(right)
