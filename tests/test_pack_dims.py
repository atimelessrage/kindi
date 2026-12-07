# SPDX-License-Identifier: AGPL-3.0-only
"""Manifest dimension resolution: explicit dimensions always win; the legacy fallback is only for
an actual 2B tensor inventory, never for a 27B pack that is missing the key."""
import pytest

from kindi import layout


def _inventory(layers=24, width=2048, ffn=6144):
    bi = {
        "token_embd.weight": {"ne0": width, "rows": 248320},
        "blk.0.ffn_gate.weight": {"ne0": width, "rows": ffn},
    }
    for il in range(layers):
        bi["blk.%d.attn_norm.weight" % il] = {"ne0": width, "rows": 1}
    return bi


def test_explicit_dimensions_win_even_when_the_inventory_looks_different():
    explicit = dict(layout.DEFAULT_DIMS, layers=64, width=5120, ffn=17408)
    dims = layout.resolve_dims({"dimensions": explicit}, _inventory(64, 5120, 17408))
    assert (dims["layers"], dims["width"], dims["ffn"]) == (64, 5120, 17408)
    assert dims["heads"] == layout.DEFAULT_DIMS["heads"]       # absent fields keep the defaults


def test_partial_dimensions_must_agree_with_the_inventory():
    # The original failure mode in another shape: layers=64 with default width/FFN is still a 2B
    # geometry, so it must be refused rather than run a 27B as a 24-layer model.
    with pytest.raises(SystemExit, match="dimensions are incomplete"):
        layout.resolve_dims({"dimensions": {"layers": 64}}, _inventory(64, 5120, 17408))
    # A complete manifest whose declared geometry disagrees with its tensors is refused too.
    complete = dict(layout.DEFAULT_DIMS, layers=64, width=2048, ffn=6144)
    with pytest.raises(SystemExit, match="do not match the tensor inventory"):
        layout.resolve_dims({"dimensions": complete}, _inventory(64, 5120, 17408))
    # A partial legacy 2B manifest is consistent after defaults and remains readable.
    assert layout.resolve_dims({"dimensions": {"layers": 24}}, _inventory()) == layout.DEFAULT_DIMS


def test_partial_dimensions_are_refused_for_a_non_legacy_inventory():
    # Correct layers/width/FFN but a missing head field would still inherit 2B values.
    partial = {"layers": 64, "width": 5120, "ffn": 17408}
    with pytest.raises(SystemExit, match="dimensions are incomplete"):
        layout.resolve_dims({"dimensions": partial}, _inventory(64, 5120, 17408))


def test_a_legacy_2b_inventory_uses_the_defaults():
    dims = layout.resolve_dims({}, _inventory())
    assert dims == layout.DEFAULT_DIMS


def test_empty_dimensions_still_require_a_legacy_2b_inventory():
    assert layout.resolve_dims({"dimensions": {}}, _inventory()) == layout.DEFAULT_DIMS
    with pytest.raises(SystemExit, match="no dimensions"):
        layout.resolve_dims({"dimensions": {}}, _inventory(64, 5120, 17408))


def test_a_dimensionless_27b_inventory_is_refused_by_name():
    with pytest.raises(SystemExit, match=r"no dimensions.*Re-run kindi convert"):
        layout.resolve_dims({}, _inventory(64, 5120, 17408))


def test_a_dimensionless_incomplete_inventory_is_refused():
    with pytest.raises(SystemExit, match="no dimensions"):
        layout.resolve_dims({}, {"blk.0.ffn_gate.weight": {"ne0": 2048, "rows": 6144}})


def test_dimensions_must_be_an_object():
    with pytest.raises(SystemExit, match="dimensions must be an object"):
        layout.resolve_dims({"dimensions": [64, 5120]}, _inventory())
