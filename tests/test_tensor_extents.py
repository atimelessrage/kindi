# SPDX-License-Identifier: AGPL-3.0-only
"""Tensor data must be as long as its header says before a native or torch decoder sees it."""
import numpy as np
import pytest

from kindi import fn_cpu


def test_a_short_mapping_slice_is_refused_before_fc_repack():
    mm = np.zeros(32, dtype=np.uint8)
    assert len(fn_cpu._checked_slice(mm, 8, 16, "blk.0.w")) == 16
    with pytest.raises(ValueError, match="blk.0.w is truncated"):
        fn_cpu._checked_slice(mm, 24, 16, "blk.0.w")


def test_qwen4exp_raw_and_expert_bounds_are_checked():
    torch = pytest.importorskip("torch")          # qwen4exp_ref imports torch at module load
    from kindi import qwen4exp_ref

    w = qwen4exp_ref.Weights.__new__(qwen4exp_ref.Weights)
    w.t = {"short": (b"\0" * 16, 0, [256], 12)}   # Q4_K needs 144 bytes
    with pytest.raises(ValueError, match="short is truncated"):
        w._raw("short", 0, 256)

    w.t = {"x": (b"\0" * 32, 0, [2, 2], 0)}       # F32, four values
    with pytest.raises(ValueError, match="not an expert tensor"):
        w.expert("x", 0)

    w.t = {"e": (b"\0" * 64, 0, [2, 2, 2], 0)}    # F32, two 2x2 experts
    assert tuple(torch.as_tensor(w.expert("e", 1)).shape) == (2, 2)
    with pytest.raises(IndexError, match="outside 0..1"):
        w.expert("e", 2)
