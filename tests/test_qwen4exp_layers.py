# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen4 main-layer arithmetic: the Unsloth file's 41st block is the MTP block, not a layer."""

import pytest

from kindi.qwen4exp_meta import main_layer_count


def test_the_unsloth_file_runs_40_main_layers_not_41():
    kv = {"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1}
    assert main_layer_count(kv) == 40


def test_the_official_file_has_no_nextn_row_and_keeps_all_blocks():
    assert main_layer_count({"qwen4exp.block_count": 40}) == 40
    assert main_layer_count({"qwen4exp.block_count": 40,
                             "qwen4exp.nextn_predict_layers": 0}) == 40


def test_a_file_whose_nextn_rows_are_its_whole_block_count_is_refused():
    with pytest.raises(ValueError, match="leaves no main layer"):
        main_layer_count({"qwen4exp.block_count": 1, "qwen4exp.nextn_predict_layers": 1})
    with pytest.raises(ValueError, match="leaves no main layer"):
        main_layer_count({})
    with pytest.raises(ValueError, match="leaves no main layer"):
        main_layer_count({"qwen4exp.block_count": 40, "qwen4exp.nextn_predict_layers": -1})


def test_the_helper_reads_the_architecture_it_is_given():
    kv = {"qwen35moe.block_count": 48, "qwen35moe.nextn_predict_layers": 0,
          "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1}
    assert main_layer_count(kv, "qwen35moe") == 48
    assert main_layer_count(kv, "qwen4exp") == 40


@pytest.mark.needs_pack
def test_the_real_unsloth_header_has_40_main_layers():
    import os

    path = os.environ.get("KINDI_QWEN4_TEST_FILE")
    if not path or not os.path.exists(path):
        pytest.skip("set KINDI_QWEN4_TEST_FILE to the Unsloth 2-part shard to check its header")
    from kindi.gguf import GGUF

    g = GGUF(path)
    assert main_layer_count(g.kv) == 40
    assert any(name.startswith("blk.40.") for name, _ne, _ty, _off in g.tensors)


@pytest.mark.needs_pack
def test_the_real_unsloth_reference_sets_L_to_40():
    import os

    path = os.environ.get("KINDI_QWEN4_TEST_FILE")
    if not path or not os.path.exists(path):
        pytest.skip("set KINDI_QWEN4_TEST_FILE to the Unsloth 2-part shard to load the reference")
    pytest.importorskip("torch")
    from kindi.qwen4exp_ref import Model

    m = Model(path)
    assert m.L == 40 and m.w.has("per_layer_token_embd.weight")
