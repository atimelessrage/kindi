# SPDX-License-Identifier: AGPL-3.0-only
"""The fast-head builder is a 4-trit consumer; a 5-trit pack must be refused before any work."""
import json

import pytest

from kindi import cluster


def test_fast_head_refuses_a_five_trit_pack(tmp_path):
    (tmp_path / "kindi_pack.json").write_text(json.dumps({"trit_pack": 5}), encoding="utf-8")
    with pytest.raises(SystemExit, match="4-trit packs only"):
        cluster.build(str(tmp_path), log=lambda line: None)
