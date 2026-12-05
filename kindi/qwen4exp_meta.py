# SPDX-License-Identifier: AGPL-3.0-only
"""Torch-free Qwen4 GGUF metadata helpers, shared by the reference, the CPU engine and the
Arc readiness report.

The reference module imports torch for its forwards; a layer-count check must be testable
on a host without torch, and ``fn_cpu`` reads the same row from the same file.
"""
import re


def main_layer_count(kv, arch="qwen4exp"):
    """The number of model blocks, excluding an MTP block stored after them.

    A GGUF can carry ``nextn_predict_layers`` blocks past the model (Unsloth's
    Qwen4-35B-A3B has 41 blocks and one nextn layer, so blk.40 is the MTP head's
    block, not a main layer).  The official 3-shard Q4_K_M file has no nextn row
    and is unchanged by this subtraction.
    """
    block = int(kv.get(arch + ".block_count", 0) or 0)
    nextn = int(kv.get(arch + ".nextn_predict_layers", 0) or 0)
    if nextn < 0 or nextn >= block:
        raise ValueError("%s: block_count %d with nextn_predict_layers %d leaves no main layer"
                         % (arch, block, nextn))
    return block - nextn


def shards(path):
    """Every shard of a ``...-00001-of-00002.gguf`` path, or just ``path``."""
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    n = int(m.group(3))
    return ["%s-%05d-of-%05d.gguf" % (m.group(1), i, n) for i in range(1, n + 1)]


__all__ = ["main_layer_count", "shards"]
