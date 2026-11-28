# SPDX-License-Identifier: AGPL-3.0-only
"""A corrupt or truncated GGUF header is refused, never read past the bytes in the file.

The reader used to trust every length it met: a string length of 2**64 or an array count of
2**32-1 went straight into read()/struct.unpack, and a short read came back as a shorter value
instead of an error. A header is untrusted input (it arrives with a downloaded model), so each
length is checked against what is actually left before it is used.
"""
import struct

import pytest

from kindi.gguf import GGUF


def _header(version=3, n_tensors=0, n_kv=0):
    return b"GGUF" + struct.pack("<IQQ", version, n_tensors, n_kv)


def _write(tmp_path, body, name="x.gguf"):
    path = tmp_path / name
    path.write_bytes(body)
    return str(path)


def _kv_string(key, value):
    """One metadata entry: a Q-length key, the STRING type, then the Q-length value."""
    return (struct.pack("<Q", len(key)) + key + struct.pack("<I", 8)
            + struct.pack("<Q", len(value)) + value)


def test_a_minimal_header_still_parses(tmp_path):
    g = GGUF(_write(tmp_path, _header()))
    assert g.version == 3 and g.kv == {} and g.tensors == []
    assert g.data_start % 32 == 0


def test_a_normal_key_value_still_parses(tmp_path):
    body = _header(n_kv=1) + _kv_string(b"general.architecture", b"llama")
    g = GGUF(_write(tmp_path, body))
    assert g.kv["general.architecture"] == "llama"


def test_a_truncated_header_is_an_error_not_a_short_value(tmp_path):
    path = _write(tmp_path, b"GGUF" + b"\x03\x00")
    with pytest.raises(ValueError, match="truncated GGUF header"):
        GGUF(path)


def test_a_string_longer_than_the_file_is_refused_before_reading_it(tmp_path):
    body = _header(n_kv=1) + struct.pack("<Q", 1 << 40) + b"ab"
    with pytest.raises(ValueError, match="claims .* bytes"):
        GGUF(_write(tmp_path, body))


def test_an_array_longer_than_the_file_is_refused_without_unpacking(tmp_path):
    """2**32-1 elements of 4 bytes would be a 16 GB unpack of a 30-byte file."""
    body = (_header(n_kv=1) + struct.pack("<Q", 1) + b"a" + struct.pack("<I", 9)
            + struct.pack("<IQ", 4, 0xFFFFFFFF))
    with pytest.raises(ValueError, match="an array claims"):
        GGUF(_write(tmp_path, body))


def test_a_string_array_longer_than_the_file_is_refused(tmp_path):
    body = (_header(n_kv=1) + struct.pack("<Q", 1) + b"a" + struct.pack("<I", 9)
            + struct.pack("<IQ", 8, 1 << 32))
    with pytest.raises(ValueError, match="an array claims"):
        GGUF(_write(tmp_path, body))


def test_a_tensor_with_an_impossible_rank_is_refused(tmp_path):
    body = _header(n_tensors=1) + struct.pack("<Q", 1) + b"t" + struct.pack("<I", 9999)
    with pytest.raises(ValueError, match="10000 dimensions|9999 dimensions"):
        GGUF(_write(tmp_path, body))


def test_an_insane_alignment_is_refused(tmp_path):
    """general.alignment 0 divided by zero when the data start was computed."""
    body = (_header(n_kv=1) + struct.pack("<Q", len("general.alignment")) + b"general.alignment"
            + struct.pack("<I", 4) + struct.pack("<I", 0))
    with pytest.raises(ValueError, match="alignment"):
        GGUF(_write(tmp_path, body))
