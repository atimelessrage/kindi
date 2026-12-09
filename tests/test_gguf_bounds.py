# SPDX-License-Identifier: AGPL-3.0-only
"""A corrupt or truncated GGUF header is refused, never read past the bytes in the file.

The reader used to trust every length it met: a string length of 2**64 or an array count of
2**32-1 went straight into read()/struct.unpack, and a short read came back as a shorter value
instead of an error. A header is untrusted input (it arrives with a downloaded model), so each
length is checked against what is actually left before it is used.
"""
import io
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


def _one_tensor(name=b"t", dims=(256,), ty=12, off=0):
    """A v3 header with one tensor; type 12 is Q4_K (256 values, 144 bytes)."""
    body = _header(n_tensors=1)
    body += struct.pack("<Q", len(name)) + name
    body += struct.pack("<I", len(dims))
    body += b"".join(struct.pack("<Q", d) for d in dims)
    body += struct.pack("<IQ", ty, off)
    return body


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


def test_a_tensor_that_extends_past_eof_is_refused(tmp_path):
    """A header-only download must fail at load, not reach fc_repack with a short slice."""
    path = _write(tmp_path, _one_tensor())
    with pytest.raises(ValueError, match="tensor 't' needs 144 bytes|tensor \"t\" needs 144 bytes"):
        GGUF(path)


def test_a_tensor_with_its_data_still_parses(tmp_path):
    head = _one_tensor()
    start = (len(head) + 31) // 32 * 32
    path = _write(tmp_path, head + b"\0" * (start - len(head)) + b"\0" * 144)
    g = GGUF(path)
    assert g.data_start == start
    assert g.tensors == [("t", [256], 12, 0)]


def test_a_header_only_stream_is_not_size_checked(tmp_path):
    """fingerprint.read_headers passes a header prefix/RangeReader, not a local full file."""
    g = GGUF("header-only", f=io.BytesIO(_one_tensor()))
    assert g.tensors == [("t", [256], 12, 0)]


def test_a_header_only_q3_k_download_is_refused(tmp_path):
    """The reader's block table covers every type Gemma 4 accepts, not only qwen4exp's."""
    path = _write(tmp_path, _one_tensor(ty=11))
    with pytest.raises(ValueError, match="tensor 't' needs 110 bytes"):
        GGUF(path)


def test_a_short_gemma4_mapping_slice_is_refused():
    """TensorFile.raw must not rely on the header check alone: verify the view it returns."""
    from kindi.gemma4 import TensorFile

    tf = TensorFile.__new__(TensorFile)
    tf.map = b"\0" * 32
    tf.tensors = {"t": {"shape": (256,), "type": 11, "offset": 0}}   # Q3_K needs 110 bytes
    with pytest.raises(ValueError, match="needs 110 bytes"):
        tf.raw("t")


def test_a_short_tensor_parallel_mapping_slice_is_refused():
    from kindi.gemma4_tp import SliceFile

    sf = SliceFile.__new__(SliceFile)
    sf.map, sf.cards, sf.card, sf._cut = b"\0" * 32, 2, 0, {}
    sf.tensors = {"t": {"shape": (128, 256), "type": 11, "offset": 0}}
    sf.plan = {"t": "rows"}
    with pytest.raises(ValueError, match="needs 28160 bytes"):
        sf.raw("t")


def test_an_insane_alignment_is_refused(tmp_path):
    """general.alignment 0 divided by zero when the data start was computed."""
    body = (_header(n_kv=1) + struct.pack("<Q", len("general.alignment")) + b"general.alignment"
            + struct.pack("<I", 4) + struct.pack("<I", 0))
    with pytest.raises(ValueError, match="alignment"):
        GGUF(_write(tmp_path, body))
