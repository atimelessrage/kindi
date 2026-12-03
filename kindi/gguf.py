"""Minimal GGUF (v2/v3) reader: metadata key/values and tensor infos. Tensor data is read by offset."""
import os
import struct

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9
# ggml's own ceiling on a tensor's rank (GGML_MAX_DIMS): a header claiming more is corrupt
MAX_DIMS = 8


def _left(f):
    """Bytes left in the file from the current position, without moving it."""
    pos = f.tell()
    try:
        f.seek(0, os.SEEK_END)
        end = f.tell()
    finally:
        f.seek(pos)
    return end - pos


class GGUF(object):
    def __init__(self, path, f=None):
        """path: the file; f: an open binary file object to read instead (kindi.fingerprint: a header prefix or an
        HTTP range reader). Only the header and the tensor table are read."""
        self.path = path
        self.kv = {}
        self.tensors = []                  # [(name, ne (fastest first), type, offset)] in file order
        with (open(path, "rb") if f is None else _Keep(f)) as f:
            if f.read(4) != b"GGUF":
                raise ValueError("%s is not a GGUF file" % path)
            self.version = self._u(f, "I")
            if self.version not in (2, 3):
                raise ValueError("unsupported GGUF version %d" % self.version)
            n_tensors, n_kv = self._u(f, "Q"), self._u(f, "Q")
            for _ in range(n_kv):
                key = self._str(f)
                self.kv[key] = self._value(f, self._u(f, "I"))
            for _ in range(n_tensors):
                name = self._str(f)
                nd = self._u(f, "I")
                if nd > MAX_DIMS:
                    raise ValueError("%s: tensor %r claims %d dimensions (at most %d)"
                                     % (path, name, nd, MAX_DIMS))
                ne = [self._u(f, "Q") for _ in range(nd)]
                ty = self._u(f, "I")
                off = self._u(f, "Q")
                self.tensors.append((name, ne, ty, off))
            align = int(self.kv.get("general.alignment", 32))
            if not 1 <= align <= 65536:
                raise ValueError("%s: general.alignment %d is not a sane alignment" % (path, align))
            pos = f.tell()
            self.header_end = pos              # the header and tensor table end here (before the alignment padding)
            self.data_start = (pos + align - 1) // align * align

    @staticmethod
    def _u(f, fmt):
        size = struct.calcsize("<" + fmt)
        data = f.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF header: needed %d bytes, %d left" % (size, len(data)))
        return struct.unpack("<" + fmt, data)[0]

    def _str(self, f):
        n = self._u(f, "Q")
        # every string is bounded by the bytes that are actually left: a 2**64 length in a
        # corrupt header would otherwise be handed to read() and to the decoder
        left = _left(f)
        if n > left:
            raise ValueError("%s: a string claims %d bytes, %d left in the file" % (self.path, n, left))
        data = f.read(n)
        if len(data) != n:
            raise ValueError("truncated GGUF header: a string of %d bytes was cut short" % n)
        return data.decode("utf-8", errors="replace")

    def _value(self, f, ty):
        if ty == STRING:
            return self._str(f)
        if ty == ARRAY:
            et, n = self._u(f, "I"), self._u(f, "Q")
            left = _left(f)
            if et == STRING:
                # each element is at least an 8-byte length prefix
                if n > left // 8:
                    raise ValueError("%s: an array claims %d strings, %d bytes left"
                                     % (self.path, n, left))
                return [self._str(f) for _ in range(n)]
            fmt = _SCALAR[et]
            size = struct.calcsize("<" + fmt)
            if n > left // size:
                raise ValueError("%s: an array claims %d elements of %d bytes, %d bytes left"
                                 % (self.path, n, size, left))
            return list(struct.unpack("<%d%s" % (n, fmt), f.read(size * n)))
        return self._u(f, _SCALAR[ty])


class _Keep(object):
    """a with-block over a caller's file object that leaves it open"""
    def __init__(self, f):
        self.f = f

    def __enter__(self):
        return self.f

    def __exit__(self, *a):
        return False
