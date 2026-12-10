"""Minimal GGUF (v2/v3) reader: metadata key/values and tensor infos. Tensor data is read by offset."""
import os
import struct

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9
# ggml's own ceiling on a tensor's rank (GGML_MAX_DIMS): a header claiming more is corrupt
MAX_DIMS = 8
# GGML tensor types: id -> (values per block, bytes per block).  The reader owns this table so a
# local file's tensor spans are checked before an engine can slice a short view.  A type outside
# it (a fork or future type) is left to the engine that decodes it, which checks its own slice.
GGML_BLOCK = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17),
    40: (64, 36), 42: (64, 18), 43: (1, 1), 44: (1, 1), 143: (128, 28),
}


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
        self.file_size = None
        local = f is None
        with (open(path, "rb") if local else _Keep(f)) as f:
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
            if local:
                self.file_size = os.path.getsize(path)
                self._validate_tensor_extents()

    def _validate_tensor_extents(self):
        """Refuse a tensor whose declared bytes do not fit in a local file.

        A header can be correct while the file is a header-only download or was cut short.  The
        tar-like offset in a GGUF is relative to ``data_start``, so the reader can know the exact
        end before any engine slices the mapping.  Every standard GGML type in ``GGML_BLOCK`` is
        checked; a type outside the table (a fork or future type) is left to the engine that
        decodes it, and every engine slice site also checks its own length.
        """
        file_size = self.file_size
        if file_size is None:
            raise ValueError("cannot validate tensor extents without a file size")
        for name, ne, ty, off in self.tensors:
            block = GGML_BLOCK.get(ty)
            if block is None:
                continue
            per, width = block
            count = 1
            for dim in ne:
                count *= int(dim)
            if count % per:
                raise ValueError("%s: tensor %r has %d values, not a whole number of type-%d blocks"
                                 % (self.path, name, count, ty))
            need = count // per * width
            end = self.data_start + int(off) + need
            if end > file_size:
                raise ValueError("%s: tensor %r needs %d bytes at offset %d, but the file has %d"
                                 % (self.path, name, need, int(off), file_size))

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
