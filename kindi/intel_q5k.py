# SPDX-License-Identifier: AGPL-3.0-only
"""Q5_K dequantizing GEMV on an Intel GPU through OpenCL.

The Dory reference forward spends nearly all of its time dequantizing the released file's 252 Q5_K
matrices to float32 and multiplying them on the host.  This module keeps those matrices in their
GGUF 176-byte block layout on the device and dequantizes inside the dot product, so the f32 copy is
never materialized.  It is a kernel and a reference, not a model engine: the Dory wiring lives in
``tools/dory_reference.py``.

The block layout is the one ``kindi.qwen4exp_quant.decode`` already verifies: one fp16 ``d``, one
fp16 ``dmin``, twelve scale/min bytes, 32 bytes of 5th bits and 128 bytes of low nibbles.  Each
256-value block is eight runs of 32 values; run ``j`` uses scale/min group ``j`` and reads the high
bit from bit ``j`` of the corresponding byte in the 32-byte field.  A work-group owns one
``(row, token)`` pair, one lane per value of the block, and reduces its 256 partial sums in local
memory.

    from kindi.intel_q5k import Q5KMatVec
    with Q5KMatVec(device_name="Arc") as q5:
        q5.add("blk.0.attn_q", raw_bytes, rows=4096, cols=2560)
        y = q5.matmul("blk.0.attn_q", x)          # x (T, 2560) -> y (T, 4096)

The host reference used by the tests is :func:`reference_gemv`; it decodes the same bytes with the
repo's verified Q5_K decoder and does the matmul in NumPy.
"""
import ctypes

import numpy as np

from .intel_cl import (
    CL_CONTEXT_PLATFORM,
    CL_MEM_COPY_HOST_PTR,
    CL_MEM_READ_ONLY,
    CL_MEM_WRITE_ONLY,
    CL_SUCCESS,
    DEFAULT_LOADER,
    _bind,
    _build_log,
    _enumerate,
    _finish,
    _hex,
    _open,
    _read_back,
    _set_arg,
    create_buffer,
    pick_device,
)
from .qwen4exp_quant import Q5_K
from .qwen4exp_quant import decode as kquant_decode

BLOCK_VALUES = 256
BLOCK_BYTES = 176
LANES = 256

SOURCE = r"""
#define Q5K_LANES 256

/* Exact fp16 -> fp32 for the two block scales.  The device has cl_khr_fp16, but integer decoding
   keeps the kernel buildable on a driver without it and matches NumPy on subnormals. */
static float q5k_half(ushort h) {
    uint sign = (uint)(h & 0x8000u) << 16;
    uint e = (h >> 10) & 31u;
    uint m = h & 1023u;
    uint bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = sign;
        } else {
            uint shift = 0u;
            while ((m & 0x400u) == 0u) { m <<= 1; shift++; }
            bits = sign | ((113u - shift) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31u) {
        bits = sign | 0x7f800000u | (m << 13);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    return as_float(bits);
}

/* The 6-bit scale and min of one of the eight 32-value groups, from the 12 scale bytes. */
static void q5k_group(const __global uchar *blk, uint j, uint *dcode, uint *mcode) {
    uint k = j & 3u, u = j >> 2, sh = 2u * u;
    uint x = blk[4 + k], y = blk[8 + k], z = blk[12 + k];
    *dcode = ((u ? z : x) & 15u) | ((x >> sh) & 48u);
    *mcode = ((u ? (z >> 4) : y) & 15u) | ((y >> sh) & 48u);
}

/* One lane's partial dot of one row: lane = j*32 + k owns position k of group j of each
   256-value block. */
static float q5k_lane(__global const uchar *w, uint row, uint cols, uint lane,
                      __global const float *x, uint xo, uint tok) {
    uint j = lane >> 5, k = lane & 31u;
    uint nblocks = cols >> 8;
    float acc = 0.0f;
    for (uint b = 0; b < nblocks; ++b) {
        const __global uchar *blk = w + ((size_t)row * nblocks + b) * 176u;
        uint dcode, mcode;
        q5k_group(blk, j, &dcode, &mcode);
        float d = q5k_half((ushort)(blk[0] | ((uint)blk[1] << 8)));
        float dm = q5k_half((ushort)(blk[2] | ((uint)blk[3] << 8)));
        uint lo = (blk[48 + (j >> 1) * 32 + k] >> (4u * (j & 1u))) & 15u;
        uint hi = (blk[16 + k] >> j) & 1u;
        uint q = lo | (hi << 4);
        float scale = d * (float)dcode;
        float mn = dm * (float)mcode;
        acc += (scale * (float)q - mn) * x[xo + (size_t)tok * cols + b * 256u + lane];
    }
    return acc;
}

/* One work-group per (row, token). */
__kernel __attribute__((reqd_work_group_size(Q5K_LANES, 1, 1)))
void q5k_gemv(__global const uchar *w, __global const float *x, __global float *y,
              uint rows, uint cols, uint xo, uint yo) {
    uint row = get_global_id(0) / Q5K_LANES;
    uint tok = get_global_id(1);
    uint lane = get_local_id(0);
    float acc = q5k_lane(w, row, cols, lane, x, xo, tok);

    __local float part[Q5K_LANES];
    part[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = Q5K_LANES >> 1; stride > 0; stride >>= 1) {
        if (lane < stride) {
            part[lane] += part[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        y[yo + tok * rows + row] = part[0];
    }
}

/* Up to 16 matrices in one launch: the call index selects the weight buffer and its packed input
   and output slice.  All matrices share rows, cols and tokens. */
__kernel __attribute__((reqd_work_group_size(Q5K_LANES, 1, 1)))
void q5k_gemv_multi(
    __global const uchar *w0, __global const uchar *w1, __global const uchar *w2,
    __global const uchar *w3, __global const uchar *w4, __global const uchar *w5,
    __global const uchar *w6, __global const uchar *w7, __global const uchar *w8,
    __global const uchar *w9, __global const uchar *w10, __global const uchar *w11,
    __global const uchar *w12, __global const uchar *w13, __global const uchar *w14,
    __global const uchar *w15,
    __global const float *x, __global float *y,
    uint rows, uint cols, uint tokens, uint count) {
    uint row = get_global_id(0) / Q5K_LANES;
    uint lane = get_local_id(0);
    uint item = get_global_id(1);
    uint m = item / tokens;
    uint tok = item % tokens;
    if (m >= count) {
        return;
    }
    __global const uchar *w = w0;
    if (m == 1) { w = w1; } else if (m == 2) { w = w2; } else if (m == 3) { w = w3; }
    else if (m == 4) { w = w4; } else if (m == 5) { w = w5; } else if (m == 6) { w = w6; }
    else if (m == 7) { w = w7; } else if (m == 8) { w = w8; } else if (m == 9) { w = w9; }
    else if (m == 10) { w = w10; } else if (m == 11) { w = w11; } else if (m == 12) { w = w12; }
    else if (m == 13) { w = w13; } else if (m == 14) { w = w14; } else if (m == 15) { w = w15; }
    const __global float *xm = x + (size_t)m * tokens * cols;
    float acc = q5k_lane(w, row, cols, lane, xm, 0, tok);

    __local float part[Q5K_LANES];
    part[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = Q5K_LANES >> 1; stride > 0; stride >>= 1) {
        if (lane < stride) {
            part[lane] += part[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        y[((size_t)m * tokens + tok) * rows + row] = part[0];
    }
}
"""


def reference_gemv(raw, rows, cols, x):
    """CPU reference: decode the Q5_K bytes exactly, then ``x @ w.T`` in NumPy.

    ``raw`` is the tensor's stored bytes (row-major blocks), ``x`` is ``(T, cols)`` or ``(cols,)``.
    """
    rows, cols = int(rows), int(cols)
    if rows <= 0 or cols <= 0 or cols % BLOCK_VALUES:
        raise ValueError("q5k reference: cols must be a positive multiple of %d, got %d"
                         % (BLOCK_VALUES, cols))
    want = rows * (cols // BLOCK_VALUES) * BLOCK_BYTES
    raw = bytes(raw)
    if len(raw) != want:
        raise ValueError("q5k reference: %d bytes for %dx%d, expected %d"
                         % (len(raw), rows, cols, want))
    w = kquant_decode(Q5_K, raw, rows * cols).reshape(rows, cols)
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != cols:
        raise ValueError("q5k reference: x must be (T, %d), got %s" % (cols, x.shape))
    return (x @ w.T).astype(np.float32, copy=False)


class Q5KMatVec(object):
    """A set of Q5_K matrices resident on one Intel GPU, multiplied by float32 vectors.

    ``add`` uploads one tensor's stored bytes; ``matmul`` uploads a fresh input buffer but reuses
    one output buffer across calls and returns a NumPy copy.  The weight buffers stay resident
    until :meth:`close`.

    ``Q6KMatVec`` in :mod:`kindi.intel_q6k` subclasses this with its own kernel and block size, so
    the OpenCL setup, buffer ownership, launch and error paths exist once.  Passing ``share=`` to
    a sibling kernel family compiles it on this object's context and queue; closing the owner
    also closes any live shared children.
    """

    NAME = "q5k"
    BLOCK_BYTES = BLOCK_BYTES
    KERNEL = b"q5k_gemv"
    MULTI_KERNEL = b"q5k_gemv_multi"
    SOURCE = SOURCE
    ROWS_PER_GROUP = 1

    def __init__(self, device_name=None, device=0, loader=None, opener=None, share=None):
        self.lib = None
        self._owns_context = share is None
        self._parent = None
        self._children = set()
        self.report = {"returncodes": {}, "build": {}, "platforms": []}
        self.context = self.queue = self.program = self.kernel = None
        self.kernel_multi = None
        self._device_handle = None
        self.buffers = {}
        self._scratch_buffers = {}
        self.shapes = {}
        self.sizes = {}
        self.bytes = 0
        self.calls = 0
        # The output scratch is reused across matmul calls: the Dory reference
        # calls this 270 times per forward and the per-call output allocation was
        # pure overhead (the weight buffers already persist).  A larger output
        # reallocates; the class is single-threaded like the reference.
        try:
            if share is not None:
                # A second kernel family on the same card: reuse the owner's
                # cl_context and cl_command_queue and only compile its own program.
                if not share._owns_context:
                    raise RuntimeError("share= must name the context owner, not another shared child")
                if share.lib is None or share.context is None or share.queue is None:
                    raise RuntimeError("the shared OpenCL device is closed")
                self.lib = share.lib
                self.context = share.context
                self.queue = share.queue
                self._device_handle = share._device_handle
                self.device_name = share.device_name
                self.info = share.info
                self._parent = share
                share._children.add(self)
            else:
                self.lib, error = _open(loader or DEFAULT_LOADER, opener)
                if self.lib is None:
                    raise RuntimeError(error)
                _bind(self.lib)
                devices, error = _enumerate(self.lib, self.report)
                if devices is None:
                    raise RuntimeError(error or "OpenCL device enumeration failed")
                index, info, error = pick_device(self.lib, devices, device, device_name)
                if error or index is None or info is None:
                    raise RuntimeError(("device-name: " if device_name else "device: ")
                                       + (error or "the selected device could not be read"))
                platform, self._device_handle, _entry = devices[index]
                self.info = info
                self.device_name = info.get("name") or "?"
                if int(info.get("max_work_group_size") or 0) < LANES:
                    raise RuntimeError("%s reports max_work_group_size %s, need %d"
                                       % (self.device_name, info.get("max_work_group_size"), LANES))

                properties = (ctypes.c_void_p * 3)(CL_CONTEXT_PLATFORM, platform, None)
                handles = (ctypes.c_void_p * 1)(self._device_handle)
                code = ctypes.c_int(0)
                self.context = self.lib.clCreateContext(properties, 1, handles, None, None,
                                                        ctypes.byref(code))
                if not self.context or code.value != CL_SUCCESS:
                    raise RuntimeError("clCreateContext returned %s" % _hex(code.value))
                code = ctypes.c_int(0)
                self.queue = self.lib.clCreateCommandQueue(self.context, self._device_handle, 0,
                                                           ctypes.byref(code))
                if not self.queue or code.value != CL_SUCCESS:
                    raise RuntimeError("clCreateCommandQueue returned %s" % _hex(code.value))

            self._build_kernel()
        except Exception:
            self.close()
            raise

    def _build_kernel(self):
        """Compile this class's program and create its kernel on ``self.context``."""
        lib = self.lib
        if lib is None:
            raise RuntimeError("%s: the device is closed" % self.NAME)
        source = self.SOURCE.encode("utf-8")
        length = ctypes.c_size_t(len(source))
        strings = (ctypes.c_char_p * 1)(source)
        code = ctypes.c_int(0)
        self.program = lib.clCreateProgramWithSource(self.context, 1, strings,
                                                     ctypes.byref(length),
                                                     ctypes.byref(code))
        if not self.program or code.value != CL_SUCCESS:
            raise RuntimeError("clCreateProgramWithSource returned %s" % _hex(code.value))
        arrays = (ctypes.c_void_p * 1)(self._device_handle)
        code = int(lib.clBuildProgram(self.program, 1, arrays, None, None, None))
        self.report["build"]["log"] = _build_log(lib, self.program, self._device_handle)
        if code != CL_SUCCESS:
            first = (self.report["build"]["log"] or "").strip().splitlines()
            raise RuntimeError("clBuildProgram returned %s%s"
                               % (_hex(code), "" if not first else ": " + first[0][:200]))
        code = ctypes.c_int(0)
        self.kernel = lib.clCreateKernel(self.program, self.KERNEL, ctypes.byref(code))
        if not self.kernel or code.value != CL_SUCCESS:
            raise RuntimeError("clCreateKernel(%s) returned %s"
                               % (self.KERNEL.decode(), _hex(code.value)))
        self.kernel_multi = None

    def add(self, key, raw, rows, cols):
        """Upload one Q5_K tensor (stored bytes, row-major) under ``key``."""
        rows, cols = int(rows), int(cols)
        if rows <= 0 or cols <= 0 or cols % BLOCK_VALUES:
            raise ValueError("%s: cols must be a positive multiple of %d, got %d"
                             % (self.NAME, BLOCK_VALUES, cols))
        want = rows * (cols // BLOCK_VALUES) * self.BLOCK_BYTES
        data = np.frombuffer(bytes(raw), dtype=np.uint8)
        if data.size != want:
            raise ValueError("%s: %d bytes for %dx%d, expected %d"
                             % (self.NAME, data.size, rows, cols, want))
        if key in self.buffers:
            raise ValueError("%s: tensor %r is already uploaded" % (self.NAME, key))
        handle = create_buffer(self.lib, self.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, data,
                               self.report, "clCreateBuffer_" + str(key))
        self.buffers[key] = handle
        self.shapes[key] = (rows, cols)
        self.sizes[key] = int(data.nbytes)
        self.bytes += int(data.nbytes)

    def remove(self, key):
        """Release one uploaded tensor and its device buffer.

        A caller that streams many tensors (``kindi.qwen4exp_arc.ArcExperts``) owns a
        bounded hot set and needs per-tensor eviction; no kernel is in flight between
        calls, so releasing the weight buffer here is safe.
        """
        handle = self.buffers.pop(key, None)
        lib = self.lib
        if handle is None or lib is None:
            return False
        lib.clReleaseMemObject(handle)
        self.shapes.pop(key, None)
        self.bytes -= self.sizes.pop(key, 0)
        return True

    def has(self, key):
        return key in self.buffers

    def _scratch(self, name, nbytes, flags, key):
        """A reusable output buffer of at least ``nbytes`` (reallocates on growth)."""
        lib = self.lib
        if lib is None:
            raise RuntimeError("%s: the device is closed" % self.NAME)
        previous = self._scratch_buffers.get(name)
        if previous is not None and previous[1] >= nbytes:
            return previous[0]
        words = max(1, (int(nbytes) + 3) // 4)
        # Create before releasing the old handle: a failed clCreateBuffer must
        # leave the previous valid buffer (and close() must not double-release).
        handle = create_buffer(lib, self.context, flags,
                               np.empty(words, dtype=np.float32), self.report, key)
        if previous is not None:
            lib.clReleaseMemObject(previous[0])
        self._scratch_buffers[name] = (handle, int(nbytes))
        return handle

    def matmul(self, key, x):
        """``x @ W.T`` for the uploaded tensor: ``x`` is ``(T, cols)``, returns ``(T, rows)``."""
        lib = self.lib
        if lib is None:
            raise RuntimeError("%s: the device is closed" % self.NAME)
        if key not in self.buffers:
            raise KeyError("%s: tensor %r is not uploaded" % (self.NAME, key))
        rows, cols = self.shapes[key]
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != cols:
            raise ValueError("%s: x must be (T, %d), got %s" % (self.NAME, cols, x.shape))
        tokens = int(x.shape[0])
        # The input is fresh every call, so CL_MEM_COPY_HOST_PTR is the fast upload
        # path; the output is not host-written and is reused across calls.
        xbuf = None
        try:
            xbuf = create_buffer(lib, self.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, x,
                                 self.report, "clCreateBufferX")
            ybuf = self._scratch("y", tokens * rows * 4, CL_MEM_WRITE_ONLY, "clCreateBufferY")
            _set_arg(lib, self.kernel, 0, ctypes.c_void_p(int(self.buffers[key])))
            _set_arg(lib, self.kernel, 1, ctypes.c_void_p(int(xbuf)))
            _set_arg(lib, self.kernel, 2, ctypes.c_void_p(int(ybuf)))
            _set_arg(lib, self.kernel, 3, ctypes.c_uint32(rows))
            _set_arg(lib, self.kernel, 4, ctypes.c_uint32(cols))
            _set_arg(lib, self.kernel, 5, ctypes.c_uint32(0))    # x origin (matmul_batch packs rows)
            _set_arg(lib, self.kernel, 6, ctypes.c_uint32(0))    # y origin
            groups = (rows + self.ROWS_PER_GROUP - 1) // self.ROWS_PER_GROUP
            global_size = (ctypes.c_size_t * 2)(groups * LANES, tokens)
            local_size = (ctypes.c_size_t * 2)(LANES, 1)
            code = int(lib.clEnqueueNDRangeKernel(self.queue, self.kernel, 2, None,
                                                  global_size, local_size, 0, None, None))
            if code != CL_SUCCESS:
                raise ValueError("clEnqueueNDRangeKernel(%s) returned %s"
                                 % (self.KERNEL.decode(), _hex(code)))
            # The read below is blocking: it does not return until every preceding
            # command has completed.  A separate clFinish was therefore a second
            # host round trip on every Dory/Qwen4 GEMV (960 per Qwen4 token).  If
            # the read itself fails, the finish below is a best-effort drain before
            # `finally` releases the input buffer; a failing drain is re-raised only
            # as the read error because the device is already in an error state.
            try:
                packed = _read_back(lib, self.queue, ybuf, tokens * rows, self.report,
                                    "clEnqueueReadBuffer", blocking=1)
            except Exception:
                try:
                    _finish(lib, self.queue, self.report, "clFinishAfterReadError")
                except Exception:
                    pass
                raise
            self.calls += 1
            return np.frombuffer(packed, dtype=np.float32).reshape(tokens, rows).copy()
        finally:
            if xbuf is not None:
                lib.clReleaseMemObject(xbuf)

    def matmul_batch(self, calls):
        """``[(key, x), ...]`` -> ``[y, ...]`` with one input and one output buffer and one read.

        Each call keeps its own region of the packed input and output buffers (the kernels take
        ``xo``/``yo`` element origins), so every launch is the same kernel with the same arithmetic
        as :meth:`matmul`; only the blocking readback is shared, at the end.  The queue is in
        order, so that read sees every launch.  A caller that runs many small matrix-vector
        products (one per routed expert) removes one host round trip per call: the Qwen4 expert
        path spent 273 us of each 283 us call waiting for a read of 2 KiB.
        """
        lib = self.lib
        if lib is None:
            raise RuntimeError("%s: the device is closed" % self.NAME)
        if not calls:
            return []
        prep, x_total, y_total = [], 0, 0
        for key, x in calls:
            if key not in self.buffers:
                raise KeyError("%s: tensor %r is not uploaded" % (self.NAME, key))
            rows, cols = self.shapes[key]
            x = np.ascontiguousarray(x, dtype=np.float32)
            if x.ndim == 1:
                x = x[None, :]
            if x.ndim != 2 or x.shape[1] != cols:
                raise ValueError("%s: x must be (T, %d), got %s" % (self.NAME, cols, x.shape))
            tokens = int(x.shape[0])
            prep.append((key, x, rows, cols, tokens))
            x_total += tokens * cols
            y_total += tokens * rows
        packed_x = np.empty(x_total, np.float32)
        xo, yo = 0, 0
        for _key, x, _rows, cols, tokens in prep:
            n = tokens * cols
            packed_x[xo:xo + n] = x.reshape(-1)
            xo += n
        # The packed input buffer is reused across calls; a fresh clCreateBuffer per phase
        # was 130 us of the layer on the A770.  The write is non-blocking: `packed_x` stays
        # alive until this method returns after its blocking read, which waits for the
        # in-order write and the kernels before reading the output.
        xbuf = self._scratch("xbatch", x_total * 4, CL_MEM_READ_ONLY, "clCreateBufferXB")
        code = int(lib.clEnqueueWriteBuffer(self.queue, xbuf, 0, 0, x_total * 4,
                                            ctypes.c_void_p(int(packed_x.ctypes.data)),
                                            0, None, None))
        self.report["returncodes"]["clEnqueueWriteBufferXB"] = _hex(code)
        if code != CL_SUCCESS:
            raise ValueError("clEnqueueWriteBufferXB returned %s" % _hex(code))
        groups_n = len(prep)
        if (self.MULTI_KERNEL and 1 < groups_n <= 16
                and all(p[2] == prep[0][2] and p[3] == prep[0][3] and p[4] == prep[0][4]
                        for p in prep)):
            # One launch covers every call: the same rows, cols and tokens let the kernel
            # index the weight buffer, input slice and output slice by the call index.
            if self.kernel_multi is None:
                multicode = ctypes.c_int(0)
                self.kernel_multi = lib.clCreateKernel(self.program, self.MULTI_KERNEL,
                                                       ctypes.byref(multicode))
                if not self.kernel_multi or multicode.value != CL_SUCCESS:
                    raise RuntimeError("clCreateKernel(%s) returned %s"
                                       % (self.MULTI_KERNEL.decode(), _hex(multicode.value)))
            rows0, cols0, tokens0 = prep[0][2], prep[0][3], prep[0][4]
            ybuf = self._scratch("ybatch", y_total * 4, CL_MEM_WRITE_ONLY, "clCreateBufferYB")
            for m in range(16):
                handle = self.buffers[prep[m if m < groups_n else 0][0]]
                _set_arg(lib, self.kernel_multi, m, ctypes.c_void_p(int(handle)))
            _set_arg(lib, self.kernel_multi, 16, ctypes.c_void_p(int(xbuf)))
            _set_arg(lib, self.kernel_multi, 17, ctypes.c_void_p(int(ybuf)))
            _set_arg(lib, self.kernel_multi, 18, ctypes.c_uint32(rows0))
            _set_arg(lib, self.kernel_multi, 19, ctypes.c_uint32(cols0))
            _set_arg(lib, self.kernel_multi, 20, ctypes.c_uint32(tokens0))
            _set_arg(lib, self.kernel_multi, 21, ctypes.c_uint32(groups_n))
            global_size = (ctypes.c_size_t * 2)(rows0 * LANES, groups_n * tokens0)
            local_size = (ctypes.c_size_t * 2)(LANES, 1)
            code = int(lib.clEnqueueNDRangeKernel(self.queue, self.kernel_multi, 2, None,
                                                  global_size, local_size, 0, None, None))
            self.report["returncodes"]["clEnqueueNDRangeKernelM"] = _hex(code)
            if code != CL_SUCCESS:
                raise ValueError("clEnqueueNDRangeKernel(%s) returned %s"
                                 % (self.MULTI_KERNEL.decode(), _hex(code)))
            packed = _read_back(lib, self.queue, ybuf, y_total, self.report,
                                "clEnqueueReadBufferM", blocking=1)
            flat = np.frombuffer(packed, dtype=np.float32)
            self.calls += groups_n
            step = tokens0 * rows0
            return [flat[m * step:(m + 1) * step].reshape(tokens0, rows0).copy()
                    for m in range(groups_n)]
        ybuf = self._scratch("ybatch", y_total * 4, CL_MEM_WRITE_ONLY, "clCreateBufferYB")
        xo = yo = 0
        for key, _x, rows, cols, tokens in prep:
            _set_arg(lib, self.kernel, 0, ctypes.c_void_p(int(self.buffers[key])))
            _set_arg(lib, self.kernel, 1, ctypes.c_void_p(int(xbuf)))
            _set_arg(lib, self.kernel, 2, ctypes.c_void_p(int(ybuf)))
            _set_arg(lib, self.kernel, 3, ctypes.c_uint32(rows))
            _set_arg(lib, self.kernel, 4, ctypes.c_uint32(cols))
            _set_arg(lib, self.kernel, 5, ctypes.c_uint32(xo))
            _set_arg(lib, self.kernel, 6, ctypes.c_uint32(yo))
            groups = (rows + self.ROWS_PER_GROUP - 1) // self.ROWS_PER_GROUP
            global_size = (ctypes.c_size_t * 2)(groups * LANES, tokens)
            local_size = (ctypes.c_size_t * 2)(LANES, 1)
            code = int(lib.clEnqueueNDRangeKernel(self.queue, self.kernel, 2, None, global_size,
                                                  local_size, 0, None, None))
            self.report["returncodes"]["clEnqueueNDRangeKernelB"] = _hex(code)
            if code != CL_SUCCESS:
                raise ValueError("clEnqueueNDRangeKernel(%s) returned %s"
                                 % (self.KERNEL.decode(), _hex(code)))
            xo += tokens * cols
            yo += tokens * rows
        packed = _read_back(lib, self.queue, ybuf, y_total, self.report,
                            "clEnqueueReadBufferB", blocking=1)
        flat = np.frombuffer(packed, dtype=np.float32)
        out, o = [], 0
        for _key, _x, rows, _cols, tokens in prep:
            n = tokens * rows
            out.append(flat[o:o + n].reshape(tokens, rows).copy())
            o += n
        self.calls += len(prep)
        return out

    def close(self):
        """Release this kernel family's objects; safe to call twice.

        A child constructed with ``share=`` owns its buffers, program and kernel but not the
        context/queue.  Closing the owner closes any still-live children before releasing the
        shared handles; closing the child first is still the explicit, preferred order.
        """
        parent = self._parent
        if parent is not None:
            parent._children.discard(self)
            self._parent = None
        lib = self.lib
        if lib is None:
            return
        children = list(self._children)
        for child in children:
            child.close()
        self._children.clear()
        for handle, _nbytes in getattr(self, "_scratch_buffers", {}).values():
            lib.clReleaseMemObject(handle)
        self._scratch_buffers = {}
        for handle in self.buffers.values():
            lib.clReleaseMemObject(handle)
        self.buffers = {}
        self.sizes = {}
        self.bytes = 0
        for name in ("kernel", "kernel_multi", "program"):
            handle = getattr(self, name, None)
            if handle:
                getattr(lib, "clRelease" + {"kernel": "Kernel", "kernel_multi": "Kernel",
                                             "program": "Program"}[name])(handle)
                setattr(self, name, None)
        if self._owns_context:
            for name in ("queue", "context"):
                handle = getattr(self, name)
                if handle:
                    getattr(lib, "clRelease" + {"queue": "CommandQueue", "context": "Context"}[name])(handle)
                    setattr(self, name, None)
        else:
            self.queue = self.context = None
        self.lib = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


__all__ = ["SOURCE", "BLOCK_VALUES", "BLOCK_BYTES", "LANES", "reference_gemv", "Q5KMatVec"]
