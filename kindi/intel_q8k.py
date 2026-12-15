# SPDX-License-Identifier: AGPL-3.0-only
"""Q8_0 GEMV on an Intel GPU through OpenCL.

The Qwen4-35B-A3B file keeps its dense matrices (attention Q/K/V/O and the shared expert) as Q8_0:
one fp16 scale ``d`` and 32 int8 values per 32-value block.  This module keeps those bytes in the
GGUF layout on the device and dequantizes inside the dot product, so no f32 copy is built and the
host never reads the weights.

It reuses :class:`kindi.intel_q5k.Q5KMatVec`'s OpenCL setup, buffer ownership and launch path (only
the kernel and the block size differ), so it can share a context with the expert kernels:

    from kindi.intel_q8k import Q8KMatVec
    with Q8KMatVec(device_name="Arc") as q8:
        q8.add("blk.3.attn_q", raw_bytes, rows=8192, cols=2048)
        y = q8.matmul("blk.3.attn_q", x)          # x (T, 2048) -> y (T, 8192)

One work-group of 256 lanes owns one (row, token): lane ``j*32 + k`` is value ``j*32 + k`` of the
256-value group, so the eight fp16 scales of that group are read one per lane group.
"""
import numpy as np

from .intel_cl import CL_MEM_COPY_HOST_PTR, CL_MEM_READ_ONLY, create_buffer
from .intel_q5k import LANES, Q5KMatVec
from .qwen4exp_quant import Q8_0
from .qwen4exp_quant import decode as kquant_decode

BLOCK_VALUES = 256
BLOCK_BYTES = 34                 # one fp16 d + 32 int8 values

SOURCE = r"""
#define Q8K_LANES 256

/* Exact fp16 -> fp32 for the block scale (integer decoding, as the Q5_K kernel: no cl_khr_fp16
   dependency and the same values as NumPy on subnormals). */
static float q8k_half(ushort h) {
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

/* One work-group per (row, token): lane j*32+k reads value k of the 32-value block j of the
   256-value group b.  A Q8_0 block is d (2 bytes) then 32 signed bytes. */
__kernel __attribute__((reqd_work_group_size(Q8K_LANES, 1, 1)))
void q8k_gemv(__global const uchar *w, __global const float *x, __global float *y,
              uint rows, uint cols, uint xo, uint yo) {
    uint row = get_global_id(0) / Q8K_LANES;
    uint tok = get_global_id(1);
    uint lane = get_local_id(0);
    uint j = lane >> 5, k = lane & 31u;
    uint nblocks = cols >> 8;
    float acc = 0.0f;

    for (uint b = 0; b < nblocks; ++b) {
        const __global uchar *blk = w + ((size_t)row * nblocks + b) * (8u * 34u) + (size_t)j * 34u;
        float d = q8k_half((ushort)(blk[0] | ((uint)blk[1] << 8)));
        float q = (float)((char)blk[2 + k]);
        acc += d * q * x[xo + tok * cols + b * Q8K_LANES + lane];
    }

    __local float part[Q8K_LANES];
    part[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = Q8K_LANES >> 1; stride > 0; stride >>= 1) {
        if (lane < stride) {
            part[lane] += part[lane + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        y[yo + tok * rows + row] = part[0];
    }
}
"""


def reference_gemv(raw, rows, cols, x):
    """CPU reference: decode the Q8_0 bytes exactly, then ``x @ w.T`` in NumPy."""
    rows, cols = int(rows), int(cols)
    if rows <= 0 or cols <= 0 or cols % BLOCK_VALUES:
        raise ValueError("q8k reference: cols must be a positive multiple of %d, got %d"
                         % (BLOCK_VALUES, cols))
    want = rows * (cols // 32) * BLOCK_BYTES
    raw = bytes(raw)
    if len(raw) != want:
        raise ValueError("q8k reference: %d bytes for %dx%d, expected %d" % (len(raw), rows, cols, want))
    w = kquant_decode(Q8_0, raw, rows * cols).reshape(rows, cols)
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != cols:
        raise ValueError("q8k reference: x must be (T, %d), got %s" % (cols, x.shape))
    return (x @ w.T).astype(np.float32, copy=False)


class Q8KMatVec(Q5KMatVec):
    """Q8_0 matrices resident on one Intel GPU, multiplied by float32 vectors.

    Q8_0 stores 34 bytes per **32** values (the Q4_K/Q5_K family stores 176 per 256), so ``add``
    takes the byte count from this layout instead of the parent's 256-value block.
    """

    NAME = "q8k"
    BLOCK_BYTES = BLOCK_BYTES
    KERNEL = b"q8k_gemv"
    MULTI_KERNEL = None
    SOURCE = SOURCE

    def add(self, key, raw, rows, cols):
        """Upload one Q8_0 tensor (stored bytes, row-major) under ``key``."""
        rows, cols = int(rows), int(cols)
        if rows <= 0 or cols <= 0 or cols % BLOCK_VALUES:
            raise ValueError("%s: cols must be a positive multiple of %d, got %d"
                             % (self.NAME, BLOCK_VALUES, cols))
        want = rows * (cols // 32) * BLOCK_BYTES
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


__all__ = ["SOURCE", "BLOCK_VALUES", "BLOCK_BYTES", "LANES", "reference_gemv", "Q8KMatVec"]
