# SPDX-License-Identifier: AGPL-3.0-only
"""Q4_K dequantizing GEMV on an Intel GPU through OpenCL.

The Qwen4-35B-A3B Unsloth file keeps the experts of its middle layers in Q4_K (144-byte
blocks), next to IQ4_XS and Q5_K.  This module is the Q4_K member of the same family as
``kindi.intel_q5k``/``kindi.intel_q6k``: the weights stay in their GGUF blocks on the card
and are dequantized inside the dot product, so no float32 copy is materialized.

A Q4_K block stores 256 values in 144 bytes: one fp16 ``d``, one fp16 ``dmin``, twelve
scale/min bytes and 128 bytes of low nibbles.  Each 32-value run ``j`` uses scale/min group
``j`` and takes the low nibble of ``qs[(j >> 1) * 32 + k]`` (the high nibble for odd ``j``).

    from kindi.intel_q4k import Q4KMatVec
    with Q4KMatVec(device_name="Arc") as q4:
        q4.add("blk.0.ffn_gate_exps", raw_bytes, rows=512, cols=2048)
        y = q4.matmul("blk.0.ffn_gate_exps", x)       # x (T, 2048) -> y (T, 512)

The host reference is :func:`reference_gemv`; it decodes the same bytes with the repo's
verified Q4_K decoder and does the matmul in NumPy.
"""
import numpy as np

from .intel_q5k import BLOCK_VALUES, LANES, Q5KMatVec
from .qwen4exp_quant import Q4_K
from .qwen4exp_quant import decode as kquant_decode

BLOCK_BYTES = 144

SOURCE = r"""
#define Q4K_LANES 256

/* Exact fp16 -> fp32 for the two block scales.  The device may expose cl_khr_fp16, but
   integer decoding keeps the kernel buildable without it and matches NumPy on subnormals. */
static float q4k_half(ushort h) {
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
static void q4k_group(const __global uchar *blk, uint j, uint *dcode, uint *mcode) {
    uint k = j & 3u, u = j >> 2, sh = 2u * u;
    uint x = blk[4 + k], y = blk[8 + k], z = blk[12 + k];
    *dcode = ((u ? z : x) & 15u) | ((x >> sh) & 48u);
    *mcode = ((u ? (z >> 4) : y) & 15u) | ((y >> sh) & 48u);
}

/* One lane's partial dot of one row: lane = j*32 + k is the value's position in each block. */
static float q4k_lane(__global const uchar *w, uint row, uint cols, uint lane,
                      __global const float *x, uint xo, uint tok) {
    uint j = lane >> 5, k = lane & 31u;
    uint nblocks = cols >> 8;
    float acc = 0.0f;
    for (uint b = 0; b < nblocks; ++b) {
        const __global uchar *blk = w + ((size_t)row * nblocks + b) * 144u;
        uint dcode, mcode;
        q4k_group(blk, j, &dcode, &mcode);
        float d = q4k_half((ushort)(blk[0] | ((uint)blk[1] << 8)));
        float dm = q4k_half((ushort)(blk[2] | ((uint)blk[3] << 8)));
        uint q = (blk[16 + (j >> 1) * 32 + k] >> (4u * (j & 1u))) & 15u;
        float scale = d * (float)dcode;
        float mn = dm * (float)mcode;
        acc += (scale * (float)q - mn) * x[xo + (size_t)tok * cols + b * 256u + lane];
    }
    return acc;
}

/* One work-group per (row, token). */
__kernel __attribute__((reqd_work_group_size(Q4K_LANES, 1, 1)))
void q4k_gemv(__global const uchar *w, __global const float *x, __global float *y,
              uint rows, uint cols, uint xo, uint yo) {
    uint row = get_global_id(0) / Q4K_LANES;
    uint tok = get_global_id(1);
    uint lane = get_local_id(0);
    float acc = q4k_lane(w, row, cols, lane, x, xo, tok);

    __local float part[Q4K_LANES];
    part[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = Q4K_LANES >> 1; stride > 0; stride >>= 1) {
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
__kernel __attribute__((reqd_work_group_size(Q4K_LANES, 1, 1)))
void q4k_gemv_multi(
    __global const uchar *w0, __global const uchar *w1, __global const uchar *w2,
    __global const uchar *w3, __global const uchar *w4, __global const uchar *w5,
    __global const uchar *w6, __global const uchar *w7, __global const uchar *w8,
    __global const uchar *w9, __global const uchar *w10, __global const uchar *w11,
    __global const uchar *w12, __global const uchar *w13, __global const uchar *w14,
    __global const uchar *w15,
    __global const float *x, __global float *y,
    uint rows, uint cols, uint tokens, uint count) {
    uint row = get_global_id(0) / Q4K_LANES;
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
    float acc = q4k_lane(w, row, cols, lane, xm, 0, tok);

    __local float part[Q4K_LANES];
    part[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = Q4K_LANES >> 1; stride > 0; stride >>= 1) {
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
    """CPU reference: decode the Q4_K bytes exactly, then ``x @ w.T`` in NumPy.

    ``raw`` is the tensor's stored bytes (row-major blocks), ``x`` is ``(T, cols)`` or ``(cols,)``.
    """
    rows, cols = int(rows), int(cols)
    if rows <= 0 or cols <= 0 or cols % BLOCK_VALUES:
        raise ValueError("q4k reference: cols must be a positive multiple of %d, got %d"
                         % (BLOCK_VALUES, cols))
    want = rows * (cols // BLOCK_VALUES) * BLOCK_BYTES
    raw = bytes(raw)
    if len(raw) != want:
        raise ValueError("q4k reference: %d bytes for %dx%d, expected %d"
                         % (len(raw), rows, cols, want))
    w = kquant_decode(Q4_K, raw, rows * cols).reshape(rows, cols)
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != cols:
        raise ValueError("q4k reference: x must be (T, %d), got %s" % (cols, x.shape))
    return (x @ w.T).astype(np.float32, copy=False)


class Q4KMatVec(Q5KMatVec):
    """Q4_K matrices resident on one Intel GPU, multiplied by float32 vectors."""

    NAME = "q4k"
    BLOCK_BYTES = BLOCK_BYTES
    KERNEL = b"q4k_gemv"
    MULTI_KERNEL = b"q4k_gemv_multi"
    SOURCE = SOURCE


__all__ = ["SOURCE", "BLOCK_VALUES", "BLOCK_BYTES", "LANES", "reference_gemv", "Q4KMatVec"]
