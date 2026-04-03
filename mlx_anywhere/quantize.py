"""
Pure NumPy MLX affine quantization.

Matches mx.quantize(w, group_size, bits, mode='affine') output format:
  bias  = max(group)                              [stored as bfloat16]
  scale = (min(group) - max(group)) / (2^bits-1)  [negative, stored as bfloat16]
  q     = round((w - bias) / scale)               [0=max, max_val=min]

Storage:
  q_w:   uint32, shape (..., in_dim // (32//bits)) — values packed LSB-first
  scales: uint16 (bfloat16 bits), shape (..., in_dim // group_size)
  biases: uint16 (bfloat16 bits), shape (..., in_dim // group_size)
"""

import numpy as np


def _to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to bfloat16 precision, returned as float32."""
    u = x.astype(np.float32).view(np.uint32)
    u = u + 0x7FFF + ((u >> 16) & 1)   # round-to-nearest-even
    return (u & 0xFFFF0000).view(np.float32)


def _to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Convert float32 to bfloat16 stored as uint16."""
    u = x.astype(np.float32).view(np.uint32)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)


def quantize(
    w: np.ndarray,
    group_size: int = 64,
    bits: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Quantize weight matrix to MLX affine format using pure NumPy.

    Args:
        w:          float32/float16/bfloat16 array, last dim divisible by group_size.
        group_size: Elements per group (32, 64, or 128).
        bits:       Quantization bits (4 or 8).

    Returns:
        q_w:    uint32 array  (..., in_dim // (32//bits))
        scales: uint16 array  (..., in_dim // group_size)   [bfloat16 bits]
        biases: uint16 array  (..., in_dim // group_size)   [bfloat16 bits]
    """
    assert bits in (4, 8)
    assert w.shape[-1] % group_size == 0

    w = _to_bf16(w.astype(np.float32))

    prefix = w.shape[:-1]
    in_dim = w.shape[-1]
    n_groups = in_dim // group_size
    vals_per_u32 = 32 // bits
    max_qval = (1 << bits) - 1

    # Group: (..., n_groups, group_size)
    g = w.reshape(*prefix, n_groups, group_size)

    w_max = _to_bf16(g.max(axis=-1))
    w_min = _to_bf16(g.min(axis=-1))

    scale = _to_bf16((w_min - w_max) / max_qval)
    scale = np.where(scale == 0, np.float32(-1.0), scale)

    q = np.round((g - w_max[..., np.newaxis]) / scale[..., np.newaxis])
    q = np.clip(q, 0, max_qval).astype(np.uint32).reshape(*prefix, in_dim)

    # Pack LSB-first into uint32
    packed_dim = in_dim // vals_per_u32
    blocks = q.reshape(*prefix, packed_dim, vals_per_u32)
    packed = np.zeros((*prefix, packed_dim), dtype=np.uint32)
    for i in range(vals_per_u32):
        packed |= blocks[..., i] << (i * bits)

    # Return scales/biases as float32 — MLX accepts fp32 for scales/biases
    # and safetensors.numpy can write fp32 natively (unlike bfloat16).
    return packed, scale.astype(np.float32), w_max.astype(np.float32)
