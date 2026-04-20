"""
custom_attention.py
===================
Triton-based custom attention kernels for zero-copy, lock-free inference.

This module provides starter implementations of GPU attention mechanisms
written in Triton, targeting two experimentation axes:

1. **Zero-copy attention** – the attention output is written directly into the
   caller-supplied output buffer; no intermediate allocation is needed.

2. **Lock-free paged attention** – each block in a paged KV-cache is processed
   independently without global synchronisation, enabling concurrent prefill
   and decode phases.

These kernels are *experimental stubs* intended as a starting point for
hardware-software co-design exploration.  Production deployments should use
vLLM's built-in PagedAttention kernel or FlashAttention-2/3.

Requirements
------------
* triton >= 2.3.0
* torch >= 2.3.0

Usage
-----
::

    from kernels.custom_attention import zero_copy_attention, paged_attention_decode

    # Zero-copy attention (prefill)
    out = torch.empty_like(q)
    zero_copy_attention(q, k, v, out, scale=head_dim ** -0.5)

    # Paged attention (decode)
    out = torch.empty(batch, n_heads, 1, head_dim, device="cuda", dtype=torch.float16)
    paged_attention_decode(q_decode, k_cache, v_cache, block_tables, seq_lens, out)
"""

from __future__ import annotations

import math
from typing import Optional

import torch

try:
    import triton  # type: ignore[import-untyped]
    import triton.language as tl  # type: ignore[import-untyped]

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Maximum sequence length supported by the tiled prefill kernel.
_MAX_SEQ_LEN = 32_768

# Tile sizes – chosen to fit SRAM on most Ampere/Hopper SM sizes.
_BLOCK_M = 64   # Query tile rows
_BLOCK_N = 64   # Key/Value tile rows


# ---------------------------------------------------------------------------
# Triton kernel: zero-copy causal self-attention (prefill)
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _zero_copy_attention_kernel(
        Q,  # [batch, n_heads, seq_len, head_dim]
        K,
        V,
        Out,
        sm_scale,
        stride_qb, stride_qh, stride_qm, stride_qk,
        stride_kb, stride_kh, stride_kn, stride_kk,
        stride_vb, stride_vh, stride_vn, stride_vk,
        stride_ob, stride_oh, stride_om, stride_ok,
        SEQ_LEN: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
    ):
        """
        Tiled flash-attention kernel that writes directly into ``Out``.

        Each program instance handles one (batch, head, tile-of-queries) triple.
        The inner loop iterates over key/value tiles.  When IS_CAUSAL is True,
        future positions are masked to -inf before softmax.
        """
        # Program IDs
        pid_b = tl.program_id(axis=0)
        pid_h = tl.program_id(axis=1)
        pid_m = tl.program_id(axis=2)

        # Row range for this query tile
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)

        # Pointers to Q for this tile
        q_ptrs = (
            Q
            + pid_b * stride_qb
            + pid_h * stride_qh
            + offs_m[:, None] * stride_qm
            + offs_d[None, :] * stride_qk
        )

        # Load Q tile; mask rows beyond SEQ_LEN
        q_mask = offs_m[:, None] < SEQ_LEN
        q = tl.load(q_ptrs, mask=q_mask, other=0.0)

        # Accumulators
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)      # running sum(exp)
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)  # running max

        # Iterate over key/value tiles
        n_blocks = tl.cdiv(SEQ_LEN, BLOCK_N)
        for j in range(n_blocks):
            offs_n = j * BLOCK_N + tl.arange(0, BLOCK_N)

            # Load K tile
            k_ptrs = (
                K
                + pid_b * stride_kb
                + pid_h * stride_kh
                + offs_n[:, None] * stride_kn
                + offs_d[None, :] * stride_kk
            )
            kn_mask = offs_n[:, None] < SEQ_LEN
            k = tl.load(k_ptrs, mask=kn_mask, other=0.0)

            # QK^T
            s = tl.dot(q, tl.trans(k)) * sm_scale  # [BLOCK_M, BLOCK_N]

            # Causal mask
            if IS_CAUSAL:
                causal_mask = offs_m[:, None] >= offs_n[None, :]
                s = tl.where(causal_mask, s, float("-inf"))

            # Key-range mask
            s = tl.where(offs_n[None, :] < SEQ_LEN, s, float("-inf"))

            # Online softmax update
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            exp_s = tl.exp(s - m_new[:, None])
            l_new = tl.exp(m_i - m_new) * l_i + tl.sum(exp_s, axis=1)

            # Load V tile
            v_ptrs = (
                V
                + pid_b * stride_vb
                + pid_h * stride_vh
                + offs_n[:, None] * stride_vn
                + offs_d[None, :] * stride_vk
            )
            v = tl.load(v_ptrs, mask=kn_mask, other=0.0)

            # Accumulate
            acc = acc * (tl.exp(m_i - m_new)[:, None]) + tl.dot(exp_s.to(tl.float16), v)
            m_i = m_new
            l_i = l_new

        # Normalise
        acc = acc / l_i[:, None]

        # Write output (zero-copy: directly into Out buffer)
        out_ptrs = (
            Out
            + pid_b * stride_ob
            + pid_h * stride_oh
            + offs_m[:, None] * stride_om
            + offs_d[None, :] * stride_ok
        )
        tl.store(out_ptrs, acc.to(tl.float16), mask=q_mask)

    # -----------------------------------------------------------------------
    # Triton kernel: lock-free paged attention (decode phase)
    # -----------------------------------------------------------------------

    @triton.jit
    def _paged_attention_decode_kernel(
        Q,           # [batch, n_heads, 1, head_dim]  – single decode token
        K_cache,     # [num_blocks, n_heads, block_size, head_dim]
        V_cache,     # [num_blocks, n_heads, block_size, head_dim]
        Block_tables,  # [batch, max_blocks_per_seq]
        Seq_lens,    # [batch]
        Out,         # [batch, n_heads, 1, head_dim]
        sm_scale,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_kh, stride_ks, stride_kd,
        stride_vb, stride_vh, stride_vs, stride_vd,
        stride_ob, stride_oh, stride_od,
        stride_bt_b, stride_bt_blk,
        HEAD_DIM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """
        Lock-free decode-phase attention over a paged KV-cache.

        Each program instance handles one (batch, head) pair and iterates
        over all physical KV-cache blocks mapped to that sequence without
        requiring any shared-memory locks.
        """
        pid_b = tl.program_id(axis=0)
        pid_h = tl.program_id(axis=1)

        seq_len = tl.load(Seq_lens + pid_b)
        n_blocks = tl.cdiv(seq_len, BLOCK_SIZE)

        offs_d = tl.arange(0, HEAD_DIM)

        # Load query vector
        q_ptr = Q + pid_b * stride_qb + pid_h * stride_qh + offs_d * stride_qd
        q = tl.load(q_ptr)  # [HEAD_DIM]

        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
        l_i = tl.full([], 0.0, dtype=tl.float32)
        m_i = tl.full([], float("-inf"), dtype=tl.float32)

        for blk_idx in range(n_blocks):
            phys_block = tl.load(
                Block_tables + pid_b * stride_bt_b + blk_idx * stride_bt_blk
            )
            # Number of valid tokens in this block
            start_tok = blk_idx * BLOCK_SIZE
            valid_toks = tl.minimum(seq_len - start_tok, BLOCK_SIZE)

            offs_s = tl.arange(0, BLOCK_SIZE)
            tok_mask = offs_s < valid_toks

            # Load K block: [BLOCK_SIZE, HEAD_DIM]
            k_ptrs = (
                K_cache
                + phys_block * stride_kb
                + pid_h * stride_kh
                + offs_s[:, None] * stride_ks
                + offs_d[None, :] * stride_kd
            )
            k = tl.load(k_ptrs, mask=tok_mask[:, None], other=0.0)

            # Attention scores: q · K^T → [BLOCK_SIZE]
            s = tl.sum(q[None, :] * k, axis=1) * sm_scale
            s = tl.where(tok_mask, s, float("-inf"))

            # Online softmax
            m_new = tl.maximum(m_i, tl.max(s))
            exp_s = tl.exp(s - m_new)
            l_new = tl.exp(m_i - m_new) * l_i + tl.sum(exp_s)

            # Load V block: [BLOCK_SIZE, HEAD_DIM]
            v_ptrs = (
                V_cache
                + phys_block * stride_vb
                + pid_h * stride_vh
                + offs_s[:, None] * stride_vs
                + offs_d[None, :] * stride_vd
            )
            v = tl.load(v_ptrs, mask=tok_mask[:, None], other=0.0)

            # Weighted sum: exp_s · V  →  [HEAD_DIM]
            acc = acc * tl.exp(m_i - m_new) + tl.sum(exp_s[:, None] * v, axis=0)
            m_i = m_new
            l_i = l_new

        acc = acc / l_i

        # Zero-copy write
        out_ptr = Out + pid_b * stride_ob + pid_h * stride_oh + offs_d * stride_od
        tl.store(out_ptr, acc.to(tl.float16))


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------


def zero_copy_attention(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    out: "torch.Tensor",
    scale: Optional[float] = None,
    is_causal: bool = True,
) -> "torch.Tensor":
    """
    Launch the zero-copy causal self-attention kernel.

    Parameters
    ----------
    q, k, v:
        Query, key, value tensors of shape ``[batch, n_heads, seq_len, head_dim]``
        in ``float16`` on a CUDA device.
    out:
        Pre-allocated output tensor with the same shape as *q*.  The kernel
        writes directly into this buffer – no intermediate allocation.
    scale:
        Softmax scaling factor.  Defaults to ``head_dim ** -0.5``.
    is_causal:
        When ``True`` (default), applies a causal mask.

    Returns
    -------
    torch.Tensor
        The *out* tensor (same object).
    """
    if not _TRITON_AVAILABLE:
        return _torch_fallback_attention(q, k, v, out, scale, is_causal)

    batch, n_heads, seq_len, head_dim = q.shape
    if scale is None:
        scale = head_dim ** -0.5

    grid = (batch, n_heads, math.ceil(seq_len / _BLOCK_M))
    _zero_copy_attention_kernel[grid](
        q, k, v, out,
        scale,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        SEQ_LEN=seq_len,
        HEAD_DIM=head_dim,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        IS_CAUSAL=is_causal,
    )
    return out


def paged_attention_decode(
    q: "torch.Tensor",
    k_cache: "torch.Tensor",
    v_cache: "torch.Tensor",
    block_tables: "torch.Tensor",
    seq_lens: "torch.Tensor",
    out: "torch.Tensor",
    scale: Optional[float] = None,
) -> "torch.Tensor":
    """
    Launch the lock-free paged attention decode kernel.

    Parameters
    ----------
    q:
        Query tensor ``[batch, n_heads, 1, head_dim]`` in ``float16``.
    k_cache, v_cache:
        Paged KV-cache tensors ``[num_blocks, n_heads, block_size, head_dim]``.
    block_tables:
        Physical block indices ``[batch, max_blocks_per_seq]`` in ``int32``.
    seq_lens:
        Per-sequence token counts ``[batch]`` in ``int32``.
    out:
        Pre-allocated output tensor ``[batch, n_heads, 1, head_dim]``.
    scale:
        Softmax scaling factor.  Defaults to ``head_dim ** -0.5``.

    Returns
    -------
    torch.Tensor
        The *out* tensor.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError(
            "Triton is not installed. Install triton>=2.3.0 to use paged_attention_decode."
        )

    batch, n_heads, _, head_dim = q.shape
    block_size = k_cache.shape[2]
    if scale is None:
        scale = head_dim ** -0.5

    grid = (batch, n_heads)
    _paged_attention_decode_kernel[grid](
        q, k_cache, v_cache, block_tables, seq_lens, out,
        scale,
        q.stride(0), q.stride(1), q.stride(3),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1), out.stride(3),
        block_tables.stride(0), block_tables.stride(1),
        HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
    )
    return out


# ---------------------------------------------------------------------------
# PyTorch fallback (CPU / non-Triton environments)
# ---------------------------------------------------------------------------


def _torch_fallback_attention(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    out: "torch.Tensor",
    scale: Optional[float] = None,
    is_causal: bool = True,
) -> "torch.Tensor":
    """
    Pure-PyTorch reference implementation used when Triton is unavailable.

    Not optimised for performance – use for correctness validation only.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    if is_causal:
        seq_len = q.shape[-2]
        mask = torch.tril(torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool))
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    result = torch.matmul(attn, v.float()).to(q.dtype)
    out.copy_(result)
    return out
