"""Tiled Online Safe Softmax (FlashAttention `(m_i, l_i)` recurrence + optional causal mask).

Unlike single-block softmax kernels that fail when sequence/row width `N` exceeds
SRAM / register capacity, this kernel streams arbitrary row widths `N` across fixed
`BLOCK_SIZE` tiles using Milakov-Gimelshein / FlashAttention online rescaling:

    m_new = max(m_i, tile_max)
    l_i   = l_i * exp(m_i - m_new) + sum(exp(x_tile - m_new))
    m_i   = m_new

Followed by a normalized write-back pass. When `causal=True`, columns `col > row_idx`
(within the last 2D slice `x.shape[-2]`) are masked to `-inf` (output `0.0`), and
Pass 1 skips upper-triangle tiles entirely.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def online_softmax_ref(x: torch.Tensor, causal: bool = False) -> torch.Tensor:
    """Exact FP32-accumulated PyTorch reference for safe softmax with optional causal mask.

    Args:
        x: Input logits tensor of shape `[..., S, N]` (or 1D `[N]`). Softmax is computed
           along the last dimension `-1`. When `causal=True`, columns `col > row_idx`
           within each `[S, N]` matrix are masked to `-inf` (output probability `0.0`).
        causal: If True, apply lower-triangular causal masking (`col <= row_idx`).

    Returns:
        Probability tensor of identical shape and dtype as `x`.
    """
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")

    orig_dtype = x.dtype
    if x.numel() == 0:
        return torch.empty_like(x)

    x_f32 = x.to(torch.float32)
    if causal and x.ndim >= 2:
        seq_len, n_cols = x.shape[-2], x.shape[-1]
        row_ids = torch.arange(seq_len, device=x.device).unsqueeze(1)
        col_ids = torch.arange(n_cols, device=x.device).unsqueeze(0)
        causal_mask = col_ids > row_ids
        x_f32 = x_f32.masked_fill(causal_mask, float("-inf"))

    row_max = x_f32.max(dim=-1, keepdim=True).values
    # Guard rows that are completely -inf so (-inf) - (-inf) never produces NaN.
    safe_max = torch.where(torch.isneginf(row_max), torch.zeros_like(row_max), row_max)
    exp_x = torch.exp(x_f32 - safe_max)
    exp_x = torch.where(torch.isneginf(x_f32), torch.zeros_like(exp_x), exp_x)
    denom = exp_x.sum(dim=-1, keepdim=True)
    probs = torch.where(denom > 0.0, exp_x / denom, torch.zeros_like(exp_x))
    return probs.to(orig_dtype)


if HAS_TRITON:

    @triton.jit
    def _online_softmax_fwd_kernel(
        x_ptr,
        y_ptr,
        stride_x_row,
        stride_y_row,
        seq_len,
        N,
        BLOCK_SIZE: tl.constexpr,
        CAUSAL: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)
        row_x_offset = row_idx * stride_x_row
        row_y_offset = row_idx * stride_y_row
        col_offsets = tl.arange(0, BLOCK_SIZE).to(tl.int64)

        causal_row = (row_idx % seq_len).to(tl.int32)
        if CAUSAL:
            # Only columns [0, causal_row] can be unmasked; skip upper-triangle tiles in Pass 1.
            pass1_limit = tl.minimum(N, causal_row + 1)
        else:
            pass1_limit = N

        # Pass 1: Online tiled (m_i, l_i) streaming recurrence
        m_i = -float("inf")
        l_i = 0.0
        for col_start in range(0, pass1_limit, BLOCK_SIZE):
            cols = col_start + col_offsets
            valid = cols < pass1_limit
            x_tile = tl.load(
                x_ptr + row_x_offset + cols,
                mask=valid,
                other=-float("inf"),
            ).to(tl.float32)

            tile_max = tl.max(x_tile, axis=0)
            m_new = tl.maximum(m_i, tile_max)

            safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
            safe_m_diff = tl.where(m_new == -float("inf"), -float("inf"), m_i - m_new)
            alpha = tl.exp(safe_m_diff)
            p_tile = tl.where(valid, tl.exp(x_tile - safe_m_new), 0.0)

            l_i = l_i * alpha + tl.sum(p_tile, axis=0)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        safe_m_final = tl.where(m_i == -float("inf"), 0.0, m_i)

        # Pass 2: Normalized write-back (upper-triangle masked columns written as exact 0.0)
        for col_start in range(0, N, BLOCK_SIZE):
            cols = col_start + col_offsets
            in_bounds = cols < N
            if CAUSAL:
                valid = in_bounds & (cols <= causal_row)
            else:
                valid = in_bounds

            x_tile = tl.load(
                x_ptr + row_x_offset + cols,
                mask=valid,
                other=-float("inf"),
            ).to(tl.float32)
            probs = tl.where(valid, tl.exp(x_tile - safe_m_final) * inv_l, 0.0)
            tl.store(
                y_ptr + row_y_offset + cols,
                probs.to(y_ptr.dtype.element_ty),
                mask=in_bounds,
            )


def _choose_softmax_block_size(n_cols: int, block_size: int | None) -> tuple[int, int]:
    if block_size is not None:
        if block_size <= 0 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
        chosen = block_size
    else:
        # Cap at 2048 so wide sequences (N > 2048) exercise tiled online streaming
        # without spilling registers.
        chosen = min(max(triton.next_power_of_2(max(n_cols, 1)), 128), 2048)
    num_warps = 8 if chosen >= 2048 else 4
    return chosen, num_warps


def online_softmax_triton(
    x: torch.Tensor,
    causal: bool = False,
    block_size: int | None = None,
) -> torch.Tensor:
    """Tiled online safe softmax powered by OpenAI Triton.

    Streams arbitrary row widths `N` (including `N > BLOCK_SIZE` and non-power-of-2
    widths) with FP32 `(m_i, l_i)` accumulation and optional causal masking.
    """
    if not HAS_TRITON:
        raise RuntimeError(
            "Triton is not installed. Install with `pip install 'triton-llm-kernels[cuda]'` "
            "on a CUDA-enabled machine, or call `online_softmax_ref` for CPU/eager execution."
        )
    if not x.is_cuda:
        raise ValueError("Input tensor x must be a CUDA tensor.")
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")

    orig_shape = x.shape
    n_cols = orig_shape[-1]
    seq_len = orig_shape[-2] if x.ndim >= 2 else 1

    x_2d = x.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]
    y = torch.empty_like(x_2d)
    if n_rows == 0 or n_cols == 0:
        return y.view(orig_shape)

    chosen_block, num_warps = _choose_softmax_block_size(n_cols, block_size)

    _online_softmax_fwd_kernel[(n_rows,)](
        x_2d,
        y,
        x_2d.stride(0),
        y.stride(0),
        seq_len,
        n_cols,
        BLOCK_SIZE=chosen_block,
        CAUSAL=causal and (x.ndim >= 2),
        num_warps=num_warps,
    )
    return y.view(orig_shape)
