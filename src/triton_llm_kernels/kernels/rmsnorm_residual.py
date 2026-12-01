"""Fused Residual-Add + RMSNorm Triton GPU kernel and exact PyTorch reference.

Computes in a single HBM pass:
    x_out = x + residual
    y     = (x_out / sqrt(mean(x_out^2, dim=-1) + eps)) * weight

By keeping the intermediate residual sum `x_out` resident in on-chip SRAM / FP32
registers while computing RMSNorm, this kernel eliminates the redundant write+read
round-trip of `[M, N]` to HBM performed by unfused PyTorch eager execution
(reducing HBM tensor traffic from 6*M*N*b + N*b to 4*M*N*b + N*b, ~1.50x reduction).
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

MAX_RMSNORM_HIDDEN_DIM = 16384


def rmsnorm_residual_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-accumulated PyTorch reference for fused Residual-Add + RMSNorm.

    Args:
        x: Input activation tensor of shape `[..., N]`.
        residual: Residual stream tensor of identical shape `[..., N]`.
        weight: Learnable RMSNorm scale vector of shape `[N]`.
        eps: Numerical stability epsilon added to mean squared value.

    Returns:
        Tuple `(y, x_out)` where `x_out = x + residual` and `y = RMSNorm(x_out, weight, eps)`,
        both cast back to `x.dtype`.
    """
    if x.shape != residual.shape:
        raise ValueError(
            f"x and residual must have identical shapes, got {tuple(x.shape)} vs {tuple(residual.shape)}"
        )
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")
    hidden_dim = x.shape[-1]
    if weight.ndim != 1 or weight.shape[0] != hidden_dim:
        raise ValueError(
            f"weight must be 1D of length {hidden_dim}, got shape {tuple(weight.shape)}"
        )
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")

    orig_dtype = x.dtype
    x_out_f32 = x.to(torch.float32) + residual.to(torch.float32)
    mean_sq = (x_out_f32 * x_out_f32).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(mean_sq + eps)
    y_f32 = (x_out_f32 * rstd) * weight.to(torch.float32)
    return y_f32.to(orig_dtype), x_out_f32.to(orig_dtype)


if HAS_TRITON:

    @triton.jit
    def _rmsnorm_residual_fwd_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        y_ptr,
        x_out_ptr,
        stride_x_row,
        stride_res_row,
        stride_y_row,
        stride_xout_row,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = cols < N

        x_offsets = row_idx * stride_x_row + cols
        res_offsets = row_idx * stride_res_row + cols
        y_offsets = row_idx * stride_y_row + cols
        xout_offsets = row_idx * stride_xout_row + cols

        x_val = tl.load(x_ptr + x_offsets, mask=mask, other=0.0).to(tl.float32)
        res_val = tl.load(res_ptr + res_offsets, mask=mask, other=0.0).to(tl.float32)
        w_val = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        x_sum = x_val + res_val
        tl.store(
            x_out_ptr + xout_offsets,
            x_sum.to(x_out_ptr.dtype.element_ty),
            mask=mask,
        )

        # Padded lanes hold 0.0 so sum(x_sum^2) / N is exact for non-power-of-2 N.
        mean_sq = tl.sum(x_sum * x_sum, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)
        y_val = (x_sum * rstd) * w_val

        tl.store(
            y_ptr + y_offsets,
            y_val.to(y_ptr.dtype.element_ty),
            mask=mask,
        )


def _select_num_warps(block_size: int) -> int:
    if block_size >= 8192:
        return 16
    if block_size >= 2048:
        return 8
    return 4


def rmsnorm_residual_triton(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Residual-Add + RMSNorm powered by OpenAI Triton.

    Requires CUDA tensors and `triton` installed. Supports hidden dimensions up
    to `N = 16384` (including non-power-of-2 widths such as `3584` or `5120`).
    """
    if not HAS_TRITON:
        raise RuntimeError(
            "Triton is not installed. Install with `pip install 'triton-llm-kernels[cuda]'` "
            "on a CUDA-enabled machine, or call `rmsnorm_residual_ref` for CPU/eager execution."
        )
    if not (x.is_cuda and residual.is_cuda and weight.is_cuda):
        raise ValueError("All input tensors (x, residual, weight) must be CUDA tensors.")
    if x.shape != residual.shape:
        raise ValueError(
            f"x and residual must have identical shapes, got {tuple(x.shape)} vs {tuple(residual.shape)}"
        )
    if x.ndim < 1:
        raise ValueError(f"x must have at least 1 dimension, got shape {tuple(x.shape)}")
    hidden_dim = x.shape[-1]
    if hidden_dim > MAX_RMSNORM_HIDDEN_DIM:
        raise ValueError(
            f"Hidden dim N={hidden_dim} exceeds MAX_RMSNORM_HIDDEN_DIM={MAX_RMSNORM_HIDDEN_DIM}."
        )
    if weight.ndim != 1 or weight.shape[0] != hidden_dim:
        raise ValueError(
            f"weight must be 1D of length {hidden_dim}, got shape {tuple(weight.shape)}"
        )
    if not (x.dtype == residual.dtype == weight.dtype):
        raise ValueError(
            f"Dtype mismatch: x={x.dtype}, residual={residual.dtype}, weight={weight.dtype}"
        )
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")

    orig_shape = x.shape
    x_2d = x.contiguous().view(-1, hidden_dim)
    res_2d = residual.contiguous().view(-1, hidden_dim)
    w_1d = weight.contiguous()
    n_rows = x_2d.shape[0]

    y = torch.empty_like(x_2d)
    x_out = torch.empty_like(x_2d)
    if n_rows == 0 or hidden_dim == 0:
        return y.view(orig_shape), x_out.view(orig_shape)

    block_size = triton.next_power_of_2(hidden_dim)
    num_warps = _select_num_warps(block_size)

    _rmsnorm_residual_fwd_kernel[(n_rows,)](
        x_2d,
        res_2d,
        w_1d,
        y,
        x_out,
        x_2d.stride(0),
        res_2d.stride(0),
        y.stride(0),
        x_out.stride(0),
        hidden_dim,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return y.view(orig_shape), x_out.view(orig_shape)
