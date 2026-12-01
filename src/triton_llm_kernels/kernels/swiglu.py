"""Fused SwiGLU MLP Activation (`SiLU(gate) * up`) Triton GPU kernel and reference.

In Llama-3 / Qwen2.5 FFN blocks, the MLP intermediate width is large (e.g. `27,648`
for Qwen2.5-32B). Unfused PyTorch eager (`F.silu(gate) * up`) writes the full
`[M, intermediate_size]` `silu(gate)` tensor to HBM and immediately reads it back
to multiply by `up` (`5 * M * H * b` bytes moved). This fused 1D vectorized Triton
kernel computes `gate * (1 / (1 + exp(-gate))) * up` in FP32 registers in one pass
(`3 * M * H * b` bytes moved — an exact `1.667x` / `-40.0%` HBM traffic reduction).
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


def swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Exact FP32-accumulated PyTorch reference for SwiGLU (`SiLU(gate) * up`).

    Args:
        gate: Gate projection tensor of arbitrary shape `[..., H]`.
        up: Up projection tensor of identical shape `[..., H]`.

    Returns:
        Activated tensor `SiLU(gate) * up` in `gate.dtype`.
    """
    if gate.shape != up.shape:
        raise ValueError(
            f"gate and up must have identical shapes, got {tuple(gate.shape)} vs {tuple(up.shape)}"
        )
    orig_dtype = gate.dtype
    g_f32 = gate.to(torch.float32)
    u_f32 = up.to(torch.float32)
    sigmoid_g = 1.0 / (1.0 + torch.exp(-g_f32))
    out_f32 = (g_f32 * sigmoid_g) * u_f32
    return out_f32.to(orig_dtype)


if HAS_TRITON:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
            triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
            triton.Config({"BLOCK_SIZE": 4096}, num_warps=8),
        ],
        key=["n_elements"],
    )
    @triton.jit
    def _swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offsets < n_elements

        g_f32 = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        u_f32 = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        sigmoid_g = 1.0 / (1.0 + tl.exp(-g_f32))
        out_f32 = (g_f32 * sigmoid_g) * u_f32

        tl.store(
            out_ptr + offsets,
            out_f32.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def swiglu_triton(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused autotuned SwiGLU (`SiLU(gate) * up`) powered by OpenAI Triton.

    Uses 1D vectorized `tl.int64` indexing autotuned across `BLOCK_SIZE in (1024, 2048, 4096)`
    with FP32 sigmoid accumulation.
    """
    if not HAS_TRITON:
        raise RuntimeError(
            "Triton is not installed. Install with `pip install 'triton-llm-kernels[cuda]'` "
            "on a CUDA-enabled machine, or call `swiglu_ref` for CPU/eager execution."
        )
    if not (gate.is_cuda and up.is_cuda):
        raise ValueError("gate and up must both be CUDA tensors.")
    if gate.shape != up.shape:
        raise ValueError(
            f"gate and up must have identical shapes, got {tuple(gate.shape)} vs {tuple(up.shape)}"
        )
    if gate.dtype != up.dtype:
        raise ValueError(f"gate and up must have matching dtypes, got {gate.dtype} vs {up.dtype}")

    gate_c = gate.contiguous()
    up_c = up.contiguous()
    out = torch.empty_like(gate_c)
    n_elements = gate_c.numel()
    if n_elements == 0:
        return out

    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _swiglu_fwd_kernel[grid](
        gate_c,
        up_c,
        out,
        n_elements,
    )
    return out
