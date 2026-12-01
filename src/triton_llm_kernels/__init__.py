"""triton_llm_kernels — Fused Triton GPU kernels & roofline analysis for LLM inference."""

from .kernels import (
    HAS_TRITON,
    online_softmax_ref,
    online_softmax_triton,
    precompute_cos_sin,
    rmsnorm_residual_ref,
    rmsnorm_residual_triton,
    rope_gqa_ref,
    rope_gqa_triton,
    swiglu_ref,
    swiglu_triton,
)

__version__ = "0.1.0"

__all__ = [
    "HAS_TRITON",
    "__version__",
    "online_softmax_ref",
    "online_softmax_triton",
    "precompute_cos_sin",
    "rmsnorm_residual_ref",
    "rmsnorm_residual_triton",
    "rope_gqa_ref",
    "rope_gqa_triton",
    "swiglu_ref",
    "swiglu_triton",
]
