"""Fused OpenAI Triton GPU kernels and exact FP32-accumulated PyTorch references."""

from .online_softmax import HAS_TRITON, online_softmax_ref, online_softmax_triton
from .rmsnorm_residual import rmsnorm_residual_ref, rmsnorm_residual_triton
from .rope import precompute_cos_sin, rope_gqa_ref, rope_gqa_triton
from .swiglu import swiglu_ref, swiglu_triton

__all__ = [
    "HAS_TRITON",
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
