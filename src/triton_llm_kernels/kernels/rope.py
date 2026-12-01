"""Fused Single-Launch GQA NeoX Rotary Position Embedding (RoPE) Triton kernel.

Uses the Llama-3 / Qwen2.5 GPT-NeoX half-rotation convention:
    x1   = x[..., :D // 2]
    x2   = x[..., D // 2:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin

Unlike unfused PyTorch RoPE (which launches separate slice/cat/mul/add kernels for
Q and K and materializes multiple intermediate `[B, S, H, D]` buffers in HBM), this
kernel rotates BOTH `Q [B, S, H_q, D]` and `K [B, S, H_kv, D]` with asymmetric GQA
head counts (`H_q != H_kv`) in a **single Triton kernel launch** over
`grid = (B * S, H_q + H_kv)`.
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


def precompute_cos_sin(
    seq_len: int,
    head_dim: int,
    theta: float = 1_000_000.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute NeoX RoPE cosine/sine frequency tables of shape `[seq_len, head_dim // 2]`.

    Default `theta=1_000_000.0` matches Qwen2.5 / Llama-3.1 extended-context RoPE.
    """
    if seq_len < 0:
        raise ValueError(f"seq_len must be non-negative, got {seq_len}")
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")

    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def _validate_rope_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor | None,
) -> tuple[int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(
            f"q and k must be 4D [B, S, H, D], got q={tuple(q.shape)}, k={tuple(k.shape)}"
        )
    bsz, seq_len, n_heads_q, head_dim = q.shape
    k_bsz, k_seq, n_heads_kv, k_dim = k.shape
    if (bsz, seq_len, head_dim) != (k_bsz, k_seq, k_dim):
        raise ValueError(
            f"q and k must share (B, S, D), got q={tuple(q.shape)} vs k={tuple(k.shape)}"
        )
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    half_dim = head_dim // 2
    if cos.ndim != 2 or sin.ndim != 2 or cos.shape != sin.shape:
        raise ValueError(
            f"cos and sin must be matching 2D [S_max, D//2] tables, got cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )
    if cos.shape[1] != half_dim:
        raise ValueError(
            f"cos/sin second dim must equal head_dim // 2 ({half_dim}), got {cos.shape[1]}"
        )
    if positions is None:
        if cos.shape[0] < seq_len:
            raise ValueError(
                f"cos/sin table length {cos.shape[0]} is shorter than seq_len {seq_len}"
            )
    else:
        if positions.ndim == 1 and positions.shape[0] != seq_len:
            raise ValueError(f"1D positions must have length S={seq_len}, got {positions.shape[0]}")
        elif positions.ndim == 2 and positions.shape != (bsz, seq_len):
            raise ValueError(
                f"2D positions must have shape (B, S)=({bsz}, {seq_len}), got {tuple(positions.shape)}"
            )
        elif positions.ndim not in (1, 2):
            raise ValueError(f"positions must be 1D [S] or 2D [B, S], got shape {tuple(positions.shape)}")
    return bsz, seq_len, n_heads_q, n_heads_kv, head_dim


def rope_gqa_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-accumulated PyTorch reference for GQA NeoX RoPE on `(Q, K)`.

    Args:
        q: Query tensor of shape `[B, S, H_q, D]`.
        k: Key tensor of shape `[B, S, H_kv, D]` (`H_kv` may differ from `H_q`).
        cos: Cosine frequency table `[S_max, D // 2]`.
        sin: Sine frequency table `[S_max, D // 2]`.
        positions: Optional integer position indices `[S]` or `[B, S]`.

    Returns:
        Tuple `(q_rot, k_rot)` in original `q.dtype` / `k.dtype`.
    """
    bsz, seq_len, _, _, head_dim = _validate_rope_inputs(q, k, cos, sin, positions)
    half_dim = head_dim // 2

    if positions is None:
        cos_sel = cos[:seq_len].to(torch.float32).unsqueeze(0).unsqueeze(2)  # [1, S, 1, D//2]
        sin_sel = sin[:seq_len].to(torch.float32).unsqueeze(0).unsqueeze(2)
    else:
        pos_long = positions.to(torch.long)
        if pos_long.ndim == 1:
            cos_sel = cos[pos_long].to(torch.float32).unsqueeze(0).unsqueeze(2)
            sin_sel = sin[pos_long].to(torch.float32).unsqueeze(0).unsqueeze(2)
        else:
            cos_sel = cos[pos_long].to(torch.float32).unsqueeze(2)  # [B, S, 1, D//2]
            sin_sel = sin[pos_long].to(torch.float32).unsqueeze(2)

    q_f32 = q.to(torch.float32)
    q1, q2 = q_f32[..., :half_dim], q_f32[..., half_dim:]
    q_rot = torch.cat((q1 * cos_sel - q2 * sin_sel, q2 * cos_sel + q1 * sin_sel), dim=-1)

    k_f32 = k.to(torch.float32)
    k1, k2 = k_f32[..., :half_dim], k_f32[..., half_dim:]
    k_rot = torch.cat((k1 * cos_sel - k2 * sin_sel, k2 * cos_sel + k1 * sin_sel), dim=-1)

    return q_rot.to(q.dtype), k_rot.to(k.dtype)


if HAS_TRITON:

    @triton.jit
    def _rope_gqa_fwd_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        pos_ptr,
        q_out_ptr,
        k_out_ptr,
        stride_qb,
        stride_qs,
        stride_qh,
        stride_kb,
        stride_ks,
        stride_kh,
        stride_qob,
        stride_qos,
        stride_qoh,
        stride_kob,
        stride_kos,
        stride_koh,
        stride_cos_s,
        stride_sin_s,
        S,
        H_q,
        HALF_D: tl.constexpr,
        HALF_D_BLOCK: tl.constexpr,
        HAS_POSITIONS: tl.constexpr,
    ):
        tok_idx = tl.program_id(0).to(tl.int64)
        head_pid = tl.program_id(1).to(tl.int64)

        b_idx = tok_idx // S
        s_idx = tok_idx % S
        if HAS_POSITIONS:
            pos_idx = tl.load(pos_ptr + tok_idx).to(tl.int64)
        else:
            pos_idx = s_idx

        d_offsets = tl.arange(0, HALF_D_BLOCK).to(tl.int64)
        mask = d_offsets < HALF_D

        cos_val = tl.load(
            cos_ptr + pos_idx * stride_cos_s + d_offsets,
            mask=mask,
            other=1.0,
        ).to(tl.float32)
        sin_val = tl.load(
            sin_ptr + pos_idx * stride_sin_s + d_offsets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)

        # Uniform CTA-wide branch: head_pid < H_q rotates Q, else rotates K.
        if head_pid < H_q:
            h_idx = head_pid
            in_base = b_idx * stride_qb + s_idx * stride_qs + h_idx * stride_qh
            out_base = b_idx * stride_qob + s_idx * stride_qos + h_idx * stride_qoh

            x1 = tl.load(q_ptr + in_base + d_offsets, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(q_ptr + in_base + HALF_D + d_offsets, mask=mask, other=0.0).to(tl.float32)

            out1 = x1 * cos_val - x2 * sin_val
            out2 = x2 * cos_val + x1 * sin_val

            tl.store(
                q_out_ptr + out_base + d_offsets,
                out1.to(q_out_ptr.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                q_out_ptr + out_base + HALF_D + d_offsets,
                out2.to(q_out_ptr.dtype.element_ty),
                mask=mask,
            )
        else:
            h_idx = head_pid - H_q
            in_base = b_idx * stride_kb + s_idx * stride_ks + h_idx * stride_kh
            out_base = b_idx * stride_kob + s_idx * stride_kos + h_idx * stride_koh

            x1 = tl.load(k_ptr + in_base + d_offsets, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(k_ptr + in_base + HALF_D + d_offsets, mask=mask, other=0.0).to(tl.float32)

            out1 = x1 * cos_val - x2 * sin_val
            out2 = x2 * cos_val + x1 * sin_val

            tl.store(
                k_out_ptr + out_base + d_offsets,
                out1.to(k_out_ptr.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                k_out_ptr + out_base + HALF_D + d_offsets,
                out2.to(k_out_ptr.dtype.element_ty),
                mask=mask,
            )


def rope_gqa_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-launch GQA NeoX RoPE on `(Q, K)` powered by OpenAI Triton.

    Launches a single 2D grid `(B * S, H_q + H_kv)` so both Q and K heads are rotated
    in one kernel launch with zero intermediate HBM materialization.
    """
    if not HAS_TRITON:
        raise RuntimeError(
            "Triton is not installed. Install with `pip install 'triton-llm-kernels[cuda]'` "
            "on a CUDA-enabled machine, or call `rope_gqa_ref` for CPU/eager execution."
        )
    if not (q.is_cuda and k.is_cuda and cos.is_cuda and sin.is_cuda):
        raise ValueError("q, k, cos, and sin must all be CUDA tensors.")
    if positions is not None and not positions.is_cuda:
        raise ValueError("positions must be a CUDA tensor when provided.")

    bsz, seq_len, n_heads_q, n_heads_kv, head_dim = _validate_rope_inputs(
        q, k, cos, sin, positions
    )
    half_dim = head_dim // 2

    q_c = q.contiguous()
    k_c = k.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()

    q_out = torch.empty_like(q_c)
    k_out = torch.empty_like(k_c)
    total_tokens = bsz * seq_len
    total_heads = n_heads_q + n_heads_kv
    if total_tokens == 0 or total_heads == 0:
        return q_out, k_out

    if positions is not None:
        if positions.ndim == 1:
            pos_flat = positions.unsqueeze(0).expand(bsz, seq_len).contiguous().view(-1)
        else:
            pos_flat = positions.contiguous().view(-1)
        has_positions = True
    else:
        pos_flat = cos_c  # Unused valid CUDA pointer when HAS_POSITIONS=False
        has_positions = False

    half_d_block = triton.next_power_of_2(half_dim)
    num_warps = 2 if half_d_block <= 64 else (4 if half_d_block <= 256 else 8)

    _rope_gqa_fwd_kernel[(total_tokens, total_heads)](
        q_c,
        k_c,
        cos_c,
        sin_c,
        pos_flat,
        q_out,
        k_out,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        k_out.stride(0),
        k_out.stride(1),
        k_out.stride(2),
        cos_c.stride(0),
        sin_c.stride(0),
        seq_len,
        n_heads_q,
        HALF_D=half_dim,
        HALF_D_BLOCK=half_d_block,
        HAS_POSITIONS=has_positions,
        num_warps=num_warps,
    )
    return q_out, k_out
