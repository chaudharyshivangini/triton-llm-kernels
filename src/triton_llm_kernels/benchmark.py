"""Live CUDA GPU Benchmark & Roofline MBU Runner for `triton-llm-kernels`.

Workflow on any CUDA + Triton machine:
  1. Hardware fingerprint & peak HBM/GDDR roofline lookup.
  2. Strict pre-benchmark numerical parity gate (`max_abs_err`, `max_rel_err`,
     `torch.allclose`) for all 4 Triton kernels against PyTorch references.
  3. Microbenchmarking via `triton.testing.do_bench` comparing:
       - PyTorch Eager
       - torch.compile (Inductor)
       - Fused Triton Kernel
     across decode-to-prefill token counts (`M = 1, 32, 128, 512, 2048, 4096`).
  4. Exact Effective GB/s (computed from minimum algorithmic fused bytes so MBU
     is apples-to-apples and never inflated), % Peak MBU, and Speedup vs. Eager.
  5. Outputs JSON telemetry, Markdown report, and dark-slate Roofline PNG charts.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch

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
from .roofline import (
    detect_gpu_spec,
    dtype_element_size,
    effective_bandwidth_gbs,
    mbu_pct,
    online_softmax_traffic,
    rmsnorm_residual_traffic,
    rope_gqa_traffic,
    swiglu_traffic,
)

if HAS_TRITON:
    import triton  # type: ignore[import-not-found]


@dataclass(frozen=True)
class ModelShapeProfile:
    """Transformer layer dimensions for realistic LLM kernel benchmarking."""

    name: str
    hidden_dim: int
    intermediate_size: int
    n_heads_q: int
    n_heads_kv: int
    head_dim: int
    softmax_width: int


MODEL_PROFILES: dict[str, ModelShapeProfile] = {
    "qwen25-32b": ModelShapeProfile(
        name="Qwen2.5-32B",
        hidden_dim=5120,
        intermediate_size=27648,
        n_heads_q=40,
        n_heads_kv=8,
        head_dim=128,
        softmax_width=2048,
    ),
    "llama3-8b": ModelShapeProfile(
        name="Llama-3-8B",
        hidden_dim=4096,
        intermediate_size=14336,
        n_heads_q=32,
        n_heads_kv=8,
        head_dim=128,
        softmax_width=2048,
    ),
}


@dataclass
class ParityRecord:
    kernel: str
    shape: str
    dtype: str
    max_abs_err: float
    max_rel_err: float
    passed: bool


@dataclass
class BenchmarkRow:
    kernel: str
    display_name: str
    m_tokens: int
    shape: str
    dtype: str
    algo_min_bytes: int
    eager_ms: float
    compile_ms: float | None
    triton_ms: float
    eager_gbs: float
    compile_gbs: float | None
    triton_gbs: float
    triton_mbu_pct: float | None
    speedup_vs_eager: float
    speedup_vs_compile: float | None


def _parse_dtype(dtype_name: str, cc_major: int) -> tuple[torch.dtype, str]:
    key = dtype_name.lower().strip()
    if key == "bf16":
        if cc_major < 8:
            print(
                f"[WARN] GPU SM{cc_major}x does not natively support BF16; falling back to FP16.",
                file=sys.stderr,
            )
            return torch.float16, "fp16"
        return torch.bfloat16, "bf16"
    if key == "fp16":
        return torch.float16, "fp16"
    if key == "fp32":
        return torch.float32, "fp32"
    raise ValueError(f"Unsupported dtype: {dtype_name!r}")


def _compute_errors(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.to(torch.float32)
    e = expected.to(torch.float32)
    diff = (a - e).abs()
    max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
    denom = e.abs().clamp_min(1e-6)
    max_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
    return max_abs, max_rel


def verify_all_kernels_parity(
    profile: ModelShapeProfile,
    dtype: torch.dtype,
    dtype_label: str,
    device: torch.device,
) -> list[ParityRecord]:
    """Verify exact numerical equivalence for all 4 Triton kernels before timing."""
    torch.manual_seed(42)
    atol = 1e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-5
    rtol = 1e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-4

    records: list[ParityRecord] = []

    # 1. Residual-Add + RMSNorm (include non-power-of-2 row count)
    m_test = 137
    x = torch.randn((m_test, profile.hidden_dim), device=device, dtype=dtype)
    res = torch.randn((m_test, profile.hidden_dim), device=device, dtype=dtype)
    w = torch.randn((profile.hidden_dim,), device=device, dtype=dtype)
    y_ref, xo_ref = rmsnorm_residual_ref(x, res, w)
    y_tri, xo_tri = rmsnorm_residual_triton(x, res, w)
    err_y_abs, err_y_rel = _compute_errors(y_tri, y_ref)
    err_x_abs, err_x_rel = _compute_errors(xo_tri, xo_ref)
    passed = torch.allclose(y_tri, y_ref, rtol=rtol, atol=atol) and torch.allclose(
        xo_tri, xo_ref, rtol=rtol, atol=atol
    )
    records.append(
        ParityRecord(
            kernel="rmsnorm_residual",
            shape=f"[{m_test}, {profile.hidden_dim}]",
            dtype=dtype_label,
            max_abs_err=max(err_y_abs, err_x_abs),
            max_rel_err=max(err_y_rel, err_x_rel),
            passed=passed,
        )
    )

    # 2. Single-Launch GQA NeoX RoPE
    bsz, seq_len = 2, 137
    q = torch.randn((bsz, seq_len, profile.n_heads_q, profile.head_dim), device=device, dtype=dtype)
    k = torch.randn((bsz, seq_len, profile.n_heads_kv, profile.head_dim), device=device, dtype=dtype)
    cos, sin = precompute_cos_sin(seq_len, profile.head_dim, device=device, dtype=dtype)
    q_ref, k_ref = rope_gqa_ref(q, k, cos, sin)
    q_tri, k_tri = rope_gqa_triton(q, k, cos, sin)
    eq_abs, eq_rel = _compute_errors(q_tri, q_ref)
    ek_abs, ek_rel = _compute_errors(k_tri, k_ref)
    passed = torch.allclose(q_tri, q_ref, rtol=rtol, atol=atol) and torch.allclose(
        k_tri, k_ref, rtol=rtol, atol=atol
    )
    records.append(
        ParityRecord(
            kernel="rope_gqa",
            shape=f"Q[{bsz},{seq_len},{profile.n_heads_q},{profile.head_dim}] K[{bsz},{seq_len},{profile.n_heads_kv},{profile.head_dim}]",
            dtype=dtype_label,
            max_abs_err=max(eq_abs, ek_abs),
            max_rel_err=max(eq_rel, ek_rel),
            passed=passed,
        )
    )

    # 3. Tiled Online Causal Softmax (force multi-tile streaming across non-power-of-2 width)
    s_test, n_test = 137, 1537
    logits = torch.randn((s_test, n_test), device=device, dtype=dtype)
    sm_ref = online_softmax_ref(logits, causal=True)
    sm_tri = online_softmax_triton(logits, causal=True, block_size=256)
    es_abs, es_rel = _compute_errors(sm_tri, sm_ref)
    passed = torch.allclose(sm_tri, sm_ref, rtol=rtol, atol=atol)
    records.append(
        ParityRecord(
            kernel="online_softmax",
            shape=f"[{s_test}, {n_test}] causal (tile=256)",
            dtype=dtype_label,
            max_abs_err=es_abs,
            max_rel_err=es_rel,
            passed=passed,
        )
    )

    # 4. Fused SwiGLU
    gate = torch.randn((m_test, profile.intermediate_size), device=device, dtype=dtype)
    up = torch.randn((m_test, profile.intermediate_size), device=device, dtype=dtype)
    sg_ref = swiglu_ref(gate, up)
    sg_tri = swiglu_triton(gate, up)
    eg_abs, eg_rel = _compute_errors(sg_tri, sg_ref)
    passed = torch.allclose(sg_tri, sg_ref, rtol=rtol, atol=atol)
    records.append(
        ParityRecord(
            kernel="swiglu",
            shape=f"[{m_test}, {profile.intermediate_size}]",
            dtype=dtype_label,
            max_abs_err=eg_abs,
            max_rel_err=eg_rel,
            passed=passed,
        )
    )

    return records


def _bench_ms(fn: Callable[[], Any], warmup: int, rep: int) -> float:
    ms, _, _ = triton.testing.do_bench(fn, warmup=warmup, rep=rep, quantiles=[0.5, 0.2, 0.8])
    return float(ms)


def _try_compile(fn: Callable[..., Any], enable_compile: bool) -> Callable[..., Any] | None:
    if not enable_compile:
        return None
    try:
        return torch.compile(fn)
    except Exception:
        return None


def _bench_optional_compile(
    compiled_fn: Callable[[], Any] | None,
    warmup: int,
    rep: int,
) -> float | None:
    if compiled_fn is None:
        return None
    try:
        # Warm up Inductor compilation once outside timing loop
        compiled_fn()
        torch.cuda.synchronize()
        return _bench_ms(compiled_fn, warmup=warmup, rep=rep)
    except Exception:
        return None


def run_benchmark_suite(
    profile: ModelShapeProfile,
    token_counts: list[int],
    dtype: torch.dtype,
    dtype_label: str,
    peak_bw_gbs: float | None,
    warmup: int = 25,
    rep: int = 100,
    enable_compile: bool = True,
) -> list[BenchmarkRow]:
    """Run live GPU benchmarks across all 4 kernels and token counts."""
    device = torch.device("cuda")
    b = dtype_element_size(dtype)
    rows: list[BenchmarkRow] = []

    compiled_rmsnorm = _try_compile(rmsnorm_residual_ref, enable_compile)
    compiled_rope = _try_compile(rope_gqa_ref, enable_compile)
    compiled_softmax = _try_compile(online_softmax_ref, enable_compile)
    compiled_swiglu = _try_compile(swiglu_ref, enable_compile)

    max_tokens = max(token_counts)
    cos_full, sin_full = precompute_cos_sin(max_tokens, profile.head_dim, device=device, dtype=dtype)
    w_rms = torch.randn((profile.hidden_dim,), device=device, dtype=dtype)

    for m in token_counts:
        # 1. Residual-Add + RMSNorm
        x = torch.randn((m, profile.hidden_dim), device=device, dtype=dtype)
        res = torch.randn((m, profile.hidden_dim), device=device, dtype=dtype)
        traffic = rmsnorm_residual_traffic(m, profile.hidden_dim, element_bytes=b)
        eager_ms = _bench_ms(lambda: rmsnorm_residual_ref(x, res, w_rms), warmup, rep)
        compile_ms = _bench_optional_compile(
            (lambda: compiled_rmsnorm(x, res, w_rms)) if compiled_rmsnorm else None,
            warmup,
            rep,
        )
        triton_ms = _bench_ms(lambda: rmsnorm_residual_triton(x, res, w_rms), warmup, rep)
        rows.append(
            _make_row(
                "rmsnorm_residual",
                "Residual-Add + RMSNorm",
                m,
                f"[{m}, {profile.hidden_dim}]",
                dtype_label,
                traffic.fused_triton_bytes,
                eager_ms,
                compile_ms,
                triton_ms,
                peak_bw_gbs,
            )
        )
        del x, res

        # 2. Single-Launch GQA NeoX RoPE (B=1, S=m)
        q = torch.randn((1, m, profile.n_heads_q, profile.head_dim), device=device, dtype=dtype)
        k = torch.randn((1, m, profile.n_heads_kv, profile.head_dim), device=device, dtype=dtype)
        traffic = rope_gqa_traffic(
            1, m, profile.n_heads_q, profile.n_heads_kv, profile.head_dim, element_bytes=b
        )
        eager_ms = _bench_ms(lambda: rope_gqa_ref(q, k, cos_full, sin_full), warmup, rep)
        compile_ms = _bench_optional_compile(
            (lambda: compiled_rope(q, k, cos_full, sin_full)) if compiled_rope else None,
            warmup,
            rep,
        )
        triton_ms = _bench_ms(lambda: rope_gqa_triton(q, k, cos_full, sin_full), warmup, rep)
        rows.append(
            _make_row(
                "rope_gqa",
                "GQA NeoX RoPE (Q + K)",
                m,
                f"Q[1,{m},{profile.n_heads_q},{profile.head_dim}]+K[{profile.n_heads_kv}]",
                dtype_label,
                traffic.fused_triton_bytes,
                eager_ms,
                compile_ms,
                triton_ms,
                peak_bw_gbs,
            )
        )
        del q, k

        # 3. Tiled Online Causal Softmax ([m, softmax_width])
        n_cols = profile.softmax_width
        logits = torch.randn((m, n_cols), device=device, dtype=dtype)
        traffic = online_softmax_traffic(m, n_cols, element_bytes=b, causal=True)
        eager_ms = _bench_ms(lambda: online_softmax_ref(logits, causal=True), warmup, rep)
        compile_ms = _bench_optional_compile(
            (lambda: compiled_softmax(logits, causal=True)) if compiled_softmax else None,
            warmup,
            rep,
        )
        triton_ms = _bench_ms(lambda: online_softmax_triton(logits, causal=True), warmup, rep)
        rows.append(
            _make_row(
                "online_softmax",
                "Online Softmax (Causal)",
                m,
                f"[{m}, {n_cols}] causal",
                dtype_label,
                traffic.fused_triton_bytes,
                eager_ms,
                compile_ms,
                triton_ms,
                peak_bw_gbs,
            )
        )
        del logits

        # 4. Fused SwiGLU ([m, intermediate_size])
        gate = torch.randn((m, profile.intermediate_size), device=device, dtype=dtype)
        up = torch.randn((m, profile.intermediate_size), device=device, dtype=dtype)
        traffic = swiglu_traffic(m, profile.intermediate_size, element_bytes=b)
        eager_ms = _bench_ms(lambda: swiglu_ref(gate, up), warmup, rep)
        compile_ms = _bench_optional_compile(
            (lambda: compiled_swiglu(gate, up)) if compiled_swiglu else None,
            warmup,
            rep,
        )
        triton_ms = _bench_ms(lambda: swiglu_triton(gate, up), warmup, rep)
        rows.append(
            _make_row(
                "swiglu",
                "SwiGLU MLP (SiLU · Up)",
                m,
                f"[{m}, {profile.intermediate_size}]",
                dtype_label,
                traffic.fused_triton_bytes,
                eager_ms,
                compile_ms,
                triton_ms,
                peak_bw_gbs,
            )
        )
        del gate, up
        torch.cuda.empty_cache()

    return rows


def _make_row(
    kernel: str,
    display_name: str,
    m_tokens: int,
    shape: str,
    dtype_label: str,
    algo_min_bytes: int,
    eager_ms: float,
    compile_ms: float | None,
    triton_ms: float,
    peak_bw_gbs: float | None,
) -> BenchmarkRow:
    eager_gbs = effective_bandwidth_gbs(algo_min_bytes, eager_ms)
    compile_gbs = effective_bandwidth_gbs(algo_min_bytes, compile_ms) if compile_ms else None
    triton_gbs = effective_bandwidth_gbs(algo_min_bytes, triton_ms)
    triton_mbu = mbu_pct(triton_gbs, peak_bw_gbs) if peak_bw_gbs else None
    speedup_eager = eager_ms / triton_ms
    speedup_compile = (compile_ms / triton_ms) if compile_ms else None
    return BenchmarkRow(
        kernel=kernel,
        display_name=display_name,
        m_tokens=m_tokens,
        shape=shape,
        dtype=dtype_label,
        algo_min_bytes=algo_min_bytes,
        eager_ms=eager_ms,
        compile_ms=compile_ms,
        triton_ms=triton_ms,
        eager_gbs=eager_gbs,
        compile_gbs=compile_gbs,
        triton_gbs=triton_gbs,
        triton_mbu_pct=triton_mbu,
        speedup_vs_eager=speedup_eager,
        speedup_vs_compile=speedup_compile,
    )


def render_markdown_report(
    meta: dict[str, Any],
    parity: list[ParityRecord],
    rows: list[BenchmarkRow],
) -> str:
    lines = [
        f"# Live GPU Benchmark Report — {meta['gpu_name']} ({meta['model_profile']}, {meta['dtype'].upper()})",
        "",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **GPU:** `{meta['gpu_name']}` (`SM{meta['cc_major']}{meta['cc_minor']}`, `{meta['vram_gb']:.1f} GB`)",
        f"- **Peak Memory Bandwidth Roofline:** `{meta['peak_bw_gbs']} GB/s`"
        if meta["peak_bw_gbs"]
        else "- **Peak Memory Bandwidth Roofline:** `Unknown SKU`",
        f"- **Software Stack:** `PyTorch {meta['torch_version']}` · `Triton {meta['triton_version']}` · `CUDA {meta['cuda_version']}`",
        "",
        "## 1. Pre-Benchmark Numerical Parity Gate",
        "",
        "| Kernel | Test Shape | Dtype | Max Abs Error | Max Rel Error | Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for p in parity:
        status = "PASS" if p.passed else "FAIL"
        lines.append(
            f"| `{p.kernel}` | `{p.shape}` | `{p.dtype}` | `{p.max_abs_err:.3e}` | `{p.max_rel_err:.3e}` | **{status}** |"
        )

    lines.extend(
        [
            "",
            "## 2. Live `triton.testing.do_bench` Latency, Effective GB/s & % Peak MBU",
            "",
            "> Effective GB/s uses minimum algorithmic fused HBM bytes for all backends (apples-to-apples roofline MBU).",
            "",
            "| Kernel | M Tokens | Eager (ms) | `torch.compile` (ms) | Fused Triton (ms) | Triton Eff. GB/s | % Peak MBU | Speedup vs. Eager |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in rows:
        comp_str = f"{r.compile_ms:.4f}" if r.compile_ms is not None else "n/a"
        mbu_str = f"{r.triton_mbu_pct:.1f}%" if r.triton_mbu_pct is not None else "n/a"
        lines.append(
            f"| **{r.display_name}** | `{r.m_tokens}` | `{r.eager_ms:.4f}` | `{comp_str}` | "
            f"**`{r.triton_ms:.4f}`** | **`{r.triton_gbs:.1f}`** | **`{mbu_str}`** | **`{r.speedup_vs_eager:.2f}×`** |"
        )
    return "\n".join(lines) + "\n"


def render_gpu_roofline_charts(
    meta: dict[str, Any],
    rows: list[BenchmarkRow],
    out_path: Path,
) -> Path:
    """Render dark-slate 2x2 Effective GB/s & Peak MBU roofline charts from live runs."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg_fig = "#0f172a"
    bg_ax = "#1e293b"
    fg_main = "#f8fafc"
    fg_muted = "#94a3b8"
    grid_color = "#334155"

    kernel_order = [
        ("rmsnorm_residual", "Residual-Add + RMSNorm"),
        ("rope_gqa", "GQA NeoX RoPE (Q + K)"),
        ("online_softmax", "Online Softmax (Causal)"),
        ("swiglu", "SwiGLU MLP (SiLU · Up)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=180)
    fig.patch.set_facecolor(bg_fig)
    peak_bw = meta.get("peak_bw_gbs")

    for ax, (k_key, k_title) in zip(axes.flat, kernel_order):
        ax.set_facecolor(bg_ax)
        k_rows = [r for r in rows if r.kernel == k_key]
        xs = [str(r.m_tokens) for r in k_rows]
        x_idx = list(range(len(xs)))

        ax.plot(
            x_idx,
            [r.eager_gbs for r in k_rows],
            marker="o",
            linewidth=2.2,
            color="#f97316",
            label="PyTorch Eager",
        )
        if any(r.compile_gbs is not None for r in k_rows):
            ax.plot(
                x_idx,
                [r.compile_gbs if r.compile_gbs is not None else float("nan") for r in k_rows],
                marker="s",
                linewidth=2.0,
                linestyle="--",
                color="#a78bfa",
                label="torch.compile",
            )
        ax.plot(
            x_idx,
            [r.triton_gbs for r in k_rows],
            marker="^",
            linewidth=2.6,
            color="#22d3ee",
            label="Fused Triton",
        )
        if peak_bw:
            ax.axhline(
                peak_bw,
                color="#34d399",
                linestyle=":",
                linewidth=1.6,
                label=f"Peak Roofline ({peak_bw:.0f} GB/s)",
            )
        ax.set_title(k_title, color=fg_main, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(xs, color=fg_main, fontsize=9)
        ax.set_xlabel("Token Count M (Decode → Prefill)", color=fg_muted, fontsize=9.2)
        ax.set_ylabel("Effective HBM BW (GB/s)", color=fg_main, fontsize=9.5)
        ax.tick_params(axis="y", colors=fg_muted, labelsize=8.8)
        ax.grid(True, color=grid_color, linestyle="--", linewidth=0.7, alpha=0.65)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(grid_color)
        leg = ax.legend(loc="best", frameon=True, facecolor=bg_fig, edgecolor=grid_color, fontsize=8.2)
        for t in leg.get_texts():
            t.set_color(fg_main)

    fig.suptitle(
        f"Live GPU Kernel Roofline — {meta['gpu_name']} ({meta['model_profile']}, {meta['dtype'].upper()})",
        color=fg_main,
        fontsize=14,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.935,
        f"Measured via triton.testing.do_bench  |  PyTorch {meta['torch_version']} · Triton {meta['triton_version']}",
        ha="center",
        color=fg_muted,
        fontsize=9.5,
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=bg_fig)
    plt.close(fig)
    return out_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m triton_llm_kernels.benchmark",
        description=(
            "Verify numerical parity and benchmark Fused Triton LLM kernels vs. "
            "PyTorch Eager & torch.compile on a live CUDA GPU."
        ),
    )
    parser.add_argument(
        "--model-profile",
        type=str,
        default="qwen25-32b",
        choices=tuple(MODEL_PROFILES.keys()),
        help="LLM layer shape profile (default: qwen25-32b).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=("bf16", "fp16", "fp32"),
        help="Activation dtype (default: bf16; auto-falls back to fp16 on SM75/T4).",
    )
    parser.add_argument(
        "--tokens",
        type=str,
        default="1,32,128,512,2048,4096",
        help="Comma-separated decode-to-prefill token counts M (default: 1,32,128,512,2048,4096).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Directory to write benchmark JSON, Markdown report, and MBU PNG chart.",
    )
    parser.add_argument("--warmup", type=int, default=25, help="do_bench warmup ms (default: 25).")
    parser.add_argument("--rep", type=int, default=100, help="do_bench repetition ms (default: 100).")
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Skip torch.compile baseline (faster runs on constrained GPUs).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not torch.cuda.is_available() or not HAS_TRITON:
        missing = []
        if not torch.cuda.is_available():
            missing.append("CUDA GPU (`torch.cuda.is_available() == False`)")
        if not HAS_TRITON:
            missing.append("OpenAI Triton (`pip install 'triton-llm-kernels[cuda]'`)")
        print(
            "ERROR: Live GPU benchmark requires a CUDA GPU and OpenAI Triton.\n"
            f"Missing: {', '.join(missing)}.\n\n"
            "Options:\n"
            "  1. Run exact analytical HBM roofline analysis on CPU:\n"
            "     python3 -m triton_llm_kernels.roofline\n"
            "  2. Run the 1-click Google Colab GPU benchmark notebook:\n"
            "     notebooks/Triton_LLM_Kernels_GPU_Benchmark.ipynb",
            file=sys.stderr,
        )
        return 2

    profile = MODEL_PROFILES[args.model_profile]
    token_counts = [int(t.strip()) for t in args.tokens.split(",") if t.strip()]
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_spec = detect_gpu_spec(gpu_name)
    peak_bw = gpu_spec.peak_bandwidth_gbs if gpu_spec else None

    dtype, dtype_label = _parse_dtype(args.dtype, cc_major)
    device = torch.device("cuda")

    print(
        f"[triton-llm-kernels] GPU: {gpu_name} (SM{cc_major}{cc_minor}, {vram_gb:.1f} GB, "
        f"Peak BW: {peak_bw if peak_bw else 'Unknown'} GB/s) | Profile: {profile.name} | Dtype: {dtype_label}"
    )

    print("[1/3] Running pre-benchmark numerical parity gate...")
    parity = verify_all_kernels_parity(profile, dtype, dtype_label, device)
    for rec in parity:
        status = "PASS" if rec.passed else "FAIL"
        print(
            f"  - {rec.kernel:18s} {rec.shape:32s} | max_abs={rec.max_abs_err:.3e} "
            f"max_rel={rec.max_rel_err:.3e} [{status}]"
        )
    if not all(rec.passed for rec in parity):
        print("ERROR: Numerical parity gate FAILED; aborting benchmark.", file=sys.stderr)
        return 1

    print(f"[2/3] Running triton.testing.do_bench across M={token_counts}...")
    rows = run_benchmark_suite(
        profile=profile,
        token_counts=token_counts,
        dtype=dtype,
        dtype_label=dtype_label,
        peak_bw_gbs=peak_bw,
        warmup=args.warmup,
        rep=args.rep,
        enable_compile=not args.skip_compile,
    )

    meta = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gpu_name": gpu_name,
        "gpu_sku_matched": gpu_spec.sku if gpu_spec else None,
        "cc_major": cc_major,
        "cc_minor": cc_minor,
        "vram_gb": round(vram_gb, 2),
        "peak_bw_gbs": peak_bw,
        "model_profile": profile.name,
        "dtype": dtype_label,
        "token_counts": token_counts,
        "torch_version": torch.__version__,
        "triton_version": getattr(triton, "__version__", "unknown"),
        "cuda_version": torch.version.cuda,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark_results.json"
    md_path = out_dir / "BENCHMARK_REPORT.md"
    png_path = out_dir / "gpu_mbu_and_speedup.png"

    payload = {
        "metadata": meta,
        "parity": [asdict(p) for p in parity],
        "benchmarks": [asdict(r) for r in rows],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report_md = render_markdown_report(meta, parity, rows)
    md_path.write_text(report_md, encoding="utf-8")
    render_gpu_roofline_charts(meta, rows, png_path)

    print(f"[3/3] Saved artifacts:\n  - {json_path}\n  - {md_path}\n  - {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
