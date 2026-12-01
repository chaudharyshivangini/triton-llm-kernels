"""First-principles Roofline & Exact Analytical HBM Memory-Traffic Engine.

All byte counts and reduction ratios computed here are **Exact Analytical HBM
Memory-Traffic Models** derived from tensor read/write accounting — NOT simulated
GPU timings. Live GPU latency, effective GB/s, and % Peak MBU are computed ONLY
when measured latency_ms from real CUDA hardware is supplied via `benchmark.py`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch


@dataclass(frozen=True)
class GpuHardwareSpec:
    """Published NVIDIA GPU memory subsystem specifications."""

    sku: str
    arch: str
    vram_gb: int
    memory_type: str
    peak_bandwidth_gbs: float
    match_tokens: tuple[str, ...]


GPU_SKU_CATALOG: tuple[GpuHardwareSpec, ...] = (
    GpuHardwareSpec(
        sku="Tesla T4 16GB",
        arch="SM75 (Turing)",
        vram_gb=16,
        memory_type="GDDR6",
        peak_bandwidth_gbs=320.0,
        match_tokens=("T4",),
    ),
    GpuHardwareSpec(
        sku="NVIDIA L4 24GB",
        arch="SM89 (Ada)",
        vram_gb=24,
        memory_type="GDDR6",
        peak_bandwidth_gbs=300.0,
        match_tokens=("L4",),
    ),
    GpuHardwareSpec(
        sku="A100-SXM4-80GB",
        arch="SM80 (Ampere)",
        vram_gb=80,
        memory_type="HBM2e",
        peak_bandwidth_gbs=2039.0,
        match_tokens=("A100",),
    ),
    GpuHardwareSpec(
        sku="H100-SXM5-80GB",
        arch="SM90 (Hopper)",
        vram_gb=80,
        memory_type="HBM3",
        peak_bandwidth_gbs=3350.0,
        match_tokens=("H100",),
    ),
    GpuHardwareSpec(
        sku="RTX PRO 6000 Blackwell 96GB",
        arch="SM120 (Blackwell)",
        vram_gb=96,
        memory_type="GDDR7",
        peak_bandwidth_gbs=1597.0,
        match_tokens=("RTX PRO 6000", "BLACKWELL", "6000"),
    ),
)


def detect_gpu_spec(gpu_name: str) -> GpuHardwareSpec | None:
    """Match a CUDA device name string against the known NVIDIA GPU SKU catalog."""
    upper = gpu_name.upper()
    for spec in GPU_SKU_CATALOG:
        if any(token in upper for token in spec.match_tokens):
            return spec
    return None


def dtype_element_size(dtype: torch.dtype | str) -> int:
    """Return byte width per scalar element for common LLM floating-point dtypes."""
    if isinstance(dtype, torch.dtype):
        return dtype.itemsize
    key = dtype.lower().strip()
    mapping = {
        "fp32": 4,
        "float32": 4,
        "fp16": 2,
        "float16": 2,
        "bf16": 2,
        "bfloat16": 2,
        "fp8": 1,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype string: {dtype!r}")
    return mapping[key]


@dataclass(frozen=True)
class KernelTrafficAnalysis:
    """Exact analytical HBM byte traffic for one fused kernel vs. unfused PyTorch eager."""

    kernel_key: str
    display_name: str
    shape_label: str
    unfused_eager_bytes: int
    fused_triton_bytes: int
    eager_breakdown: str
    fused_breakdown: str

    @property
    def unfused_eager_mb(self) -> float:
        """Decimal megabytes (10^6 bytes), matching GB/s = 10^9 B/s convention."""
        return self.unfused_eager_bytes / 1e6

    @property
    def fused_triton_mb(self) -> float:
        return self.fused_triton_bytes / 1e6

    @property
    def bytes_saved(self) -> int:
        return self.unfused_eager_bytes - self.fused_triton_bytes

    @property
    def traffic_reduction_ratio(self) -> float:
        return traffic_reduction_ratio(self.unfused_eager_bytes, self.fused_triton_bytes)

    @property
    def pct_traffic_saved(self) -> float:
        if self.unfused_eager_bytes == 0:
            return 0.0
        return 100.0 * (self.bytes_saved / self.unfused_eager_bytes)


def traffic_reduction_ratio(unfused_bytes: int, fused_bytes: int) -> float:
    """Return theoretical memory-traffic reduction factor `unfused_bytes / fused_bytes`."""
    if fused_bytes <= 0:
        raise ValueError(f"fused_bytes must be positive, got {fused_bytes}")
    return float(unfused_bytes) / float(fused_bytes)


def effective_bandwidth_gbs(bytes_moved: int, latency_ms: float) -> float:
    """Compute achieved HBM/GDDR bandwidth in decimal GB/s from measured latency.

    Uses the standard roofline definition:
        effective_bw_gbs = (bytes_moved / 1e9) / (latency_ms / 1e3) = bytes_moved / (latency_ms * 1e6)
    """
    if bytes_moved < 0:
        raise ValueError(f"bytes_moved must be non-negative, got {bytes_moved}")
    if latency_ms <= 0.0:
        raise ValueError(f"latency_ms must be positive, got {latency_ms}")
    return float(bytes_moved) / (latency_ms * 1e6)


def mbu_pct(eff_bw_gbs: float, peak_bw_gbs: float) -> float:
    """Compute Memory Bandwidth Utilization (% Peak MBU)."""
    if eff_bw_gbs < 0.0:
        raise ValueError(f"eff_bw_gbs must be non-negative, got {eff_bw_gbs}")
    if peak_bw_gbs <= 0.0:
        raise ValueError(f"peak_bw_gbs must be positive, got {peak_bw_gbs}")
    return 100.0 * (eff_bw_gbs / peak_bw_gbs)


# ---------------------------------------------------------------------------
# Exact Analytical Byte-Traffic Accounting for All 4 Kernels
# ---------------------------------------------------------------------------


def rmsnorm_residual_traffic(
    m_tokens: int,
    hidden_dim: int,
    element_bytes: int = 2,
) -> KernelTrafficAnalysis:
    """Exact HBM byte accounting for Residual-Add + RMSNorm.

    Unfused PyTorch Eager:
      - Pass 1 (add):      read x + read residual + write x_out        = 3 * M * N * b
      - Pass 2 (RMSNorm):  read x_out (sq) + read x_out (norm)
                           + read weight + write y                     = 3 * M * N * b + N * b
      - Total Unfused = 6 * M * N * b + N * b

    Fused Triton Kernel:
      - Single pass: read x + read residual + read weight
                     + write x_out + write y                           = 4 * M * N * b + N * b
    """
    tensor_bytes = m_tokens * hidden_dim * element_bytes
    weight_bytes = hidden_dim * element_bytes
    unfused = 6 * tensor_bytes + weight_bytes
    fused = 4 * tensor_bytes + weight_bytes
    return KernelTrafficAnalysis(
        kernel_key="rmsnorm_residual",
        display_name="Residual-Add + RMSNorm",
        shape_label=f"M={m_tokens}, D={hidden_dim}",
        unfused_eager_bytes=unfused,
        fused_triton_bytes=fused,
        eager_breakdown="6·M·D·b + D·b (add + 2-read RMSNorm)",
        fused_breakdown="4·M·D·b + D·b (single-pass read x,res,w → write x_out,y)",
    )


def rope_gqa_traffic(
    batch_size: int,
    seq_len: int,
    n_heads_q: int,
    n_heads_kv: int,
    head_dim: int,
    element_bytes: int = 2,
) -> KernelTrafficAnalysis:
    """Exact HBM byte accounting for Single-Launch GQA NeoX RoPE on (Q, K).

    Let M = B * S and E = M * (H_q + H_kv) * D:
    Unfused PyTorch Eager (NeoX split-half or rotate_half run separately for Q & K):
      - 9 * E * b (intermediate half products, add/sub, concat) + 2 * M * (D//2) * b (cos/sin)
    Fused Single-Launch Triton GQA RoPE:
      - 2 * E * b (1 read + 1 write of Q & K) + 2 * M * (D//2) * b (cos/sin table)
    """
    m_tokens = batch_size * seq_len
    total_elems = m_tokens * (n_heads_q + n_heads_kv) * head_dim
    qk_bytes = total_elems * element_bytes
    cos_sin_bytes = 2 * m_tokens * (head_dim // 2) * element_bytes
    unfused = 9 * qk_bytes + cos_sin_bytes
    fused = 2 * qk_bytes + cos_sin_bytes
    return KernelTrafficAnalysis(
        kernel_key="rope_gqa",
        display_name="GQA NeoX RoPE (Q + K)",
        shape_label=f"M={m_tokens}, Hq={n_heads_q}, Hkv={n_heads_kv}, d={head_dim}",
        unfused_eager_bytes=unfused,
        fused_triton_bytes=fused,
        eager_breakdown="9·M·(Hq+Hkv)·d·b + M·d·b (2 launch chains + cat intermediates)",
        fused_breakdown="2·M·(Hq+Hkv)·d·b + M·d·b (single launch Q+K read/write)",
    )


def online_softmax_traffic(
    m_rows: int,
    n_cols: int,
    element_bytes: int = 2,
    causal: bool = True,
) -> KernelTrafficAnalysis:
    """Exact HBM byte accounting for Tiled Online Safe Softmax.

    Unfused PyTorch Eager:
      - Non-causal (max, sub, exp, sum, div): 8 * M * N * b + 2 * M * b
      - Causal (+ masked_fill):               10 * M * N * b + 2 * M * b

    Fused Tiled Online Triton Softmax:
      - Causal: Pass 1 reads lower triangle (~0.5·M·N·b), Pass 2 reads lower
        triangle (~0.5·M·N·b) and writes full output (1.0·M·N·b) => exact 2.0 * M * N * b!
      - Non-causal algorithmic minimum (single-tile / L2-cached Pass 2): 2 * M * N * b
        (strict uncached 2-pass DRAM upper bound when N > L2 is 3 * M * N * b).
    """
    tensor_bytes = m_rows * n_cols * element_bytes
    row_stat_bytes = 2 * m_rows * element_bytes
    if causal:
        unfused = 10 * tensor_bytes + row_stat_bytes
        # Exact lower-triangle element count for square/rectangular causal matrix
        diag = min(m_rows, n_cols)
        lower_tri_elems = diag * (diag + 1) // 2 + max(0, m_rows - n_cols) * n_cols
        # Pass 1 lower-tri read + Pass 2 lower-tri read + Pass 2 full write
        fused = (2 * lower_tri_elems + m_rows * n_cols) * element_bytes
        eager_desc = "10·M·N·b + 2·M·b (causal mask + max/sub/exp/sum/div)"
        fused_desc = "2·lower_tri·b + M·N·b ≈ 2·M·N·b (tiled causal skip + write)"
    else:
        unfused = 8 * tensor_bytes + row_stat_bytes
        fused = 2 * tensor_bytes
        eager_desc = "8·M·N·b + 2·M·b (unfused max/sub/exp/sum/div)"
        fused_desc = "2·M·N·b algorithmic min (3·M·N·b strict uncached 2-pass)"

    mode_tag = "Causal" if causal else "Full"
    return KernelTrafficAnalysis(
        kernel_key="online_softmax",
        display_name=f"Online Softmax ({mode_tag})",
        shape_label=f"M={m_rows}, N={n_cols}",
        unfused_eager_bytes=unfused,
        fused_triton_bytes=fused,
        eager_breakdown=eager_desc,
        fused_breakdown=fused_desc,
    )


def swiglu_traffic(
    m_tokens: int,
    intermediate_size: int,
    element_bytes: int = 2,
) -> KernelTrafficAnalysis:
    """Exact HBM byte accounting for Fused SwiGLU (`SiLU(gate) * up`).

    Unfused PyTorch Eager:
      - Pass 1 (`silu_gate = F.silu(gate)`): read gate + write silu_gate = 2 * M * H * b
      - Pass 2 (`out = silu_gate * up`):     read silu_gate + read up + write out = 3 * M * H * b
      - Total Unfused = 5 * M * H * b

    Fused Triton Kernel:
      - Single pass: read gate + read up + write out = 3 * M * H * b
    """
    tensor_bytes = m_tokens * intermediate_size * element_bytes
    unfused = 5 * tensor_bytes
    fused = 3 * tensor_bytes
    return KernelTrafficAnalysis(
        kernel_key="swiglu",
        display_name="SwiGLU MLP (SiLU · Up)",
        shape_label=f"M={m_tokens}, H={intermediate_size}",
        unfused_eager_bytes=unfused,
        fused_triton_bytes=fused,
        eager_breakdown="5·M·H·b (F.silu materialize + multiply)",
        fused_breakdown="3·M·H·b (single-pass read gate,up → write out)",
    )


def qwen25_32b_analytical_suite(
    m_tokens: int = 2048,
    dtype: str = "bf16",
    causal_softmax: bool = True,
) -> list[KernelTrafficAnalysis]:
    """Compute exact analytical HBM traffic for all 4 kernels on Qwen2.5-32B dimensions.

    Qwen2.5-32B Architecture Parameters:
      - hidden_size (`D`)       = 5120
      - intermediate_size (`H`) = 27648
      - num_attention_heads     = 40 (`H_q`)
      - num_key_value_heads     = 8  (`H_kv`, 5:1 GQA)
      - head_dim (`d`)          = 128
    """
    b = dtype_element_size(dtype)
    return [
        rmsnorm_residual_traffic(m_tokens=m_tokens, hidden_dim=5120, element_bytes=b),
        rope_gqa_traffic(
            batch_size=1,
            seq_len=m_tokens,
            n_heads_q=40,
            n_heads_kv=8,
            head_dim=128,
            element_bytes=b,
        ),
        online_softmax_traffic(
            m_rows=m_tokens,
            n_cols=m_tokens,
            element_bytes=b,
            causal=causal_softmax,
        ),
        swiglu_traffic(m_tokens=m_tokens, intermediate_size=27648, element_bytes=b),
    ]


def generate_analytical_hbm_chart(
    out_path: str | Path,
    m_tokens: int = 2048,
    dtype: str = "bf16",
) -> Path:
    """Render dark-slate 180-DPI Exact Analytical HBM Traffic Reduction chart."""
    import os

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    analyses = qwen25_32b_analytical_suite(m_tokens=m_tokens, dtype=dtype, causal_softmax=True)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    bg_fig = "#0f172a"
    bg_ax = "#1e293b"
    fg_main = "#f8fafc"
    fg_muted = "#94a3b8"
    grid_color = "#334155"
    eager_color = "#f97316"  # warm coral-orange
    fused_color = "#22d3ee"  # electric cyan
    ratio_color = "#34d399"  # emerald green

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(15.2, 6.4),
        dpi=180,
        gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.42},
    )
    fig.patch.set_facecolor(bg_fig)

    compact_labels = {
        "rmsnorm_residual": f"Residual +\nRMSNorm\n(D=5120)",
        "rope_gqa": f"GQA NeoX\nRoPE (Q+K)\n(Hq=40, Hkv=8, d=128)",
        "online_softmax": f"Online Softmax\n(Causal)\n(M=N={m_tokens})",
        "swiglu": f"SwiGLU MLP\n(SiLU · Up)\n(H=27648)",
    }
    labels = [compact_labels.get(a.kernel_key, f"{a.display_name}\n({a.shape_label})") for a in analyses]
    eager_mb = [a.unfused_eager_mb for a in analyses]
    fused_mb = [a.fused_triton_mb for a in analyses]
    ratios = [a.traffic_reduction_ratio for a in analyses]
    pct_saved = [a.pct_traffic_saved for a in analyses]

    # --- Panel 1: Grouped Bar Chart (MB moved) ---
    ax1.set_facecolor(bg_ax)
    x = np.arange(len(analyses))
    width = 0.36

    bars_eager = ax1.bar(
        x - width / 2,
        eager_mb,
        width=width,
        label="Unfused PyTorch Eager",
        color=eager_color,
        edgecolor="#fb923c",
        linewidth=0.8,
        zorder=3,
    )
    bars_fused = ax1.bar(
        x + width / 2,
        fused_mb,
        width=width,
        label="Fused Triton Kernel",
        color=fused_color,
        edgecolor="#67e8f9",
        linewidth=0.8,
        zorder=3,
    )

    max_mb = max(eager_mb)
    ax1.set_ylim(0, max_mb * 1.24)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color=fg_main, fontsize=8.8)
    ax1.set_ylabel("Exact HBM Traffic Moved (MB, 10⁶ Bytes)", color=fg_main, fontsize=10, fontweight="bold")
    ax1.set_title(
        "HBM Bytes Moved per Call (Lower is Better)",
        color=fg_main,
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax1.grid(axis="y", color=grid_color, linestyle="--", linewidth=0.7, alpha=0.7, zorder=0)
    ax1.tick_params(axis="y", colors=fg_muted, labelsize=9)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax1.spines[spine].set_color(grid_color)

    for bar in bars_eager:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + max_mb * 0.02,
            f"{h:.1f} MB",
            ha="center",
            va="bottom",
            color="#fdba74",
            fontsize=8.3,
            fontweight="bold",
        )
    for bar in bars_fused:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + max_mb * 0.02,
            f"{h:.1f} MB",
            ha="center",
            va="bottom",
            color="#a5f3fc",
            fontsize=8.3,
            fontweight="bold",
        )

    leg = ax1.legend(
        loc="upper left",
        frameon=True,
        facecolor=bg_fig,
        edgecolor=grid_color,
        fontsize=9.2,
    )
    for text in leg.get_texts():
        text.set_color(fg_main)

    # --- Panel 2: Horizontal Bar Chart (Traffic Reduction Factor) ---
    ax2.set_facecolor(bg_ax)
    y_pos = np.arange(len(analyses))
    short_labels = [a.display_name for a in analyses]

    bars_ratio = ax2.barh(
        y_pos,
        ratios,
        height=0.52,
        color=ratio_color,
        edgecolor="#6ee7b7",
        linewidth=0.8,
        zorder=3,
    )
    ax2.invert_yaxis()
    max_ratio = max(ratios)
    ax2.set_xlim(0, max_ratio * 1.42)
    ax2.axvline(1.0, color=fg_muted, linestyle=":", linewidth=1.1, zorder=2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_labels, color=fg_main, fontsize=9.2, fontweight="bold")
    ax2.set_xlabel("Analytical Traffic Reduction Factor (Unfused / Fused)", color=fg_main, fontsize=9.8, fontweight="bold")
    ax2.set_title(
        "Theoretical Memory-Bound Ceiling",
        color=fg_main,
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax2.grid(axis="x", color=grid_color, linestyle="--", linewidth=0.7, alpha=0.7, zorder=0)
    ax2.tick_params(axis="x", colors=fg_muted, labelsize=9)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax2.spines[spine].set_color(grid_color)

    for bar, ratio, pct in zip(bars_ratio, ratios, pct_saved):
        w = bar.get_width()
        ax2.text(
            w + max_ratio * 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{ratio:.2f}×  (-{pct:.1f}%)",
            ha="left",
            va="center",
            color="#a7f3d0",
            fontsize=9.2,
            fontweight="bold",
        )

    total_eager = sum(eager_mb)
    total_fused = sum(fused_mb)
    total_ratio = total_eager / total_fused
    fig.suptitle(
        f"Qwen2.5-32B ({dtype.upper()}, M={m_tokens} tokens) — Kernel Fusion HBM Traffic Analysis",
        color=fg_main,
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.905,
        f"Exact Analytical HBM Bytes Moved (First-Principles Roofline Model — No Simulated GPU Timings)  |  "
        f"Combined: {total_eager:,.1f} MB → {total_fused:,.1f} MB ({total_ratio:.2f}× reduction)",
        ha="center",
        color=fg_muted,
        fontsize=9.3,
    )
    fig.subplots_adjust(top=0.81, bottom=0.18, left=0.065, right=0.97)
    fig.savefig(out, dpi=180, facecolor=bg_fig)
    plt.close(fig)
    return out


def format_analytical_markdown_table(
    analyses: list[KernelTrafficAnalysis],
) -> str:
    """Format analytical memory-traffic results as a clean Markdown table."""
    lines = [
        "| Kernel | Qwen2.5-32B Shape (BF16) | Unfused Eager (MB) | Fused Triton (MB) | Reduction | Bytes Saved |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for a in analyses:
        lines.append(
            f"| **{a.display_name}** | `{a.shape_label}` | `{a.unfused_eager_mb:.2f}` | "
            f"`{a.fused_triton_mb:.2f}` | **`{a.traffic_reduction_ratio:.2f}×`** | `-{a.pct_traffic_saved:.1f}%` |"
        )
    tot_eager = sum(a.unfused_eager_bytes for a in analyses)
    tot_fused = sum(a.fused_triton_bytes for a in analyses)
    tot_ratio = traffic_reduction_ratio(tot_eager, tot_fused)
    tot_saved = 100.0 * (tot_eager - tot_fused) / tot_eager
    lines.append(
        f"| **Combined (1× each op)** | `M=2048, BF16` | **`{tot_eager / 1e6:.2f}`** | "
        f"**`{tot_fused / 1e6:.2f}`** | **`{tot_ratio:.2f}×`** | **`-{tot_saved:.1f}%`** |"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print Exact Analytical HBM Memory-Traffic Roofline analysis & generate chart."
    )
    parser.add_argument("--tokens", type=int, default=2048, help="Token count M (default: 2048)")
    parser.add_argument("--dtype", type=str, default="bf16", choices=("bf16", "fp16", "fp32"))
    parser.add_argument(
        "--out-chart",
        type=str,
        default="docs/assets/analytical_hbm_traffic_reduction.png",
        help="Path to write analytical HBM traffic PNG chart.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Print analytical tables only without rendering PNG chart.",
    )
    args = parser.parse_args(argv)

    analyses = qwen25_32b_analytical_suite(m_tokens=args.tokens, dtype=args.dtype)
    print(f"=== Exact Analytical HBM Traffic Analysis (Qwen2.5-32B, {args.dtype.upper()}, M={args.tokens}) ===")
    print(format_analytical_markdown_table(analyses))
    print("\n=== NVIDIA GPU Hardware Roofline SKU Catalog ===")
    for spec in GPU_SKU_CATALOG:
        print(
            f"  - {spec.sku:30s} | {spec.arch:18s} | {spec.vram_gb:2d} GB {spec.memory_type:5s} | "
            f"Peak BW: {spec.peak_bandwidth_gbs:7.1f} GB/s"
        )
    if not args.no_plot:
        saved = generate_analytical_hbm_chart(args.out_chart, m_tokens=args.tokens, dtype=args.dtype)
        print(f"\nSaved analytical chart -> {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
