# `triton-llm-kernels` — Fused OpenAI Triton GPU Kernels & Roofline Suite for LLM Inference

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![OpenAI Triton 3.x](https://img.shields.io/badge/kernels-OpenAI%20Triton%203.x-00b4d8.svg)](src/triton_llm_kernels/kernels/)
[![PyTorch 2.x](https://img.shields.io/badge/reference-PyTorch%202.x-ee4c2c.svg)](src/triton_llm_kernels/kernels/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI Ready](https://img.shields.io/badge/tests-CPU%20%2B%20CUDA%20Parity-brightgreen.svg)](tests/test_kernels_and_roofline.py)

**Production-grade fused OpenAI Triton GPU kernels** for the memory-bandwidth-bound non-GEMM operators of modern Transformer decoders (`Llama-3`, `Qwen2.5`), paired with a **first-principles HBM roofline engine**, **strict FP32-accumulated PyTorch reference parity tests**, and a **1-click Google Colab CUDA benchmarking harness**.

> **Portfolio Architecture — Layer 1 of 3 (Full-Stack LLM Inference Systems):**
> 1. **Layer 1 — GPU Kernel Fusion & Memory Hierarchy (This Repo):** [`triton-llm-kernels`](src/triton_llm_kernels/kernels/) — Eliminating redundant HBM round-trips inside Transformer layer ops (`Residual+RMSNorm`, `Single-Launch GQA NeoX RoPE`, `Tiled Online Causal Softmax`, `Autotuned SwiGLU`).
> 2. **Layer 2 — Single-Node Serving Engine & Roofline:** [`vllm-blackwell-inference-bench`](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench) — Empirical vLLM roofline (`MBU`/`MFU`), FP8 quantization, Chunked Prefill, APC, CUDA Graphs, and Little's Law queueing validated across 4 NVIDIA GPU generations (`Blackwell SM120`, `Ada SM89`, `Ampere SM80`, `Turing SM75`).
> 3. **Layer 3 — Multi-Replica Distributed Serving Control Plane:** [`kv-aware-llm-router`](https://github.com/chaudharyshivangini/kv-aware-llm-router) — 16-token chained SHA-256 prefix affinity, sub-second Prometheus KV scraping, and hard KV-pressure overflow shedding across vLLM clusters.

---

## Why Kernel Fusion? HBM vs. On-Chip SRAM Memory Hierarchy

Modern LLM inference operators outside dense GEMMs (RMSNorm, RoPE, Softmax, SwiGLU) have low arithmetic intensity ($I < 5\text{ FLOP/Byte}$), sitting far to the left of the GPU roofline ridge point (`~200–600 FLOP/Byte`). In unfused PyTorch Eager execution, every intermediate tensor is written out to off-chip **HBM/GDDR** and immediately read back by the next kernel launch—burning memory bandwidth and CPU launch latency.

Fusing each multi-step operator into a single OpenAI Triton kernel keeps intermediate activations strictly inside **on-chip SRAM / FP32 registers**, cutting HBM traffic by **`1.50×` to `5.00×`** per operator:

```mermaid
flowchart LR
    subgraph Unfused["Unfused PyTorch Eager (Multiple HBM Round-Trips)"]
        direction LR
        H1["HBM / GDDR\n(Inputs)"] --> K1["Kernel 1\n(e.g. Add / SiLU / Slice)"]
        K1 --> H2["HBM Write + Read\n(Materialized Intermediate)"]
        H2 --> K2["Kernel 2\n(e.g. Norm / Mul / Cat)"]
        K2 --> H3["HBM / GDDR\n(Final Output)"]
    end

    subgraph Fused["Fused Triton Kernel (Single-Pass On-Chip SRAM / Registers)"]
        direction LR
        FH1["HBM / GDDR\n(Coalesced Read)"] --> FK["Single @triton.jit Launch\nFP32 Register Accumulation\n+ Boundary Masking"]
        FK --> FH2["HBM / GDDR\n(Coalesced Write)"]
    end
```

---

## Implemented Triton Kernels (`src/triton_llm_kernels/kernels/`)

Every module provides **both** an exact FP32-accumulated PyTorch reference (`*_ref`, runs on CPU & CUDA) and a guarded OpenAI Triton GPU kernel (`*_triton`, runs on CUDA + Triton) using `tl.int64` pointer arithmetic, full non-power-of-2 boundary masking, and FP32 numerical stability:

| Kernel Module | Fused Operator | Launch Grid & Key Engineering Invariants | Analytical HBM Traffic (Unfused → Fused) |
| :--- | :--- | :--- | :---: |
| [`rmsnorm_residual.py`](src/triton_llm_kernels/kernels/rmsnorm_residual.py) | **Residual-Add + RMSNorm**<br>`x_out = x + res; y = RMSNorm(x_out, w)` | `grid = (M,)`, `BLOCK_SIZE = next_pow2(N)` up to `N = 16384` with `num_warps` heuristic; keeps `x_out` in FP32 registers while computing `mean_sq` and writes `(y, x_out)` in one pass | `6·M·D·b + D·b`<br>→ `4·M·D·b + D·b`<br>(**`1.50×`**) |
| [`rope.py`](src/triton_llm_kernels/kernels/rope.py) | **Single-Launch GQA NeoX RoPE**<br>Rotates `Q [B,S,H_q,D]` & `K [B,S,H_kv,D]` | `grid = (B·S, H_q + H_kv)` **single launch** with uniform CTA branch (`head_pid < H_q` for `Q`, else `K`), optional `[S]` / `[B,S]` `positions` for KV-cache decode, zero `cat`/slice intermediates | `9·M·(H_q+H_kv)·d·b + M·d·b`<br>→ `2·M·(H_q+H_kv)·d·b + M·d·b`<br>(**`4.46×`**) |
| [`online_softmax.py`](src/triton_llm_kernels/kernels/online_softmax.py) | **Tiled Online Safe Softmax**<br>FlashAttention `(m_i, l_i)` + Causal Mask | Streams arbitrary row width `N` across fixed `BLOCK_SIZE` tiles (`m_new = max(m_i, tile_max)`, `l_i = l_i·exp(m_i - m_new) + sum(exp(x - m_new))`); `CAUSAL=True` skips upper-triangle tiles in Pass 1 | Causal: `10·M·N·b`<br>→ `2·lower_tri·b + M·N·b ≈ 2·M·N·b`<br>(**`5.00×`**) |
| [`swiglu.py`](src/triton_llm_kernels/kernels/swiglu.py) | **Fused SwiGLU MLP**<br>`out = (gate · σ(gate)) · up` | 1D vectorized `tl.int64` grid with `@triton.autotune` over `BLOCK_SIZE ∈ {1024, 2048, 4096}`, FP32 sigmoid `1 / (1 + exp(-g))`, eliminates materializing `[M, H]` `SiLU(gate)` buffer | `5·M·H·b`<br>→ `3·M·H·b`<br>(**`1.67×`**) |

---

## Exact Analytical HBM Memory-Traffic Analysis (`Qwen2.5-32B`, BF16)

> **Scope Transparency:** The table and chart below represent **Exact Analytical HBM Bytes Moved** derived strictly from first-principles tensor read/write accounting (`src/triton_llm_kernels/roofline.py`) — **NOT simulated GPU timings**. Live hardware `ms`, `Effective GB/s`, and `% Peak MBU` are collected exclusively on real CUDA GPUs via `triton.testing.do_bench` (see next section).

Evaluated on **`Qwen2.5-32B`** dimensions (`D = 5120`, `intermediate = 27648`, `H_q = 40`, `H_kv = 8`, `head_dim = 128`, `M = 2048` tokens, `BF16` = 2 bytes/elem):

| Kernel | Qwen2.5-32B Shape (BF16) | Unfused Eager (MB) | Fused Triton (MB) | Analytical Reduction | Bytes Saved |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Residual-Add + RMSNorm** | `M=2048, D=5120` | `125.84` | `83.90` | **`1.50×`** | `-33.3%` |
| **GQA NeoX RoPE (Q + K)** | `M=2048, Hq=40, Hkv=8, d=128` | `227.02` | `50.86` | **`4.46×`** | `-77.6%` |
| **Online Softmax (Causal)** | `M=2048, N=2048` | `83.89` | `16.78` | **`5.00×`** | `-80.0%` |
| **SwiGLU MLP (SiLU · Up)** | `M=2048, H=27648` | `566.23` | `339.74` | **`1.67×`** | `-40.0%` |
| **Combined (1× each op)** | `M=2048, BF16` | **`1,002.98`** | **`491.27`** | **`2.04×`** | **`-51.0%`** |

![Exact Analytical HBM Traffic Reduction on Qwen2.5-32B](docs/assets/analytical_hbm_traffic_reduction.png)

Reproduce this analysis and chart locally on any CPU or GPU machine:

```bash
MPLCONFIGDIR=/tmp/mpl PYTHONPATH=src python3 -m triton_llm_kernels.roofline
```

---

## Live CUDA Hardware Benchmarks & `% Peak MBU` Status

> **Hardware Honesty Policy:** This repository was authored and verified on a CPU-only development machine (`PyTorch 2.10.0` + `pytest 9.0.2`). **Zero fabricated or simulated GPU timings are published.** Run [`notebooks/Triton_LLM_Kernels_GPU_Benchmark.ipynb`](notebooks/Triton_LLM_Kernels_GPU_Benchmark.ipynb) or `python3 -m triton_llm_kernels.benchmark` on CUDA to populate live hardware runs!

### Supported NVIDIA GPU Roofline Catalog (`src/triton_llm_kernels/roofline.py`)

| Target GPU SKU | Architecture | VRAM & Memory Bus | Published Peak BW | Live Benchmark Status |
| :--- | :---: | :---: | :---: | :--- |
| **RTX PRO 6000 Blackwell 96GB** | `SM120` | `96 GB GDDR7` | `1,597 GB/s` | Ready — run Colab notebook / CLI on CUDA to populate |
| **H100-SXM5-80GB** | `SM90` | `80 GB HBM3` | `3,350 GB/s` | Ready — run Colab notebook / CLI on CUDA to populate |
| **A100-SXM4-80GB** | `SM80` | `80 GB HBM2e` | `2,039 GB/s` | Ready — run Colab notebook / CLI on CUDA to populate |
| **NVIDIA L4 24GB** | `SM89` | `24 GB GDDR6` | `300 GB/s` | Ready — run Colab notebook / CLI on CUDA to populate |
| **Tesla T4 16GB** | `SM75` | `16 GB GDDR6` | `320 GB/s` | Ready — run Colab notebook / CLI on CUDA (`fp16`) |

### 1-Click Google Colab GPU Benchmark & Verification

Open [`notebooks/Triton_LLM_Kernels_GPU_Benchmark.ipynb`](notebooks/Triton_LLM_Kernels_GPU_Benchmark.ipynb) on any Colab GPU (`T4`, `L4`, `A100`, `H100`, or `G4 Blackwell 96GB`). In one run, it:
1. Detects GPU SKU & peak bandwidth roofline and arms an idle-only **`IdleGuard`** compute-unit watchdog.
2. Clones and installs `triton-llm-kernels` editable and runs the complete **`pytest -v`** suite (both CPU tests and live CUDA Triton numerical parity tests across non-power-of-2 shapes in `FP32` and `BF16`/`FP16`).
3. Runs **`triton.testing.do_bench`** comparing `PyTorch Eager` vs. `torch.compile` vs. `Fused Triton` across `M = 1, 32, 128, 512, 2048, 4096` on both **`Qwen2.5-32B`** and **`Llama-3-8B`** profiles.
4. Renders dark-slate Effective `GB/s` & `% Peak MBU` roofline plots, archives JSON + Markdown + PNG artifacts to Google Drive, and automatically releases the GPU via `runtime.unassign()`.

### Running the CLI Directly on Any CUDA Machine

```bash
# Install with Triton CUDA support
pip install -e ".[cuda,dev]"

# 1. Run full CPU + live CUDA Triton parity suite
PYTHONPATH=src pytest -v

# 2. Run live triton.testing.do_bench roofline sweep (BF16 on Qwen2.5-32B shapes)
PYTHONPATH=src python3 -m triton_llm_kernels.benchmark \
  --model-profile qwen25-32b \
  --dtype bf16 \
  --tokens 1,32,128,512,2048,4096 \
  --out-dir results/qwen25_32b
```

---

## Quickstart (CPU Verification & Roofline Analysis)

Works out-of-the-box on macOS / Linux CPU without CUDA or Triton installed:

```bash
# 1. Install editable package with test tooling
pip install -e ".[dev]"

# 2. Run all CPU reference math, Triton AST audit, roofline & notebook tests
#    (CUDA-only Triton parity tests skip cleanly with explicit reason on CPU)
MPLCONFIGDIR=/tmp/mpl PYTHONPATH=src pytest -v

# 3. Print analytical HBM memory-traffic tables & regenerate the roofline PNG
MPLCONFIGDIR=/tmp/mpl PYTHONPATH=src python3 -m triton_llm_kernels.roofline

# 4. Inspect GPU benchmark CLI options
PYTHONPATH=src python3 -m triton_llm_kernels.benchmark --help
```

---

## Repository Layout

```text
triton-llm-kernels/
├── README.md                                          # Architecture, analytical roofline & GPU benchmark guide
├── LICENSE                                            # MIT License
├── pyproject.toml                                     # Package metadata ([cuda], [dev] extras & pytest config)
├── ci/
│   └── github-actions-ci.yml                          # GitHub Actions CPU CI workflow (Python 3.10–3.12)
├── docs/
│   └── assets/
│       └── analytical_hbm_traffic_reduction.png       # 180-DPI exact analytical HBM traffic reduction chart
├── notebooks/
│   └── Triton_LLM_Kernels_GPU_Benchmark.ipynb         # 1-click Colab CUDA parity + do_bench + IdleGuard notebook
├── scripts/
│   └── build_colab_kernel_bench.py                    # Reproducible generator & AST verifier for the Colab notebook
├── src/
│   └── triton_llm_kernels/
│       ├── __init__.py                                # Public kernel exports & HAS_TRITON capability flag
│       ├── benchmark.py                               # Live CUDA parity gate + do_bench + MBU chart CLI
│       ├── roofline.py                                # SKU catalog, exact HBM byte formulas & analytical chart CLI
│       └── kernels/
│           ├── __init__.py
│           ├── rmsnorm_residual.py                    # Fused Residual-Add + RMSNorm (@triton.jit + FP32 ref)
│           ├── rope.py                                # Single-launch GQA NeoX RoPE (@triton.jit + FP32 ref)
│           ├── online_softmax.py                      # Tiled online (m_i, l_i) causal softmax (@triton.jit + ref)
│           └── swiglu.py                              # Autotuned 1D vectorized SwiGLU (@triton.autotune + ref)
└── tests/
    └── test_kernels_and_roofline.py                   # CPU ref math, AST audit, roofline, notebook & CUDA parity tests
```
