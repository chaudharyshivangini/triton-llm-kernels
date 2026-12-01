#!/usr/bin/env python3
"""Builds the 1-click Google Colab GPU benchmark notebook for `triton-llm-kernels`.

Generates: `notebooks/Triton_LLM_Kernels_GPU_Benchmark.ipynb`

Features:
- Pure Python cells (no `!` shell magics) verified via `ast.PyCF_ALLOW_TOP_LEVEL_AWAIT`.
- Auto-detects NVIDIA GPU SKU (`Blackwell SM120` / `H100` / `A100` / `L4` / `T4`).
- Installs `triton-llm-kernels` editable from GitHub and runs full `pytest -v`
  (CPU + live CUDA Triton parity tests).
- Executes `triton.testing.do_bench` across all 4 fused kernels on `Qwen2.5-32B`
  and `Llama-3-8B` dimensions (`M = 1, 32, 128, 512, 2048, 4096`).
- Renders dark-slate Effective GB/s & % Peak MBU roofline charts inline.
- Archives JSON + Markdown + PNG artifacts to Google Drive under:
  `/content/drive/MyDrive/Colab Notebooks/triton_llm_kernels_results/<GPU>_<ts>`.
- Includes strictly idle-only `IdleGuard` watchdog + `runtime.unassign()` auto-disconnect.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT_DIR / "notebooks" / "Triton_LLM_Kernels_GPU_Benchmark.ipynb"


def md_cell(text: str) -> dict[str, Any]:
    lines = text.lstrip("\n").splitlines(keepends=True)
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(text: str) -> dict[str, Any]:
    lines = text.lstrip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook() -> dict[str, Any]:
    cells: list[dict[str, Any]] = []

    # Cell 0: Title & Overview
    cells.append(
        md_cell(
            """
# `triton-llm-kernels` — Live CUDA GPU Verification & Roofline Benchmark Suite

**One-click end-to-end verification and `triton.testing.do_bench` roofline benchmark** for all 4 fused OpenAI Triton LLM kernels:
1. **Fused Residual-Add + RMSNorm** (`rmsnorm_residual.py`) — single-pass residual update + FP32-accumulated RMSNorm (`1.50×` HBM reduction)
2. **Fused Single-Launch GQA NeoX RoPE** (`rope.py`) — rotates asymmetric `Q` (`H_q`) & `K` (`H_kv`) in a single 2D Triton launch (`4.46×` HBM reduction)
3. **Tiled Online Safe Softmax + Causal Mask** (`online_softmax.py`) — FlashAttention `(m_i, l_i)` tiled streaming over arbitrary sequence width `N` (`5.00×` causal HBM reduction)
4. **Fused SwiGLU MLP Activation** (`swiglu.py`) — autotuned 1D vectorized `SiLU(gate) * up` (`1.67×` HBM reduction)

### What this notebook runs automatically
- **Step 1:** Detects your active NVIDIA GPU (`Blackwell SM120` / `H100` / `A100` / `L4` / `T4`) and starts an **idle-only `IdleGuard`** compute-unit watchdog.
- **Step 2:** Clones & installs `triton-llm-kernels` editable from GitHub (`https://github.com/chaudharyshivangini/triton-llm-kernels.git`).
- **Step 3:** Executes `pytest -v` — running **both** CPU reference/roofline/AST suites **and** live CUDA Triton parity tests across non-power-of-2 shapes in `FP32` and `BF16` (`FP16` on `T4`).
- **Step 4:** Runs `triton.testing.do_bench` comparing **PyTorch Eager** vs. **`torch.compile`** vs. **Fused Triton** on `Qwen2.5-32B` and `Llama-3-8B` layer shapes (`M = 1, 32, 128, 512, 2048, 4096`).
- **Step 5:** Displays dark-slate Effective `GB/s` & `% Peak MBU` Roofline charts inline, archives all JSON/Markdown/PNG outputs to Google Drive, and releases the GPU runtime automatically via `runtime.unassign()`.
"""
        )
    )

    # Cell 1: Hardware Fingerprint & IdleGuard
    cells.append(
        md_cell(
            """
## Step 1: Hardware Fingerprint, Runtime Controls & `IdleGuard` Watchdog

- `IdleGuard` is **strictly idle-only** — it never kills an active benchmark, and only calls `runtime.unassign()` if the notebook sits idle beyond `IDLE_DISCONNECT_MINUTES`.
- Set `AUTO_DISCONNECT = False` if you want to inspect the session interactively after archiving completes.
"""
        )
    )

    cells.append(
        code_cell(
            """
import datetime as dt
import os
import re
import threading
import time
import torch

REPO_URL = "https://github.com/chaudharyshivangini/triton-llm-kernels.git"
REPO_DIR = "/content/triton-llm-kernels"
PROFILES = ["qwen25-32b", "llama3-8b"]
TOKEN_SWEEP = "1,32,128,512,2048,4096"
REQUESTED_DTYPE = "bf16"  # Automatically falls back to fp16 on Turing SM75 (T4)
IDLE_DISCONNECT_MINUTES = 12
AUTO_DISCONNECT = True

assert torch.cuda.is_available(), "No CUDA GPU detected! Select a GPU runtime (T4 / L4 / A100 / H100 / Blackwell G4)."

GPU_NAME = torch.cuda.get_device_name(0)
CC_MAJOR, CC_MINOR = torch.cuda.get_device_capability(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
GPU_SLUG = re.sub(r"[^A-Za-z0-9]+", "_", GPU_NAME).strip("_")
RUN_TS = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%SZ")

SKU_PEAK_BW = {
    "H100": 3350.0,
    "A100": 2039.0,
    "BLACKWELL": 1597.0,
    "RTX PRO 6000": 1597.0,
    "T4": 320.0,
    "L4": 300.0,
}
detected_peak_bw = next((bw for key, bw in SKU_PEAK_BW.items() if key in GPU_NAME.upper()), None)

print("=" * 72)
print(f"GPU Detected : {GPU_NAME} (SM{CC_MAJOR}{CC_MINOR}, {VRAM_GB:.1f} GB VRAM)")
print(f"Peak BW Spec : {detected_peak_bw if detected_peak_bw else 'Unknown'} GB/s")
print(f"PyTorch      : {torch.__version__} | CUDA: {torch.version.cuda}")
print(f"Run Stamp    : {GPU_SLUG}_{RUN_TS}")
print("=" * 72)


class IdleGuard:
    \"\"\"Strictly idle-only Colab runtime watchdog to protect GPU compute units.\"\"\"

    def __init__(self, idle_minutes: int = 12) -> None:
        self.idle_seconds = max(60, int(idle_minutes * 60))
        self._last_touch = time.monotonic()
        self._busy = False
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()
        print(f"[IdleGuard] Armed (idle-only disconnect after {self.idle_seconds // 60} min).")

    def touch(self, busy: bool | None = None) -> None:
        self._last_touch = time.monotonic()
        if busy is not None:
            self._busy = busy

    def stop(self) -> None:
        self._stop_event.set()

    def _loop(self) -> None:
        while not self._stop_event.wait(30.0):
            if self._busy:
                self._last_touch = time.monotonic()
                continue
            idle_elapsed = time.monotonic() - self._last_touch
            if idle_elapsed >= self.idle_seconds:
                print(f"[IdleGuard] Idle for {idle_elapsed:.0f}s — releasing Colab GPU runtime.")
                try:
                    from google.colab import runtime  # type: ignore[import-not-found]

                    runtime.unassign()
                except Exception as exc:
                    print(f"[IdleGuard] runtime.unassign() unavailable outside Colab: {exc}")
                return


IDLE_GUARD = IdleGuard(idle_minutes=IDLE_DISCONNECT_MINUTES)
IDLE_GUARD.start()
"""
        )
    )

    # Cell 2: Clone & Editable Install
    cells.append(
        md_cell(
            """
## Step 2: Clone Repository & Install Editable Package (+ OpenAI Triton Check)
"""
        )
    )

    cells.append(
        code_cell(
            """
import importlib.util
import subprocess
import sys
from pathlib import Path

IDLE_GUARD.touch(busy=True)
repo_path = Path(REPO_DIR)

if repo_path.exists() and (repo_path / ".git").exists():
    print(f"Updating existing checkout at {REPO_DIR}...")
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=True)
else:
    print(f"Cloning {REPO_URL} -> {REPO_DIR}...")
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{REPO_DIR}[dev]"], check=True)

if importlib.util.find_spec("triton") is None:
    print("Installing OpenAI Triton...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "triton>=3.0.0"], check=True)

import triton  # type: ignore[import-not-found]
import triton_llm_kernels

print(f"Installed triton_llm_kernels v{triton_llm_kernels.__version__} | Triton {triton.__version__} | HAS_TRITON={triton_llm_kernels.HAS_TRITON}")
IDLE_GUARD.touch(busy=False)
"""
        )
    )

    # Cell 3: Full Pytest Suite (CPU + Live CUDA Parity)
    cells.append(
        md_cell(
            """
## Step 3: Run Full `pytest -v` Verification Suite (CPU + Live CUDA Triton Parity)

Every Triton kernel is verified against FP32-accumulated PyTorch references across non-power-of-2 dimensions (`D=3584`, `D=5120`, `N=1537`, `M=137`) in both `FP32` and `BF16` (`FP16` on `SM75`).
"""
        )
    )

    cells.append(
        code_cell(
            """
import os
import subprocess
import sys

IDLE_GUARD.touch(busy=True)
env = os.environ.copy()
env["PYTHONPATH"] = f"{REPO_DIR}/src"
env["MPLCONFIGDIR"] = "/tmp/mpl"

res = subprocess.run(
    [sys.executable, "-m", "pytest", "-v", f"{REPO_DIR}/tests"],
    env=env,
    check=True,
)
print(f"Pytest completed cleanly (exit code {res.returncode}).")
IDLE_GUARD.touch(busy=False)
"""
        )
    )

    # Cell 4: Live triton.testing.do_bench Sweeps
    cells.append(
        md_cell(
            """
## Step 4: Live `triton.testing.do_bench` Roofline Benchmarks (`Qwen2.5-32B` & `Llama-3-8B`)

Measures `PyTorch Eager` vs. `torch.compile` vs. `Fused Triton` across `M = 1, 32, 128, 512, 2048, 4096`, computing exact Effective `GB/s`, `% Peak MBU`, and `Speedup vs. Eager`.
"""
        )
    )

    cells.append(
        code_cell(
            """
import os
import subprocess
import sys
from pathlib import Path

IDLE_GUARD.touch(busy=True)
RESULTS_ROOT = Path(f"/content/triton_bench_out/{GPU_SLUG}_{RUN_TS}")
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["PYTHONPATH"] = f"{REPO_DIR}/src"
env["MPLCONFIGDIR"] = "/tmp/mpl"

for profile in PROFILES:
    out_dir = RESULTS_ROOT / profile
    print(f"\\n>>> Running live CUDA benchmark for profile: {profile} ...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "triton_llm_kernels.benchmark",
            "--model-profile",
            profile,
            "--dtype",
            REQUESTED_DTYPE,
            "--tokens",
            TOKEN_SWEEP,
            "--out-dir",
            str(out_dir),
        ],
        env=env,
        check=True,
    )

IDLE_GUARD.touch(busy=False)
print(f"\\nAll profile benchmarks finished! Artifacts written under: {RESULTS_ROOT}")
"""
        )
    )

    # Cell 5: Display Markdown Reports & Roofline Charts Inline
    cells.append(
        md_cell(
            """
## Step 5: Inspect Live Roofline Reports & Dark-Slate `GB/s` / `% MBU` Charts
"""
        )
    )

    cells.append(
        code_cell(
            """
from IPython.display import Image, Markdown, display

IDLE_GUARD.touch(busy=True)
for profile in PROFILES:
    prof_dir = RESULTS_ROOT / profile
    report_path = prof_dir / "BENCHMARK_REPORT.md"
    chart_path = prof_dir / "gpu_mbu_and_speedup.png"
    if report_path.exists():
        display(Markdown(report_path.read_text(encoding="utf-8")))
    if chart_path.exists():
        display(Image(filename=str(chart_path)))
IDLE_GUARD.touch(busy=False)
"""
        )
    )

    # Cell 6: Archive to Google Drive & Auto-Disconnect
    cells.append(
        md_cell(
            """
## Step 6: Archive Results to Google Drive & Auto-Disconnect Runtime

Copies all JSON telemetry, Markdown benchmark tables, and PNG roofline charts to:
`/content/drive/MyDrive/Colab Notebooks/triton_llm_kernels_results/<GPU>_<timestamp>`
and then releases the GPU cleanly via `runtime.unassign()`.
"""
        )
    )

    cells.append(
        code_cell(
            """
import shutil
import time
from pathlib import Path

IDLE_GUARD.touch(busy=True)

drive_mounted = False
try:
    from google.colab import drive  # type: ignore[import-not-found]

    drive.mount("/content/drive", force_remount=False)
    drive_mounted = True
except Exception as exc:
    print(f"[INFO] Google Drive mount skipped (not in Colab or declined): {exc}")

if drive_mounted:
    drive_dest = (
        Path("/content/drive/MyDrive/Colab Notebooks/triton_llm_kernels_results")
        / f"{GPU_SLUG}_{RUN_TS}"
    )
    drive_dest.parent.mkdir(parents=True, exist_ok=True)
    if drive_dest.exists():
        shutil.rmtree(drive_dest)
    shutil.copytree(RESULTS_ROOT, drive_dest)
    print(f"[ARCHIVED] Copied all JSON, Markdown & PNG results -> {drive_dest}")
else:
    print(f"[LOCAL] Results remain available locally at: {RESULTS_ROOT}")

IDLE_GUARD.stop()

if AUTO_DISCONNECT:
    print("[AUTO_DISCONNECT] Flushing I/O and releasing Colab GPU runtime in 5 seconds...")
    time.sleep(5)
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        runtime.unassign()
    except Exception as exc:
        print(f"[INFO] runtime.unassign() skipped outside Colab: {exc}")
"""
        )
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def validate_notebook_ast(nb: dict[str, Any]) -> int:
    """Verify every code cell compiles cleanly with `ast.PyCF_ALLOW_TOP_LEVEL_AWAIT`."""
    code_cells = 0
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            source = "".join(cell.get("source", []))
            compile(source, f"<cell-{idx}>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            code_cells += 1
    return code_cells


def main() -> int:
    nb = build_notebook()
    n_code = validate_notebook_ast(nb)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(
        f"Built {OUT_PATH} ({len(nb['cells'])} cells total, {n_code} code cells AST-verified)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
