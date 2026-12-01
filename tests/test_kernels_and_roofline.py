"""Comprehensive CPU + CUDA test suite for `triton-llm-kernels`.

- CPU tests run unconditionally in CI and on macOS/Linux without a GPU:
  1. Mathematical & numerical stability verification of all 4 PyTorch references.
  2. Static AST audit of all 4 Triton kernel source modules.
  3. Exact analytical HBM roofline byte-traffic & MBU math unit tests.
  4. Google Colab benchmark notebook JSON schema, AST compilation & IdleGuard invariants.

- Live CUDA + Triton parity tests automatically execute on any CUDA GPU with Triton
  installed (and skip cleanly with an explicit reason on CPU-only machines).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from triton_llm_kernels.kernels import (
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
from triton_llm_kernels.roofline import (
    GPU_SKU_CATALOG,
    detect_gpu_spec,
    effective_bandwidth_gbs,
    generate_analytical_hbm_chart,
    mbu_pct,
    online_softmax_traffic,
    qwen25_32b_analytical_suite,
    rmsnorm_residual_traffic,
    rope_gqa_traffic,
    swiglu_traffic,
    traffic_reduction_ratio,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
KERNELS_DIR = REPO_ROOT / "src" / "triton_llm_kernels" / "kernels"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "Triton_LLM_Kernels_GPU_Benchmark.ipynb"

REQUIRES_CUDA_TRITON = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON),
    reason="Requires CUDA + Triton",
)


def _gpu_low_precision_dtype() -> torch.dtype:
    """Use BF16 on Ampere+ (SM80+), falling back to FP16 on Turing (SM75 / T4)."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        return torch.bfloat16
    return torch.float16


# ===========================================================================
# 1. CPU Reference Mathematical Correctness & Stability Tests
# ===========================================================================


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(137, 3584), (2, 19, 5120)])
def test_rmsnorm_residual_ref_accuracy_and_invariance(
    dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    torch.manual_seed(0)
    hidden = shape[-1]
    x = torch.randn(shape, dtype=dtype)
    residual = torch.randn(shape, dtype=dtype)
    weight = torch.randn((hidden,), dtype=dtype)
    eps = 1e-6

    y, x_out = rmsnorm_residual_ref(x, residual, weight, eps=eps)

    # Verify against high-precision FP64 ground truth
    x_sum_64 = x.to(torch.float64) + residual.to(torch.float64)
    rms_64 = torch.sqrt(x_sum_64.pow(2).mean(dim=-1, keepdim=True) + eps)
    y_64 = (x_sum_64 / rms_64) * weight.to(torch.float64)

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    assert y.dtype == dtype and x_out.dtype == dtype
    assert y.shape == shape and x_out.shape == shape
    torch.testing.assert_close(x_out.to(torch.float64), x_sum_64, atol=atol, rtol=rtol)
    torch.testing.assert_close(y.to(torch.float64), y_64, atol=atol, rtol=rtol)


def test_rmsnorm_residual_ref_validation() -> None:
    x = torch.randn((4, 16))
    with pytest.raises(ValueError):
        rmsnorm_residual_ref(x, torch.randn((4, 32)), torch.ones(16))
    with pytest.raises(ValueError):
        rmsnorm_residual_ref(x, x, torch.ones(32))
    with pytest.raises(ValueError):
        rmsnorm_residual_ref(x, x, torch.ones(16), eps=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_gqa_ref_norm_preservation_and_asymmetry(dtype: torch.dtype) -> None:
    torch.manual_seed(1)
    bsz, seq_len, h_q, h_kv, head_dim = 2, 37, 40, 8, 128
    q = torch.randn((bsz, seq_len, h_q, head_dim), dtype=dtype)
    k = torch.randn((bsz, seq_len, h_kv, head_dim), dtype=dtype)
    cos, sin = precompute_cos_sin(seq_len, head_dim, theta=1_000_000.0, dtype=dtype)

    q_rot, k_rot = rope_gqa_ref(q, k, cos, sin)
    assert q_rot.shape == q.shape and k_rot.shape == k.shape
    assert q_rot.dtype == dtype and k_rot.dtype == dtype

    # Orthogonal rotation strictly preserves L2 vector norms per head & token
    atol = 1e-4 if dtype == torch.float32 else 5e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(
        q_rot.float().norm(dim=-1), q.float().norm(dim=-1), atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        k_rot.float().norm(dim=-1), k.float().norm(dim=-1), atol=atol, rtol=rtol
    )


def test_rope_gqa_ref_relative_position_invariance_and_explicit_positions() -> None:
    torch.manual_seed(2)
    head_dim = 96  # Non-power-of-2 head dim
    cos, sin = precompute_cos_sin(64, head_dim, theta=1_000_000.0, dtype=torch.float32)

    q_vec = torch.randn((1, 1, 4, head_dim))
    k_vec = torch.randn((1, 1, 2, head_dim))

    # Dot product <R_m(q), R_n(k)> depends only on relative offset (m - n)
    q_m1, k_n1 = rope_gqa_ref(q_vec, k_vec, cos, sin, positions=torch.tensor([10]))
    _, k_n1_shifted = rope_gqa_ref(q_vec, k_vec, cos, sin, positions=torch.tensor([3]))
    dot_1 = (q_m1[:, :, 0, :] * k_n1_shifted[:, :, 0, :]).sum(dim=-1)

    q_m2, _ = rope_gqa_ref(q_vec, k_vec, cos, sin, positions=torch.tensor([25]))
    _, k_n2_shifted = rope_gqa_ref(q_vec, k_vec, cos, sin, positions=torch.tensor([18]))
    dot_2 = (q_m2[:, :, 0, :] * k_n2_shifted[:, :, 0, :]).sum(dim=-1)

    torch.testing.assert_close(dot_1, dot_2, atol=1e-5, rtol=1e-5)

    # Verify 2D [B, S] positions match slicing individual rows
    q_b = torch.randn((2, 5, 8, head_dim))
    k_b = torch.randn((2, 5, 2, head_dim))
    pos_2d = torch.tensor([[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]])
    q_out, k_out = rope_gqa_ref(q_b, k_b, cos, sin, positions=pos_2d)
    q_row1, k_row1 = rope_gqa_ref(q_b[1:2], k_b[1:2], cos, sin, positions=pos_2d[1])
    torch.testing.assert_close(q_out[1:2], q_row1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(k_out[1:2], k_row1, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_online_softmax_ref_noncausal_and_shift_invariance(dtype: torch.dtype) -> None:
    torch.manual_seed(3)
    x = torch.randn((67, 1537), dtype=dtype)
    out = online_softmax_ref(x, causal=False)
    expected = torch.softmax(x.float(), dim=-1).to(dtype)

    atol = 1e-6 if dtype == torch.float32 else 1e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, expected, atol=atol, rtol=rtol)

    # Numerical overflow stability: +1e4 overflows naive exp(x) (>88.7 in FP32)
    if dtype == torch.float32:
        shifted_large = x + 1e4
        out_large = online_softmax_ref(shifted_large, causal=False)
        assert torch.isfinite(out_large).all()
        torch.testing.assert_close(
            out_large, torch.softmax(shifted_large, dim=-1), atol=1e-6, rtol=1e-5
        )
        # Shift invariance at +100.0 (still overflows naive FP32 exp, minimal FP32 rounding)
        out_100 = online_softmax_ref(x + 100.0, causal=False)
        torch.testing.assert_close(out_100, out, atol=1e-5, rtol=1e-4)


def test_online_softmax_ref_causal_lower_triangular_and_4d() -> None:
    torch.manual_seed(4)
    x = torch.randn((2, 4, 33, 45), dtype=torch.float32)
    probs = online_softmax_ref(x, causal=True)

    assert probs.shape == x.shape
    assert not torch.isnan(probs).any()
    # Every row sums to 1.0
    torch.testing.assert_close(
        probs.sum(dim=-1), torch.ones((2, 4, 33)), atol=1e-5, rtol=1e-5
    )
    # Upper triangle (col > row_idx) must be strictly 0.0
    row_idx = torch.arange(33).unsqueeze(1)
    col_idx = torch.arange(45).unsqueeze(0)
    upper_mask = col_idx > row_idx
    assert (probs[..., upper_mask] == 0.0).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_swiglu_ref_matches_pytorch_silu_mul(dtype: torch.dtype) -> None:
    torch.manual_seed(5)
    gate = torch.randn((137, 3584), dtype=dtype)
    up = torch.randn((137, 3584), dtype=dtype)
    out = swiglu_ref(gate, up)
    expected = (F.silu(gate.float()) * up.float()).to(dtype)

    atol = 1e-6 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out, expected, atol=atol, rtol=rtol)

    # Extreme negative inputs must remain finite without NaN
    neg_out = swiglu_ref(torch.full((4, 8), -100.0), torch.ones((4, 8)))
    assert torch.isfinite(neg_out).all()
    torch.testing.assert_close(neg_out, torch.zeros((4, 8)), atol=1e-6, rtol=1e-6)


# ===========================================================================
# 2. Static AST Audit of All 4 Triton Kernel Source Modules
# ===========================================================================


@pytest.mark.parametrize(
    ("filename", "expect_autotune"),
    [
        ("rmsnorm_residual.py", False),
        ("rope.py", False),
        ("online_softmax.py", False),
        ("swiglu.py", True),
    ],
)
def test_triton_kernel_static_ast_audit(filename: str, expect_autotune: bool) -> None:
    path = KERNELS_DIR / filename
    assert path.exists(), f"Missing kernel source file: {path}"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))

    found_jit = False
    found_autotune = False
    found_tl_load = False
    found_tl_store = False
    found_mask_kwarg = False
    found_tl_float32 = False
    found_tl_int64 = False

    def _dotted_name(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return f"{_dotted_name(node.value)}.{node.attr}"
        if isinstance(node, ast.Call):
            return _dotted_name(node.func)
        return ""

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                dname = _dotted_name(dec)
                if dname == "triton.jit":
                    found_jit = True
                if dname == "triton.autotune":
                    found_autotune = True
        elif isinstance(node, ast.Call):
            cname = _dotted_name(node.func)
            if cname == "tl.load":
                found_tl_load = True
                if any(kw.arg == "mask" for kw in node.keywords):
                    found_mask_kwarg = True
            elif cname == "tl.store":
                found_tl_store = True
                if any(kw.arg == "mask" for kw in node.keywords):
                    found_mask_kwarg = True
        elif isinstance(node, ast.Attribute):
            aname = _dotted_name(node)
            if aname == "tl.float32":
                found_tl_float32 = True
            elif aname == "tl.int64":
                found_tl_int64 = True

    assert found_jit, f"{filename} missing @triton.jit decorator"
    if expect_autotune:
        assert found_autotune, f"{filename} missing @triton.autotune decorator"
    assert found_tl_load, f"{filename} missing tl.load"
    assert found_tl_store, f"{filename} missing tl.store"
    assert found_mask_kwarg, f"{filename} missing boundary mask= on tl.load/tl.store"
    assert found_tl_float32, f"{filename} missing tl.float32 accumulation"
    assert found_tl_int64, f"{filename} missing tl.int64 pointer indexing"


# ===========================================================================
# 3. Roofline & Analytical Memory-Traffic Unit Tests
# ===========================================================================


def test_roofline_analytical_traffic_reduction_all_kernels() -> None:
    suite = qwen25_32b_analytical_suite(m_tokens=2048, dtype="bf16", causal_softmax=True)
    assert len(suite) == 4

    by_key = {item.kernel_key: item for item in suite}
    for item in suite:
        assert item.fused_triton_bytes > 0
        assert item.fused_triton_bytes < item.unfused_eager_bytes
        assert item.traffic_reduction_ratio > 1.0
        assert 0.0 < item.pct_traffic_saved < 100.0

    # Exact first-principles ratios
    assert by_key["rmsnorm_residual"].traffic_reduction_ratio == pytest.approx(1.5, rel=1e-3)
    assert by_key["swiglu"].traffic_reduction_ratio == pytest.approx(5.0 / 3.0, rel=1e-6)
    assert by_key["rope_gqa"].traffic_reduction_ratio == pytest.approx(4.46, rel=1e-2)
    assert by_key["online_softmax"].traffic_reduction_ratio == pytest.approx(5.0, rel=1e-2)

    # Non-causal softmax also reduces traffic strictly
    sm_full = online_softmax_traffic(2048, 2048, element_bytes=2, causal=False)
    assert sm_full.fused_triton_bytes < sm_full.unfused_eager_bytes
    assert sm_full.traffic_reduction_ratio == pytest.approx(4.0, rel=1e-2)


def test_roofline_bandwidth_mbu_and_sku_catalog(tmp_path: Path) -> None:
    # 1 GB moved in 1 ms = 1000 GB/s
    bw = effective_bandwidth_gbs(1_000_000_000, latency_ms=1.0)
    assert bw == pytest.approx(1000.0, rel=1e-9)
    assert mbu_pct(bw, peak_bw_gbs=2000.0) == pytest.approx(50.0, rel=1e-9)
    assert traffic_reduction_ratio(500, 300) == pytest.approx(5.0 / 3.0, rel=1e-9)

    assert len(GPU_SKU_CATALOG) == 5
    assert detect_gpu_spec("NVIDIA H100 80GB HBM3").peak_bandwidth_gbs == 3350.0
    assert detect_gpu_spec("NVIDIA A100-SXM4-80GB").peak_bandwidth_gbs == 2039.0
    assert detect_gpu_spec("NVIDIA RTX PRO 6000 Blackwell Server Edition").peak_bandwidth_gbs == 1597.0
    assert detect_gpu_spec("NVIDIA L4").peak_bandwidth_gbs == 300.0
    assert detect_gpu_spec("Tesla T4").peak_bandwidth_gbs == 320.0
    assert detect_gpu_spec("Unknown Custom Accelerator") is None

    # Verify chart renders cleanly into temporary directory
    chart_file = generate_analytical_hbm_chart(tmp_path / "test_chart.png")
    assert chart_file.exists() and chart_file.stat().st_size > 10_000


# ===========================================================================
# 4. Colab Benchmark Notebook Schema, AST & Safety Invariant Tests
# ===========================================================================


def test_colab_notebook_schema_ast_and_idleguard() -> None:
    assert NOTEBOOK_PATH.exists(), f"Missing Colab notebook: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8

    all_code_sources: list[str] = []
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", []))
            compile(src, f"<colab-cell-{idx}>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            all_code_sources.append(src)

    combined = "\n".join(all_code_sources)
    assert "class IdleGuard" in combined
    assert "runtime.unassign()" in combined
    assert "triton_llm_kernels.benchmark" in combined
    assert "pytest" in combined


# ===========================================================================
# 5. Live CUDA + Triton Parity Tests (Skipped Cleanly on CPU-Only Machines)
# ===========================================================================


@REQUIRES_CUDA_TRITON
@pytest.mark.parametrize("hidden_dim", [3584, 5120])
@pytest.mark.parametrize("use_low_prec", [False, True])
def test_cuda_rmsnorm_residual_triton_parity(hidden_dim: int, use_low_prec: bool) -> None:
    dtype = _gpu_low_precision_dtype() if use_low_prec else torch.float32
    torch.manual_seed(10)
    x = torch.randn((137, hidden_dim), device="cuda", dtype=dtype)
    res = torch.randn((137, hidden_dim), device="cuda", dtype=dtype)
    w = torch.randn((hidden_dim,), device="cuda", dtype=dtype)

    y_ref, xo_ref = rmsnorm_residual_ref(x, res, w)
    y_tri, xo_tri = rmsnorm_residual_triton(x, res, w)

    atol = 1e-2 if use_low_prec else 1e-5
    rtol = 1e-2 if use_low_prec else 1e-4
    torch.testing.assert_close(xo_tri, xo_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)


@REQUIRES_CUDA_TRITON
@pytest.mark.parametrize("head_dim", [96, 128])
@pytest.mark.parametrize("use_low_prec", [False, True])
def test_cuda_rope_gqa_triton_parity(head_dim: int, use_low_prec: bool) -> None:
    dtype = _gpu_low_precision_dtype() if use_low_prec else torch.float32
    torch.manual_seed(11)
    bsz, seq_len, h_q, h_kv = 2, 137, 40, 8
    q = torch.randn((bsz, seq_len, h_q, head_dim), device="cuda", dtype=dtype)
    k = torch.randn((bsz, seq_len, h_kv, head_dim), device="cuda", dtype=dtype)
    cos, sin = precompute_cos_sin(seq_len + 32, head_dim, device="cuda", dtype=dtype)

    atol = 1e-2 if use_low_prec else 1e-5
    rtol = 1e-2 if use_low_prec else 1e-4

    # Implicit sequential positions
    q_ref, k_ref = rope_gqa_ref(q, k, cos, sin)
    q_tri, k_tri = rope_gqa_triton(q, k, cos, sin)
    torch.testing.assert_close(q_tri, q_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_tri, k_ref, atol=atol, rtol=rtol)

    # Explicit 2D non-zero positions (KV-cache decode / packed batch)
    pos = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(bsz, seq_len) + 17
    q_ref_p, k_ref_p = rope_gqa_ref(q, k, cos, sin, positions=pos)
    q_tri_p, k_tri_p = rope_gqa_triton(q, k, cos, sin, positions=pos)
    torch.testing.assert_close(q_tri_p, q_ref_p, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_tri_p, k_ref_p, atol=atol, rtol=rtol)


@REQUIRES_CUDA_TRITON
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("use_low_prec", [False, True])
def test_cuda_online_softmax_triton_multitile_parity(causal: bool, use_low_prec: bool) -> None:
    dtype = _gpu_low_precision_dtype() if use_low_prec else torch.float32
    torch.manual_seed(12)
    # Non-power-of-2 width N=1537 with forced block_size=128 exercises 13 streaming tiles!
    x = torch.randn((137, 1537), device="cuda", dtype=dtype)

    ref = online_softmax_ref(x, causal=causal)
    tri = online_softmax_triton(x, causal=causal, block_size=128)

    atol = 1e-2 if use_low_prec else 1e-5
    rtol = 1e-2 if use_low_prec else 1e-4
    torch.testing.assert_close(tri, ref, atol=atol, rtol=rtol)


@REQUIRES_CUDA_TRITON
@pytest.mark.parametrize("width", [3584, 5120, 1537])
@pytest.mark.parametrize("use_low_prec", [False, True])
def test_cuda_swiglu_triton_parity(width: int, use_low_prec: bool) -> None:
    dtype = _gpu_low_precision_dtype() if use_low_prec else torch.float32
    torch.manual_seed(13)
    gate = torch.randn((137, width), device="cuda", dtype=dtype)
    up = torch.randn((137, width), device="cuda", dtype=dtype)

    ref = swiglu_ref(gate, up)
    tri = swiglu_triton(gate, up)

    atol = 1e-2 if use_low_prec else 1e-5
    rtol = 1e-2 if use_low_prec else 1e-4
    torch.testing.assert_close(tri, ref, atol=atol, rtol=rtol)
