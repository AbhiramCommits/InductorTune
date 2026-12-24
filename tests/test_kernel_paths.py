"""Shapes, scales and masks that the tuned ops must get right on every path.

On a CPU host these run the tiled reference. With CUDA and Triton the same cases run
the Triton kernels, and ``EXECUTIONS`` proves that they did.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import inductortune.backend as backend
from inductortune.env import CUDA_TRITON, DEVICE
from inductortune.execute import EXECUTIONS, run_attention, run_elementwise, run_gemm
from inductortune.lowering import chain_from_function
from inductortune.search_space import KernelConfig

IMPL = "triton" if CUDA_TRITON else "reference"


def _rand(*shape, dtype=torch.float32):
    return torch.randn(shape, dtype=dtype, device=DEVICE)


def _compiled(fn, *args):
    torch._dynamo.reset()
    EXECUTIONS.clear()
    with torch.no_grad():
        out = torch.compile(fn, backend="inductortune", fullgraph=True)(*args)
    assert not (backend.backend_info() or {}).get("fallback"), backend.backend_info().get("error")
    return out


def _manual_attention(scale, mask=None):
    def fn(q, k, v):
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        return torch.matmul(torch.softmax(scores, dim=-1), v)

    return fn


@pytest.mark.parametrize("op", ["mm", "bmm", "addmm"])
def test_gemm_ops_run_the_tuned_kernel(op) -> None:
    args = {
        "mm": (_rand(100, 70), _rand(70, 130)),
        "bmm": (_rand(3, 100, 70), _rand(3, 70, 130)),
        "addmm": (_rand(130), _rand(100, 70), _rand(70, 130)),
    }[op]
    fn = getattr(torch, op)
    out = _compiled(lambda *a: fn(*a), *args)
    assert torch.allclose(out, fn(*args), atol=1e-3)
    assert set(EXECUTIONS) == {("gemm", IMPL)}


@pytest.mark.parametrize("mapping", ["row_major", "col_major", "swizzle_grouped"])
def test_gemm_grid_mappings_cover_every_tile(mapping) -> None:
    a, b = _rand(200, 90), _rand(90, 300)
    cfg = KernelConfig(32, 64, 32, group_m=8, grid_mapping=mapping)
    assert torch.allclose(run_gemm(a, b, cfg), a @ b, atol=1e-3)


@pytest.mark.skipif(not CUDA_TRITON, reason="CUDA + Triton only")
@pytest.mark.parametrize("tf32", [False, True])
def test_kernels_follow_the_tf32_setting_of_pytorch(tf32) -> None:  # pragma: no cover - GPU only
    a, b = _rand(256, 256), _rand(256, 256)
    exact = a.double() @ b.double()
    before = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        error = (run_gemm(a, b, KernelConfig(64, 64, 32)) - exact).abs().max().item()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before
    assert (error > 1e-3) == tf32


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_attention_keeps_the_scale_of_the_graph(scale) -> None:
    args = _rand(2, 4, 20, 32), _rand(2, 4, 20, 32), _rand(2, 4, 20, 32)
    fn = _manual_attention(scale)
    assert torch.allclose(_compiled(fn, *args), fn(*args), atol=1e-4)
    assert set(EXECUTIONS) == {("attention", IMPL)}


@pytest.mark.parametrize("kwargs", [{}, {"is_causal": True}, {"scale": 0.3}])
def test_sdpa_is_matched(kwargs) -> None:
    args = _rand(2, 4, 100, 48), _rand(2, 4, 100, 48), _rand(2, 4, 100, 48)

    def fn(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, **kwargs)

    assert torch.allclose(_compiled(fn, *args), fn(*args), atol=1e-4)
    assert set(EXECUTIONS) == {("attention", IMPL)}


def test_attention_with_different_query_and_key_lengths() -> None:
    q, k, v = _rand(1, 2, 1, 32), _rand(1, 2, 200, 32), _rand(1, 2, 200, 32)
    fn = _manual_attention(32**-0.5)
    assert torch.allclose(_compiled(fn, q, k, v), fn(q, k, v), atol=1e-4)
    problem = backend.backend_info()["matches"][0]["problem"]
    assert (problem["S"], problem["S_KV"]) == (1, 200)


def test_attention_when_the_first_key_block_is_fully_masked() -> None:
    q, k, v = _rand(2, 2, 20, 32), _rand(2, 2, 200, 32), _rand(2, 2, 200, 32)
    mask = torch.ones(1, 200, dtype=torch.bool, device=DEVICE)
    mask[:, :150] = False
    fn = _manual_attention(32**-0.5, mask)
    out = _compiled(fn, q, k, v)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, fn(q, k, v), atol=1e-4)


def test_attention_with_a_per_batch_mask() -> None:
    args = _rand(2, 4, 20, 32), _rand(2, 4, 20, 32), _rand(2, 4, 20, 32)
    mask = torch.ones(2, 1, 1, 20, dtype=torch.bool, device=DEVICE)
    mask[1, ..., :18] = False
    fn = _manual_attention(32**-0.5, mask)
    assert torch.allclose(_compiled(fn, *args), fn(*args), atol=1e-4)


@pytest.mark.parametrize("length", [64, 100])
@pytest.mark.parametrize("head_dim", [24, 64])
def test_attention_ignores_padding_past_the_last_key(length, head_dim) -> None:
    q, k, v = (_rand(1, 2, length, head_dim) for _ in range(3))
    for block_n in (16, 128):
        out = run_attention(q, k, v, None, KernelConfig(64, block_n, 32))
        assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-4)


CHAINS = {
    "gelu": lambda x: F.gelu(x) * 2.0 + 1.0,
    "gelu_tanh": lambda x: F.gelu(x, approximate="tanh") - 0.5,
    "clamp": lambda x: torch.clamp(x, -0.5, 0.75) / 3.0,
    "sigmoid": lambda x: torch.sigmoid(x).neg().exp(),
    "tanh_pow": lambda x: torch.tanh(x).pow(2) + 1.0,
    "rsqrt": lambda x: torch.rsqrt(F.relu(x) + 1.0),
    "alpha": lambda x: torch.add(F.silu(x), 2.0, alpha=3.0),
}


@pytest.mark.parametrize("name", CHAINS)
def test_pointwise_chains(name) -> None:
    fn = CHAINS[name]
    x = _rand(70, 33)
    chain = chain_from_function(fn, x)
    assert chain.triton_source is not None
    compile(chain.triton_source, name, "exec")
    EXECUTIONS.clear()
    out = run_elementwise(chain, [x], KernelConfig(256, 1, 1, num_warps=4))
    assert torch.allclose(out, fn(x), atol=1e-5)
    assert set(EXECUTIONS) == {("elementwise", IMPL)}


def test_pointwise_chain_with_broadcast_inputs() -> None:
    a, c = _rand(8), _rand(4, 8)

    def fn(x, y):
        return (torch.relu(x) + y) * 2.0

    out = _compiled(fn, a, c)
    assert out.shape == (4, 8)
    assert torch.allclose(out, fn(a, c), atol=1e-6)


def test_unsupported_chain_has_no_triton_source() -> None:
    assert chain_from_function(lambda x: x.pow(1.7) + 1.0, _rand(8)).triton_source is None


def test_execution_key_separates_kernels_only_where_they_differ() -> None:
    a = KernelConfig(64, 64, 32, num_stages=2, load_style="dma_bulk", grid_mapping="row_major")
    assert a.execution_key("gemm", True) == a.copy_with(load_style="streaming").execution_key("gemm", True)
    assert a.execution_key("gemm", True) != a.copy_with(num_stages=3).execution_key("gemm", True)
    assert a.execution_key("gemm", False) == a.copy_with(num_stages=3).execution_key("gemm", False)
    assert a.execution_key("attention", True) == a.copy_with(block_k=64).execution_key("attention", True)


def test_tuner_times_the_kernel_that_will_run() -> None:
    from inductortune.accel_spec import SPECS
    from inductortune.lowering import AttentionTemplate, GemmTemplate
    from inductortune.tuner import TuneOptions, tune_problem

    options = TuneOptions(top_k=1, warmup=0, iters=1, use_cache=False)
    base = {"dtype": "float32", "elem_bytes": 4}
    EXECUTIONS.clear()
    tune_problem({"op": "gemm", "M": 128, "N": 128, "K": 128, "batch": 1, **base},
                 SPECS["cnm_v1"], GemmTemplate(), options=options)
    tune_problem({"op": "attention", "B": 1, "H": 2, "S": 64, "D": 32, "causal": False, **base},
                 SPECS["cnm_v1"], AttentionTemplate(), options=options)
    assert set(EXECUTIONS) == {("gemm", IMPL), ("attention", IMPL)}


@pytest.mark.skipif(not CUDA_TRITON, reason="CUDA + Triton only")
def test_profiler_sees_the_triton_kernels() -> None:  # pragma: no cover - GPU only
    from torch.profiler import ProfilerActivity, profile

    a, b = _rand(256, 256), _rand(256, 256)
    torch._dynamo.reset()
    compiled = torch.compile(lambda x, y: torch.mm(x, y), backend="inductortune")
    with torch.no_grad():
        compiled(a, b)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            compiled(a, b)
            torch.cuda.synchronize()
    names = {e.key for e in prof.key_averages()}
    if not any("cuda" in n.lower() for n in names):
        pytest.skip("CUDA activity tracing is not available on this host")
    assert any("inductortune_gemm_kernel" in n for n in names), names


def test_a_config_that_does_not_fit_is_shrunk_unless_it_is_being_timed() -> None:
    from inductortune.execute import OutOfResources, exact_configs, launch_fitting

    tried = []

    def launch(cfg):
        tried.append((cfg.block_m, cfg.block_n, cfg.num_stages))
        if cfg.block_m * cfg.block_n * cfg.num_stages > 64 * 64:
            raise OutOfResources("shared memory", 2, 1) if CUDA_TRITON else OutOfResources()
        return torch.zeros(1)

    config = KernelConfig(128, 64, 32, num_stages=2)
    with exact_configs(), pytest.raises(OutOfResources):
        launch_fitting("test", torch.float32, launch, config)
    assert tried == [(128, 64, 2)]
    launch_fitting("test", torch.float32, launch, config)
    assert tried[1:] == [(128, 64, 2), (128, 64, 1), (64, 64, 1)]
    launch_fitting("test", torch.float32, launch, config)
    assert tried[4:] == [(64, 64, 1)]


def test_the_tuner_skips_configs_that_do_not_fit() -> None:
    from inductortune.accel_spec import SPECS
    from inductortune.execute import OutOfResources
    from inductortune.harness import benchmark_topk

    def runner(cfg):
        def run():
            if cfg.block_m > 32:
                raise OutOfResources("shared memory", 2, 1) if CUDA_TRITON else OutOfResources()

        return run

    problem = {"op": "gemm", "M": 256, "N": 256, "K": 256, "dtype": "float32", "elem_bytes": 4}
    configs = [KernelConfig(m, 64, 32) for m in (256, 128, 64, 32, 16)]
    result = benchmark_topk(configs, problem=problem, spec=SPECS["cnm_v1"], runner=runner,
                            baseline=lambda: None, baseline_name="nothing", top_k=2)
    assert result.benchmarked == 2
    assert result.best_config.block_m <= 32
