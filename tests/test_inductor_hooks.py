"""Inductor autotune hook and placement-aware Triton autotuner tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch._inductor.config as inductor_config

from inductortune import SPECS
from inductortune.env import CUDA_TRITON
from inductortune.inductor_hooks import (
    STATS,
    PlacementAwareAutotuner,
    _filter_choices,
    hooks_installed,
    install_hooks_context,
    install_inductor_hooks,
    parse_choice_config,
    uninstall_inductor_hooks,
)
from inductortune.search_space import KernelConfig, gemm_space

SPEC = SPECS["cnm_v1"]
PROBLEM = {"op": "gemm", "M": 1024, "N": 1024, "K": 1024, "dtype": "float32", "elem_bytes": 4}


class DummyChoice:
    def __init__(self, bm, bn, bk, warps=4, stages=2):
        self.config = SimpleNamespace(
            kwargs={"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
            num_warps=warps,
            num_stages=stages,
        )
        self.name = f"triton_BLOCK_M={bm},BLOCK_N={bn},BLOCK_K={bk}"

    def __repr__(self) -> str:
        return self.name


def test_hooks_install_uninstall_are_idempotent() -> None:
    uninstall_inductor_hooks()
    install_inductor_hooks(SPEC, top_k=4)
    first = hooks_installed()
    install_inductor_hooks(SPEC, top_k=4)
    assert hooks_installed() is first
    uninstall_inductor_hooks()
    uninstall_inductor_hooks()
    assert hooks_installed() is False
    assert STATS.version_guard in ("ok", "") or STATS.version_guard.startswith("fallback shim")
    uninstall_inductor_hooks()


def test_parse_choice_config_extracts_tiles() -> None:
    cfg = parse_choice_config(DummyChoice(64, 128, 32, warps=8, stages=3))
    assert cfg is not None
    assert (cfg.block_m, cfg.block_n, cfg.block_k) == (64, 128, 32)
    assert cfg.num_warps == 8
    assert cfg.num_stages == 3


def test_filter_choices_keeps_topk_and_drops_illegal() -> None:
    choices = [DummyChoice(16, 16, 16), DummyChoice(128, 128, 64), DummyChoice(256, 256, 128)]
    kept, report = _filter_choices(choices, PROBLEM, top_k=2)
    assert report is not None
    assert 1 <= len(kept) <= 2
    assert report.legal >= 1
    # 16x16x16 is illegal: burst below the minimum for a 1024-wide problem.
    assert all(c.config.kwargs["BLOCK_M"] >= 64 for c in kept)


def test_filter_choices_never_removes_only_choice() -> None:
    choices = [DummyChoice(16, 16, 16)]
    kept, report = _filter_choices(choices, PROBLEM, top_k=4)
    assert len(kept) == 1
    assert report is not None


def test_numerics_unchanged_with_hooks_installed() -> None:
    a = torch.randn(64, 64)
    b = torch.randn(64, 64)
    with inductor_config.patch(
        max_autotune=True,
        max_autotune_gemm_backends="ATEN",
        force_disable_caches=True,
    ):
        with install_hooks_context(SPEC, None, top_k=4):
            fn = torch.compile(lambda x, y: torch.mm(x, y), backend="inductor", fullgraph=True)
            out = fn(a, b)
    torch.testing.assert_close(out, torch.mm(a, b), rtol=1e-4, atol=1e-4)


def test_placement_aware_autotuner_prunes_and_benchmarks_topk() -> None:
    from inductortune.lowering import GemmTemplate

    problem = {
        "op": "gemm",
        "M": 128,
        "N": 128,
        "K": 128,
        "dtype": "float32",
        "elem_bytes": 4,
    }
    template = GemmTemplate()
    inputs = template.make_inputs(problem, torch.device("cpu"))
    tuner = PlacementAwareAutotuner(
        gemm_space(SPEC, 128, 128, 128), problem, spec=SPEC, top_k=2, warmup=0, iters=1
    )
    result = tuner.tune(
        lambda cfg: (lambda: template.run_reference(cfg, problem, inputs)),
        baseline=lambda: torch.mm(inputs[0], inputs[1]),
        baseline_name="torch.mm eager",
    )
    assert result.candidates > result.legal
    assert result.legal > 0
    assert result.benchmarked == 2
    assert tuner.skipped > 0
    assert tuner.best_config is not None
    assert result.extra["skipped_by_pruning"] == tuner.skipped


def test_placement_aware_autotuner_decorator_on_cpu_is_passthrough() -> None:
    problem = {
        "op": "gemm",
        "M": 64,
        "N": 64,
        "K": 64,
        "dtype": "float32",
        "elem_bytes": 4,
    }
    tuner = PlacementAwareAutotuner(
        [KernelConfig(64, 64, 64), KernelConfig(256, 256, 128)],
        problem,
        spec=SPEC,
        top_k=1,
    )

    def kernel(x):
        return x + 1

    wrapped = tuner(kernel)
    assert callable(wrapped)
    assert hasattr(wrapped, "inductortune_autotuner")
    assert isinstance(wrapped.inductortune_ranked_configs, list)


@pytest.mark.skipif(not CUDA_TRITON, reason="CUDA + Triton only")
def test_gpu_placement_autotuner_produces_triton_configs() -> None:  # pragma: no cover
    problem = {
        "op": "gemm",
        "M": 256,
        "N": 256,
        "K": 256,
        "dtype": "float32",
        "elem_bytes": 4,
    }
    tuner = PlacementAwareAutotuner(
        gemm_space(SPEC, 256, 256, 256), problem, spec=SPEC, top_k=2
    )
    assert tuner.triton_configs()
