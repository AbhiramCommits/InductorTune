"""Cost-model monotonicity, roofline classification, C++/Python agreement, calibration."""

from __future__ import annotations

import math

import pytest

from inductortune import SPECS
from inductortune.cost_model import (
    CalibrationSample,
    Theta,
    calibrate,
    load_theta,
    simulate,
)
from inductortune.legality import prune
from inductortune.search_space import KernelConfig, gemm_space

SPEC = SPECS["cnm_v1"]


def _gemm_problem(m=512, n=512, k=512):
    return {"op": "gemm", "M": m, "N": n, "K": k, "dtype": "float32", "elem_bytes": 4}


def _cfg(bm=64, bn=64, bk=64, **kwargs):
    base = dict(
        block_m=bm,
        block_n=bn,
        block_k=bk,
        group_m=1,
        num_warps=4,
        num_stages=2,
        grid_mapping="row_major",
        load_style="dma_double_buffered",
    )
    base.update(kwargs)
    return KernelConfig(**base)


def test_bigger_k_moves_more_dma_bytes() -> None:
    a = simulate(_cfg(), _gemm_problem(k=256), SPEC)
    b = simulate(_cfg(), _gemm_problem(k=1024), SPEC)
    assert b.bytes_moved > a.bytes_moved
    assert b.dma_ns > a.dma_ns
    assert b.flops > a.flops


def test_roofline_regime_classification() -> None:
    # Elementwise: ~2 FLOP/byte, far below the 125 FLOP/byte machine balance.
    ew = {
        "op": "elementwise",
        "numel": 1 << 20,
        "n_ops": 2,
        "n_inputs": 1,
        "dtype": "float32",
        "elem_bytes": 4,
    }
    ew_cost = simulate(KernelConfig(1024, 1, 1), ew, SPEC)
    assert ew_cost.roofline_bound == "bandwidth"
    # A huge-K GEMM with very large tiles is compute-bound (AI > balance).
    big = _gemm_problem(m=4096, n=4096, k=16384)
    big_cost = simulate(_cfg(bm=1024, bn=1024, bk=128), big, SPEC)
    assert big_cost.arithmetic_intensity >= SPEC.machine_balance
    assert big_cost.roofline_bound == "compute"


def test_cpp_and_python_simulator_agree() -> None:
    from inductortune import sim_core

    cpp = sim_core.load_cpp_core()
    args = (7, 11, 1234.5, 98765.4, 64000.0, 512.0, 600.0, 2, 0.5)
    py = sim_core.python_tile_loop(*args)
    if cpp is None:
        pytest.skip(f"C++ simulator unavailable: {sim_core._CPP_ERROR}")
    core = cpp.simulate_tile_loop(*args)
    for a, b in zip(py, core, strict=True):
        assert math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)


def test_placement_changes_prediction() -> None:
    from inductortune.placement import PlacementLocation, TensorPlacement

    problem = _gemm_problem()
    cfg = _cfg()
    hbm = simulate(cfg, problem, SPEC, placements={"a": TensorPlacement(PlacementLocation.HBM)})
    sram = simulate(
        cfg, problem, SPEC, placements={"a": TensorPlacement(PlacementLocation.ON_CHIP_SRAM)}
    )
    near = simulate(
        cfg, problem, SPEC, placements={"a": TensorPlacement(PlacementLocation.NEAR_MEMORY_BANK)}
    )
    assert sram.bytes_moved < hbm.bytes_moved
    assert near.dma_ns < hbm.dma_ns


def test_calibration_recovers_scale_and_improves_mape() -> None:
    truth = Theta(compute_eff=0.35, dma_eff=0.22, latency_scale=1.8, launch_scale=2.5)
    problems = [
        _gemm_problem(m, n, k)
        for (m, n, k) in [(128, 128, 128), (256, 256, 256), (512, 256, 512), (256, 512, 128)]
    ]
    samples = []
    for problem in problems:
        configs = gemm_space(SPEC, problem["M"], problem["N"], problem["K"])
        legal, _ = prune(configs, SPEC, problem)
        assert legal, f"no legal configs for {problem}"
        for cfg in legal[:2]:
            predicted_truth = simulate(cfg, problem, SPEC, theta=truth).total_ns
            samples.append(
                CalibrationSample(problem=problem, config=cfg, measured_ns=predicted_truth)
            )
    initial = Theta()
    initial_mape = float(
        sum(
            abs(simulate(s.config, s.problem, SPEC, theta=initial).total_ns - s.measured_ns)
            / s.measured_ns
            for s in samples
        )
        / len(samples)
        * 100
    )
    result = calibrate(samples, SPEC, initial=initial, save=False)
    assert result.mape_pct < initial_mape
    assert result.holdout_mape_pct is not None
    assert result.holdout_mape_pct < initial_mape
    assert result.spearman > 0.5
    assert result.theta.compute_eff < 1.5


def test_theta_roundtrip(tmp_path) -> None:
    theta = load_theta()
    path = tmp_path / "theta.json"
    from inductortune.cost_model import save_theta

    save_theta(theta, path)
    assert load_theta(path).to_dict().keys() == theta.to_dict().keys()
