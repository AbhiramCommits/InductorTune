"""Host calibration of the analytic cost model.

Real CPU wall-clock measurements of the tiled reference kernels are compared
to the model's predictions. ``theta`` (compute efficiency, DMA efficiency,
latency scale, launch scale) is fitted on log-ratio residuals so the model's
absolute scale and config ranking reflect the machine in front of it. On a
CUDA host the same routine measures Triton kernels instead.
"""

from __future__ import annotations

import time
from typing import Any

import torch

from inductortune.accel_spec import SPECS
from inductortune.cost_model import (
    CalibrationSample,
    calibrate,
    load_theta,
    simulate,
)
from inductortune.env import DEVICE, EXEC_BACKEND, capability_banner
from inductortune.harness import measure
from inductortune.legality import prune
from inductortune.lowering import (
    AttentionTemplate,
    ElementwiseTemplate,
    GemmTemplate,
    chain_from_function,
)
from inductortune.search_space import KernelConfig, attention_space, elementwise_space, gemm_space

__all__ = ["build_samples", "calibrate_host"]

_GEMM_SHAPES = [(128, 128, 128), (256, 256, 256), (512, 512, 512), (1, 1024, 512), (512, 384, 256), (256, 512, 128), (384, 256, 512)]
_ATTN_SHAPES = [(1, 2, 64, 32), (1, 4, 128, 64)]
_EW_NUMELS = [65536, 262144]


def _pick(space: list[KernelConfig], count: int) -> list[KernelConfig]:
    if not space:
        return []
    if len(space) <= count:
        return space
    step = max(1, len(space) // count)
    return [space[i * step] for i in range(count)][:count]


def build_samples(smoke: bool = False) -> list[CalibrationSample]:
    spec = SPECS["cnm_v1"]
    samples: list[CalibrationSample] = []
    gemm = GemmTemplate()
    attn = AttentionTemplate()
    ew = ElementwiseTemplate()
    ew._chain = chain_from_function(
        lambda x: torch.nn.functional.gelu(x) * 2.0 + 1.0, torch.randn(8, device=DEVICE)
    )

    gemm_shapes = _GEMM_SHAPES[:3] if smoke else _GEMM_SHAPES
    for (m, n, k) in gemm_shapes:
        problem = {
            "op": "gemm",
            "M": m,
            "N": n,
            "K": k,
            "batch": 1,
            "dtype": "float32",
            "elem_bytes": 4,
        }
        space, _ = prune(gemm_space(spec, m, n, k), spec, problem)
        picks = _pick(space, 4 if not smoke else 2)
        inputs = gemm.make_inputs(problem, DEVICE)
        for cfg in picks:
            def fn(c=cfg, problem=problem, inputs=inputs):
                return gemm.run_reference(c, problem, inputs)

            meas = measure(fn, warmup=1, iters=3, flops=2.0 * m * n * k)
            samples.append(CalibrationSample(problem=problem, config=cfg, measured_ns=meas.median_ns))

    attn_shapes = _ATTN_SHAPES[:1] if smoke else _ATTN_SHAPES
    for (b, h, s, d) in attn_shapes:
        problem = {
            "op": "attention",
            "B": b,
            "H": h,
            "S": s,
            "D": d,
            "dtype": "float32",
            "elem_bytes": 4,
            "causal": False,
        }
        space, _ = prune(attention_space(spec, b, h, s, d), spec, problem)
        picks = _pick(space, 2)
        inputs = attn.make_inputs(problem, DEVICE)
        for cfg in picks:
            def fn(c=cfg, problem=problem, inputs=inputs):
                return attn.run_reference(c, problem, inputs)

            meas = measure(fn, warmup=1, iters=2, flops=4.0 * b * h * s * s * d)
            samples.append(CalibrationSample(problem=problem, config=cfg, measured_ns=meas.median_ns))

    for numel in (_EW_NUMELS[:1] if smoke else _EW_NUMELS):
        problem = {
            "op": "elementwise",
            "numel": numel,
            "shape": [numel],
            "input_shapes": [[numel]],
            "n_inputs": 1,
            "n_ops": 4,
            "dtype": "float32",
            "elem_bytes": 4,
        }
        space, _ = prune(elementwise_space(spec, numel), spec, problem)
        picks = _pick(space, 2)
        inputs = ew.make_inputs(problem, DEVICE)
        for cfg in picks:
            def fn(c=cfg, problem=problem, inputs=inputs):
                return ew.run_reference(c, problem, inputs)

            meas = measure(fn, warmup=1, iters=3, flops=4.0 * numel)
            samples.append(CalibrationSample(problem=problem, config=cfg, measured_ns=meas.median_ns))

    return samples


def calibrate_host(smoke: bool = False, save: bool = True) -> dict[str, Any]:
    spec = SPECS["cnm_v1"]
    t0 = time.perf_counter()
    samples = build_samples(smoke=smoke)
    if not samples:
        raise RuntimeError("calibration produced no samples")
    before = load_theta()
    result = calibrate(samples, spec, initial=before, save=save)
    elapsed = time.perf_counter() - t0
    rows = []
    for s in samples:
        pred_before = simulate(s.config, s.problem, spec, theta=before)
        pred_after = simulate(s.config, s.problem, spec, theta=result.theta)
        rows.append(
            {
                "label": s.label or s.problem.get("op"),
                "problem": s.problem,
                "config": s.config.to_dict(),
                "measured_ns": round(s.measured_ns, 3),
                "predicted_ns_before": round(pred_before.total_ns, 3),
                "predicted_ns_after": round(pred_after.total_ns, 3),
                "raw_spec_ns": round(pred_after.raw_total_ns, 3),
            }
        )
    return {
        "exec_backend": EXEC_BACKEND,
        "host": capability_banner(),
        "spec": spec.describe(),
        "sim_backend": result.sim_backend,
        "theta": result.theta.to_dict(),
        "mae_ns": result.mae_ns,
        "mape_pct": result.mape_pct,
        "baseline_mape_pct": result.baseline_mape_pct,
        "holdout_mape_pct": result.holdout_mape_pct,
        "spearman": result.spearman,
        "n_samples": result.n_samples,
        "n_holdout": result.n_holdout,
        "optimizer_cost": result.optimizer_cost,
        "calibration_wall_s": elapsed,
        "samples": rows,
        "cuda_note": "not measured on this host (no CUDA)" if not torch.cuda.is_available() else "",
    }
