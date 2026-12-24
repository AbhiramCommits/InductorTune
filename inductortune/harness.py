"""Benchmark harness: real timings with outlier rejection.

On CUDA, timings use ``torch.cuda.Event``; on CPU they use
``time.perf_counter_ns`` with a fixed warmup and iteration count. Each
measurement reports median plus p10/p90, standard deviation, and achieved
GFLOP/s and GB/s against the accelerator spec's roofline.
"""

from __future__ import annotations

import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import torch

from inductortune.accel_spec import AcceleratorSpec
from inductortune.cost_model import simulate
from inductortune.env import CUDA_AVAILABLE, CUDA_TRITON, DEVICE
from inductortune.execute import OutOfResources, exact_configs
from inductortune.legality import PruneReport
from inductortune.search_space import KernelConfig

__all__ = ["Measurement", "TuningResult", "measure", "benchmark_topk"]


@dataclass
class Measurement:
    median_ns: float
    p10_ns: float
    p90_ns: float
    mean_ns: float
    stddev_ns: float
    samples_ns: list[float]
    iters: int
    warmup: int
    timer: str
    flops: float = 0.0
    bytes_moved: float = 0.0
    gflops: float = 0.0
    gbps: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["samples_ns"] = [round(x, 1) for x in self.samples_ns]
        return data


def _sync() -> None:
    if CUDA_AVAILABLE:
        torch.cuda.synchronize()


def _reject_outliers(samples: list[float]) -> list[float]:
    if len(samples) < 4:
        return samples
    med = statistics.median(samples)
    deviations = [abs(s - med) for s in samples]
    mad = statistics.median(deviations)
    if mad <= 0:
        return samples
    kept = [s for s in samples if abs(s - med) <= 5.0 * mad]
    return kept if len(kept) >= 3 else samples


def measure(
    fn: Callable[[], Any],
    *,
    warmup: int = 2,
    iters: int = 5,
    flops: float = 0.0,
    bytes_moved: float = 0.0,
) -> Measurement:
    """Time ``fn`` with warmup plus a pinned number of measured iterations."""
    warmup = max(0, int(warmup))
    iters = max(1, int(iters))
    for _ in range(warmup):
        fn()
    _sync()
    samples: list[float] = []
    use_cuda = CUDA_AVAILABLE and DEVICE.type == "cuda"
    if use_cuda:  # pragma: no cover - GPU only
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(float(start.elapsed_time(end)) * 1e6)
        timer = "cuda_event"
    else:
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            fn()
            t1 = time.perf_counter_ns()
            samples.append(float(t1 - t0))
        timer = "perf_counter_ns"
    kept = sorted(_reject_outliers(samples))
    median = float(statistics.median(kept))
    p10 = float(kept[max(0, int(0.1 * (len(kept) - 1)))])
    p90 = float(kept[min(len(kept) - 1, int(0.9 * (len(kept) - 1)))])
    mean = float(statistics.fmean(kept))
    stddev = float(statistics.pstdev(kept)) if len(kept) > 1 else 0.0
    return Measurement(
        median_ns=median,
        p10_ns=p10,
        p90_ns=p90,
        mean_ns=mean,
        stddev_ns=stddev,
        samples_ns=kept,
        iters=len(kept),
        warmup=warmup,
        timer=timer,
        flops=flops,
        bytes_moved=bytes_moved,
        gflops=flops / median if median > 0 else 0.0,
        gbps=bytes_moved / median if median > 0 else 0.0,
    )


@dataclass
class TuningResult:
    op: str
    problem: dict[str, Any]
    best_config: KernelConfig
    predicted_ns: float
    measured_ns: float
    baseline_ns: float
    baseline_name: str
    speedup_vs_baseline: float
    simulated_speedup_vs_baseline: float
    candidates: int
    legal: int
    benchmarked: int
    prune_report: PruneReport
    table: list[dict[str, Any]]
    tuning_time_s: float
    exec_backend: str
    cache_hit: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "problem": self.problem,
            "best_config": self.best_config.to_dict(),
            "predicted_ns": self.predicted_ns,
            "measured_ns": self.measured_ns,
            "baseline_ns": self.baseline_ns,
            "baseline_name": self.baseline_name,
            "speedup_vs_baseline": self.speedup_vs_baseline,
            "simulated_speedup_vs_baseline": self.simulated_speedup_vs_baseline,
            "candidates": self.candidates,
            "legal": self.legal,
            "benchmarked": self.benchmarked,
            "prune_report": self.prune_report.to_dict(),
            "table": self.table,
            "tuning_time_s": self.tuning_time_s,
            "exec_backend": self.exec_backend,
            "cache_hit": self.cache_hit,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TuningResult:
        report = PruneReport(
            total=data["prune_report"]["total"],
            legal=data["prune_report"]["legal"],
            rejected_by_rule=dict(data["prune_report"].get("rejected_by_rule", {})),
            examples=dict(data["prune_report"].get("examples", {})),
            per_rule_failures=dict(data["prune_report"].get("per_rule_failures", {})),
        )
        return cls(
            op=data["op"],
            problem=data["problem"],
            best_config=KernelConfig.from_dict(data["best_config"]),
            predicted_ns=data["predicted_ns"],
            measured_ns=data["measured_ns"],
            baseline_ns=data["baseline_ns"],
            baseline_name=data["baseline_name"],
            speedup_vs_baseline=data["speedup_vs_baseline"],
            simulated_speedup_vs_baseline=data["simulated_speedup_vs_baseline"],
            candidates=data["candidates"],
            legal=data["legal"],
            benchmarked=data["benchmarked"],
            prune_report=report,
            table=data["table"],
            tuning_time_s=data["tuning_time_s"],
            exec_backend=data["exec_backend"],
            cache_hit=data.get("cache_hit", False),
            extra=data.get("extra", {}),
        )


def benchmark_topk(
    configs: Sequence[KernelConfig],
    *,
    problem: dict[str, Any],
    spec: AcceleratorSpec,
    runner: Callable[[KernelConfig], Callable[[], Any]],
    baseline: Callable[[], Any],
    baseline_name: str,
    top_k: int = 8,
    warmup: int = 2,
    iters: int = 5,
    placements: Any = None,
    baseline_config: KernelConfig | None = None,
    flops: float | None = None,
    bytes_moved: float | None = None,
    extra: dict[str, Any] | None = None,
) -> TuningResult:
    """Benchmark ``top_k`` configs that fit and pick the fastest.

    For the simulated accelerator these are the best by cost model. On a GPU they are a
    fixed random sample: there the model's matmul picks were worse than chance
    (``results/gpu/cost_model.json``).
    """
    t_start = time.perf_counter()
    predicted = {c.key: simulate(c, problem, spec, placements=placements) for c in configs}
    ranked = sorted(configs, key=lambda c: predicted[c.key].total_ns)
    rank_of = {cfg.key: rank for rank, cfg in enumerate(ranked)}
    if not spec.scratchpad:
        ranked = sorted(configs, key=lambda c: c.key)
        random.Random(0).shuffle(ranked)
    # Benchmark each distinct executable tile once, in this order. A config that
    # does not fit on the GPU makes room for the next one.
    distinct: list[KernelConfig] = []
    seen: set[tuple[Any, ...]] = set()
    op = problem.get("op", "gemm")
    for cfg in ranked:
        key = cfg.execution_key(op, on_gpu=CUDA_TRITON)
        if key in seen:
            continue
        seen.add(key)
        distinct.append(cfg)

    flops = flops if flops is not None else _problem_flops(problem)
    bytes_moved = (
        bytes_moved
        if bytes_moved is not None
        else next(iter(predicted.values())).bytes_moved
    )

    table: list[dict[str, Any]] = []
    best_measured: tuple[float, KernelConfig] | None = None
    did_not_fit = 0
    for cfg in distinct:
        if len(table) >= max(1, int(top_k)):
            break
        fn = runner(cfg)
        try:
            with exact_configs():
                m = measure(fn, warmup=warmup, iters=iters, flops=flops)
        except OutOfResources:
            did_not_fit += 1
            continue
        row = {
            "rank_predicted": rank_of[cfg.key],
            "config": cfg.to_dict(),
            "predicted_ns": round(predicted[cfg.key].total_ns, 3),
            "predicted_raw_spec_ns": round(predicted[cfg.key].raw_total_ns, 3),
            "measured_ns": round(m.median_ns, 3),
            "measured_p10_ns": round(m.p10_ns, 3),
            "measured_p90_ns": round(m.p90_ns, 3),
            "measured_gflops": round(m.gflops, 3),
            "measured_gbps": round(m.gbps, 3),
            "sram_bytes": predicted[cfg.key].sram_bytes_used,
            "roofline_bound": predicted[cfg.key].roofline_bound,
        }
        table.append(row)
        if best_measured is None or m.median_ns < best_measured[0]:
            best_measured = (m.median_ns, cfg)

    baseline_m = measure(baseline, warmup=warmup, iters=iters, flops=flops)
    if best_measured is None:
        raise RuntimeError(f"none of the {did_not_fit} configs fits on this GPU")
    best_ns, best_cfg = best_measured
    # Simulated speedup against a fixed vendor-like baseline config.
    sim_best = predicted[best_cfg.key].total_ns
    if baseline_config is not None:
        sim_base = simulate(baseline_config, problem, spec, placements=placements).total_ns
    else:
        sim_base = max(p.total_ns for p in predicted.values())
    tune_time = time.perf_counter() - t_start
    return TuningResult(
        op=problem.get("op", "unknown"),
        problem=problem,
        best_config=best_cfg,
        predicted_ns=predicted[best_cfg.key].total_ns,
        measured_ns=best_ns,
        baseline_ns=baseline_m.median_ns,
        baseline_name=baseline_name,
        speedup_vs_baseline=baseline_m.median_ns / best_ns if best_ns > 0 else 0.0,
        simulated_speedup_vs_baseline=sim_base / sim_best if sim_best > 0 else 0.0,
        candidates=len(configs),
        legal=len(configs),
        benchmarked=len(table),
        prune_report=PruneReport(total=len(configs), legal=len(configs)),
        table=table,
        tuning_time_s=tune_time,
        exec_backend=predicted[best_cfg.key].sim_backend,
        extra={**(extra or {}), "did_not_fit": did_not_fit},
    )


def _problem_flops(problem: dict[str, Any]) -> float:
    op = problem.get("op")
    if op == "gemm":
        return 2.0 * problem["M"] * problem["N"] * problem["K"] * problem.get("batch", 1)
    if op == "attention":
        return 4.0 * problem["B"] * problem["H"] * problem["S"] * problem.get("S_KV", problem["S"]) * problem["D"]
    return float(problem.get("numel", 1)) * float(problem.get("n_ops", 4))
