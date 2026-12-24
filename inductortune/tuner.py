"""Tuning orchestration: prune -> rank -> top-K benchmark -> cache.

This is the single path used by the ``torch.compile`` backend and by the CLI,
which keeps backend behaviour and CLI numbers consistent.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from inductortune import __version__
from inductortune.accel_spec import AcceleratorSpec
from inductortune.cache import TuningCache
from inductortune.cost_model import simulate
from inductortune.env import DEVICE, EXEC_BACKEND, EXEC_TARGET
from inductortune.harness import TuningResult, benchmark_topk
from inductortune.legality import prune
from inductortune.search_space import KernelConfig

__all__ = ["TuneOptions", "tune_problem", "default_baseline_config", "synthetic_signature"]


@dataclass
class TuneOptions:
    top_k: int = 8
    warmup: int = 2
    iters: int = 5
    dry_run: bool = False
    use_cache: bool = True
    max_candidates: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "warmup": self.warmup,
            "iters": self.iters,
            "dry_run": self.dry_run,
            "use_cache": self.use_cache,
        }


def default_baseline_config(problem: dict[str, Any]) -> KernelConfig:
    """Vendor-like baseline config used for the *simulated* speedup column."""
    op = problem.get("op", "gemm")
    if op == "attention":
        return KernelConfig(
            block_m=128,
            block_n=128,
            block_k=64,
            group_m=1,
            num_warps=8,
            num_stages=2,
            load_style="streaming",
        )
    if op == "elementwise":
        return KernelConfig(
            block_m=2048, block_n=1, block_k=1, group_m=1, num_warps=4, num_stages=1,
            load_style="streaming",
        )
    return KernelConfig(
        block_m=128,
        block_n=128,
        block_k=64,
        group_m=1,
        num_warps=8,
        num_stages=2,
        load_style="streaming",
    )


def synthetic_signature(op: str, problem: dict[str, Any]) -> str:
    import hashlib

    blob = json.dumps({"op": op, "problem": problem}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _baseline_callable(
    problem: dict[str, Any], template: Any, inputs: Sequence[torch.Tensor]
) -> tuple[Any, str]:
    op = problem.get("op")
    if op == "gemm":
        a, b = inputs
        if a.dim() > 2:
            return (lambda: torch.bmm(a, b)), "torch.bmm eager"
        return (lambda: torch.mm(a, b)), "torch.mm eager"
    if op == "attention":
        q, k, v = inputs
        scale = getattr(template, "_scale", None)
        causal = bool(getattr(template, "_causal", False))
        return (
            lambda: F.scaled_dot_product_attention(q, k, v, scale=scale, is_causal=causal),
            "F.scaled_dot_product_attention eager",
        )
    chain = getattr(template, "_chain", None)
    if chain is None:
        return (lambda: inputs[0]), "eager chain"
    return (lambda: chain(list(inputs))), "eager pointwise chain"


def tune_problem(
    problem: dict[str, Any],
    spec: AcceleratorSpec,
    template: Any,
    *,
    options: TuneOptions,
    cache: TuningCache | None = None,
    graph_signature: str = "",
    shape_key: str = "",
    dtype: str | None = None,
    layout: str = "row_major",
    placements: Any = None,
    placement_tag: str = "",
    signature_extra: str = "",
) -> TuningResult:
    """Tune one ``(problem, placement)`` and optionally persist the winner."""
    t0 = time.perf_counter()
    dtype = dtype or problem.get("dtype", "float32")
    layout_tag = placement_tag or layout
    signature = graph_signature or synthetic_signature(template.name, problem)
    if signature_extra:
        signature = f"{signature}:{signature_extra}"
    from inductortune.placement import TensorPlacement

    if isinstance(placements, TensorPlacement):
        layout_tag = placements.cache_tag
    elif isinstance(placements, dict) and placements:
        layout_tag = "|".join(
            f"{k}={TensorPlacement.parse(v).cache_tag}" for k, v in sorted(placements.items())
        )
    shape = shape_key or synthetic_signature(
        "shape", {"problem": problem, "placements": layout_tag}
    )

    entry = None
    if cache is not None and options.use_cache:
        entry = cache.get(signature, shape, dtype, layout_tag, spec.name, EXEC_TARGET, __version__)
    if entry is not None:
        hit_start = time.perf_counter()
        result = TuningResult.from_dict(entry.payload)
        lookup_s = time.perf_counter() - hit_start
        result.cache_hit = True
        result.tuning_time_s = lookup_s
        result.extra = dict(result.extra)
        result.extra["cache_status"] = "hit"
        result.extra["cache_lookup_s"] = lookup_s
        result.extra["saved_tuning_s"] = max(0.0, entry.tuning_time_s - lookup_s)
        result.extra["stored_tuning_s"] = entry.tuning_time_s
        result.extra["layout"] = layout_tag
        return result

    space = template.search_space(spec, problem)
    if options.max_candidates is not None:
        space = space[: options.max_candidates]
    survivors, report = prune(space, spec, problem)

    result = _rank_or_benchmark(
        problem,
        spec,
        template,
        survivors,
        report,
        options=options,
        placements=placements,
        layout_tag=layout_tag,
    )
    result.extra["cache_status"] = "miss" if options.use_cache else "disabled"
    result.extra["layout"] = layout_tag
    result.extra["space_size"] = len(space)
    result.extra["pruned"] = len(space) - len(survivors)
    result.extra["eliminated_fraction"] = round(1.0 - len(survivors) / max(1, len(space)), 6)
    result.extra["spec_name"] = spec.name
    result.tuning_time_s = time.perf_counter() - t0
    result.extra["tuning_time_s_measured"] = result.tuning_time_s

    if cache is not None and options.use_cache and not options.dry_run:
        cache.put(
            signature,
            shape,
            dtype,
            layout_tag,
            spec.name,
            EXEC_TARGET,
            __version__,
            payload=result.to_dict(),
            tuning_time_s=result.tuning_time_s,
        )
    return result


def _rank_or_benchmark(
    problem: dict[str, Any],
    spec: AcceleratorSpec,
    template: Any,
    survivors: list[KernelConfig],
    report: Any,
    *,
    options: TuneOptions,
    placements: Any,
    layout_tag: str,
) -> TuningResult:
    if not survivors:
        raise RuntimeError(
            f"all {report.total} candidates were pruned for {problem.get('op')} "
            f"{ {k: v for k, v in problem.items() if k not in ('op', 'dtype')} }; "
            "widen the search space or relax the spec"
        )
    predicted = {c.key: simulate(c, problem, spec, placements=placements) for c in survivors}
    ranked = sorted(survivors, key=lambda c: predicted[c.key].total_ns)
    baseline_config = default_baseline_config(problem)
    sim_base = simulate(baseline_config, problem, spec, placements=placements).total_ns

    if options.dry_run:
        table = []
        for rank, cfg in enumerate(ranked[:10]):
            cb = predicted[cfg.key]
            table.append(
                {
                    "rank_predicted": rank,
                    "config": cfg.to_dict(),
                    "predicted_ns": round(cb.total_ns, 3),
                    "predicted_raw_spec_ns": round(cb.raw_total_ns, 3),
                    "compute_ns": round(cb.compute_ns, 3),
                    "dma_ns": round(cb.dma_ns, 3),
                    "latency_ns": round(cb.latency_ns, 3),
                    "launch_ns": round(cb.launch_ns, 3),
                    "sram_bytes": cb.sram_bytes_used,
                    "roofline_bound": cb.roofline_bound,
                }
            )
        best = ranked[0]
        return TuningResult(
            op=problem["op"],
            problem=problem,
            best_config=best,
            predicted_ns=predicted[best.key].total_ns,
            measured_ns=0.0,
            baseline_ns=0.0,
            baseline_name="not benchmarked (--dry-run)",
            speedup_vs_baseline=0.0,
            simulated_speedup_vs_baseline=sim_base / predicted[best.key].total_ns
            if predicted[best.key].total_ns > 0
            else 0.0,
            candidates=report.total,
            legal=report.legal,
            benchmarked=0,
            prune_report=report,
            table=table,
            tuning_time_s=0.0,
            exec_backend=EXEC_BACKEND,
        )

    inputs = template.make_inputs(problem, DEVICE)
    flops = _problem_flops(problem)
    baseline, baseline_name = _baseline_callable(problem, template, inputs)

    with torch.no_grad():
        result = benchmark_topk(
            ranked,
            problem=problem,
            spec=spec,
            runner=lambda cfg: (lambda: template.run_reference(cfg, problem, inputs)),
            baseline=baseline,
            baseline_name=baseline_name,
            top_k=options.top_k,
            warmup=options.warmup,
            iters=options.iters,
            placements=placements,
            baseline_config=baseline_config,
            flops=flops,
        )
    result.candidates = report.total
    result.legal = report.legal
    result.prune_report = report
    result.extra["baseline_measured_ns"] = result.baseline_ns
    result.extra["simulated_baseline_ns"] = sim_base
    best_ranked_measured = min(row["measured_ns"] for row in result.table)
    result.extra["top1_hit"] = result.measured_ns <= best_ranked_measured * (1.0 + 1e-9)
    return result


def _problem_flops(problem: dict[str, Any]) -> float:
    op = problem.get("op")
    if op == "gemm":
        return 2.0 * problem["M"] * problem["N"] * problem["K"] * problem.get("batch", 1)
    if op == "attention":
        return 4.0 * problem["B"] * problem["H"] * problem["S"] * problem.get("S_KV", problem["S"]) * problem["D"]
    return float(problem.get("numel", 1)) * float(problem.get("n_ops", 4))
