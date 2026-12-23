"""End-to-end measurements: kernel sweep, TinyGPT decode, placement matrix.

Everything written by this module comes from an actual run on this host: real
CPU wall-clock timings and real simulator evaluations. When CUDA is absent the
artifacts say so explicitly and still contain the CPU and simulated numbers.
"""

from __future__ import annotations

import json
import math
import platform
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

import inductortune.backend as backend_mod
from inductortune.accel_spec import SPECS
from inductortune.cache import TuningCache
from inductortune.cost_model import load_theta
from inductortune.env import (
    CUDA_AVAILABLE,
    DEVICE,
    EXEC_BACKEND,
    TRITON_AVAILABLE,
    capabilities,
    capability_banner,
)
from inductortune.harness import measure
from inductortune.inductor_hooks import (
    STATS,
    install_hooks_context,
    uninstall_inductor_hooks,
)
from inductortune.lowering import AttentionTemplate, GemmTemplate
from inductortune.models import TinyGPT, TinyGPTConfig, make_decode_step_tensor_pos
from inductortune.placement import (
    export_schema_json,
    placement_grid,
)
from inductortune.tuner import TuneOptions, tune_problem

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
E2E_CACHE = Path.home() / ".cache" / "inductortune" / "e2e_tuning.db"

GEMM_SHAPES = [(4096, 4096, 4096), (8192, 4096, 4096), (1, 4096, 4096), (1, 1024, 4096)]
ATTN_SHAPES = [(1, 8, 128, 64), (1, 8, 512, 64), (1, 8, 2048, 64)]
SMOKE_GEMM_SHAPES = [(512, 512, 512), (1, 1024, 512)]
SMOKE_ATTN_SHAPES = [(1, 4, 128, 64)]


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.dtype):
        return str(value)
    return str(value)


def _write_json(name: str, payload: dict[str, Any]) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / name
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    return path


def _median_ns(fn: Callable[[], Any], warmup: int, iters: int) -> dict[str, float]:
    with torch.no_grad():
        m = measure(fn, warmup=warmup, iters=iters)
    return {
        "median_ns": m.median_ns,
        "p10_ns": m.p10_ns,
        "p90_ns": m.p90_ns,
        "stddev_ns": m.stddev_ns,
        "iters": m.iters,
    }


def _cost_accuracy(table: Sequence[dict[str, Any]]) -> dict[str, Any]:
    from scipy.stats import spearmanr

    pred = [row["predicted_ns"] for row in table]
    meas = [row["measured_ns"] for row in table]
    mae = float(np.mean(np.abs(np.array(pred) - np.array(meas))))
    mape = float(
        np.mean(np.abs(np.array(pred) - np.array(meas)) / np.maximum(np.array(meas), 1e-12)) * 100
    )
    rho = float(spearmanr(pred, meas).statistic) if len(table) > 2 else float("nan")
    if math.isnan(rho):
        rho = 0.0
    best = min(table, key=lambda r: r["measured_ns"])
    top1 = table[0]["measured_ns"] <= best["measured_ns"] * (1.0 + 1e-9)
    return {
        "mae_ns": mae,
        "mape_pct": mape,
        "spearman": rho,
        "top1_hit": bool(top1),
        "benchmarked": len(table),
    }


def _compiled_baseline(make_fn: Callable[[], Callable[..., Any]]) -> dict[str, Any]:
    """Compile with default Inductor and time it (real measurement)."""
    try:
        from torch import _dynamo

        _dynamo.reset()
        fn = make_fn()
        t0 = time.perf_counter()
        compiled = torch.compile(fn, backend="inductor")
        return {"compiled": compiled, "compile_s": time.perf_counter() - t0}
    except Exception as exc:  # pragma: no cover - defensive
        return {"compiled": None, "compile_s": 0.0, "error": f"{type(exc).__name__}: {exc}"}


def run_kernel_sweep(smoke: bool = False) -> dict[str, Any]:
    spec = SPECS["cnm_v1"]
    theta = load_theta()
    gemm_shapes = SMOKE_GEMM_SHAPES if smoke else GEMM_SHAPES
    attn_shapes = SMOKE_ATTN_SHAPES if smoke else ATTN_SHAPES
    top_k = 2 if smoke else 4
    warmup = 1
    iters = 2

    rows: list[dict[str, Any]] = []
    gemm = GemmTemplate()
    attn = AttentionTemplate()
    attn._causal = False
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
        # Huge shapes get one measured pass per config: the tiled CPU reference
        # would otherwise spend minutes per configuration.
        huge = 2.0 * m * n * k > 1e11
        result = tune_problem(
            problem,
            spec,
            gemm,
            options=TuneOptions(
                top_k=min(top_k, 3) if huge else top_k,
                warmup=0 if huge else warmup,
                iters=1 if huge else iters,
                use_cache=False,
            ),
        )
        a = torch.randn(m, k, device=DEVICE)
        b = torch.randn(k, n, device=DEVICE)
        eager = _median_ns(lambda a=a, b=b: torch.mm(a, b), warmup=1, iters=max(2, iters))
        base = _compiled_baseline(lambda: (lambda x, y: torch.mm(x, y)))
        compiler = base.get("compiled")
        inductor = (
            _median_ns(lambda compiler=compiler, a=a, b=b: compiler(a, b), warmup=1, iters=max(2, iters))
            if compiler is not None
            else None
        )
        rows.append(
            {
                "kind": "gemm",
                "problem": problem,
                "shape": f"{m}x{n}x{k}",
                "tuning": result.to_dict(),
                "cost_model": _cost_accuracy(result.table),
                "baseline_eager": eager,
                "baseline_inductor": inductor,
                "inductor_compile_s": base["compile_s"],
                "speedup_vs_eager": eager["median_ns"] / result.measured_ns
                if result.measured_ns
                else 0.0,
                "speedup_vs_inductor": (
                    inductor["median_ns"] / result.measured_ns if inductor else None
                ),
                "simulated_speedup": result.simulated_speedup_vs_baseline,
            }
        )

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
        result = tune_problem(
            problem,
            spec,
            attn,
            options=TuneOptions(top_k=top_k, warmup=warmup, iters=iters, use_cache=False),
        )
        q = torch.randn(b, h, s, d, device=DEVICE)
        kk = torch.randn(b, h, s, d, device=DEVICE)
        vv = torch.randn(b, h, s, d, device=DEVICE)
        eager = _median_ns(
            lambda q=q, kk=kk, vv=vv: torch.nn.functional.scaled_dot_product_attention(q, kk, vv),
            warmup=1,
            iters=max(2, iters),
        )
        base = _compiled_baseline(
            lambda: (
                lambda x, y, z: torch.nn.functional.scaled_dot_product_attention(x, y, z)
            )
        )
        compiler = base.get("compiled")
        inductor = (
            _median_ns(lambda compiler=compiler, q=q, kk=kk, vv=vv: compiler(q, kk, vv), warmup=1, iters=max(2, iters))
            if compiler is not None
            else None
        )
        rows.append(
            {
                "kind": "attention",
                "problem": problem,
                "shape": f"B{b}H{h}S{s}D{d}",
                "tuning": result.to_dict(),
                "cost_model": _cost_accuracy(result.table),
                "baseline_eager": eager,
                "baseline_inductor": inductor,
                "inductor_compile_s": base["compile_s"],
                "speedup_vs_eager": eager["median_ns"] / result.measured_ns
                if result.measured_ns
                else 0.0,
                "speedup_vs_inductor": (
                    inductor["median_ns"] / result.measured_ns if inductor else None
                ),
                "simulated_speedup": result.simulated_speedup_vs_baseline,
            }
        )

    valid = [r for r in rows if r["cost_model"]["benchmarked"] > 0]
    payload = {
        "exec_backend": EXEC_BACKEND,
        "host": capability_banner(),
        "capabilities": capabilities().as_dict(),
        "cuda_note": "not measured on this host (no CUDA)" if not CUDA_AVAILABLE else "",
        "spec": spec.describe(),
        "theta": theta.to_dict(),
        "smoke": smoke,
        "shapes": rows,
        "summary": {
            "n_shapes": len(rows),
            "mean_mape_pct": float(np.mean([r["cost_model"]["mape_pct"] for r in valid]))
            if valid
            else 0.0,
            "mean_spearman": float(np.mean([r["cost_model"]["spearman"] for r in valid]))
            if valid
            else 0.0,
            "top1_hit_rate": float(np.mean([r["cost_model"]["top1_hit"] for r in valid]))
            if valid
            else 0.0,
            "total_benchmarked": int(sum(r["tuning"]["benchmarked"] for r in rows)),
            "total_candidates": int(sum(r["tuning"]["candidates"] for r in rows)),
            "total_legal": int(sum(r["tuning"]["legal"] for r in rows)),
        },
    }
    return payload


# --------------------------------------------------------------------------
# TinyGPT decode
# --------------------------------------------------------------------------


@dataclass
class DecodeRun:
    name: str
    backend: str
    prompt_tokens: int
    decode_tokens: int
    prefill_s: float
    decode_total_s: float
    per_token_ms_median: float
    per_token_ms_p10: float
    per_token_ms_p90: float
    tokens_per_s: float
    compile_s: float
    tuning_s: float
    cache_hits: int
    cache_misses: int
    decode_repeats_tps: list[float] = field(default_factory=list)
    cold_warm: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "backend": self.backend,
            "prompt_tokens": self.prompt_tokens,
            "decode_tokens": self.decode_tokens,
            "prefill_ms": self.prefill_s * 1e3,
            "decode_total_ms": self.decode_total_s * 1e3,
            "per_token_ms_median": self.per_token_ms_median,
            "per_token_ms_p10": self.per_token_ms_p10,
            "per_token_ms_p90": self.per_token_ms_p90,
            "tokens_per_s": self.tokens_per_s,
            "compile_s": self.compile_s,
            "tuning_s": self.tuning_s,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "decode_repeats_tps": self.decode_repeats_tps,
            "cold_warm": self.cold_warm,
        }


def _sync() -> None:
    if CUDA_AVAILABLE:  # pragma: no cover
        torch.cuda.synchronize()


def _run_tinygpt(
    name: str,
    backend_name: str,
    cfg: TinyGPTConfig,
    prompt_len: int,
    steps: int,
    *,
    state_dict: dict[str, torch.Tensor] | None = None,
) -> tuple[DecodeRun, list[dict[str, Any]]]:
    torch.manual_seed(0)
    model = TinyGPT(cfg).eval()
    if state_dict is not None:
        model.load_state_dict(state_dict)
    model = model.to(DEVICE, torch.float32)
    token = torch.randint(0, cfg.vocab, (1, prompt_len), device=DEVICE)
    infos: list[dict[str, Any]] = []

    if backend_name == "eager":
        prefill_fn = lambda toks, c: model(toks, c, 0)  # noqa: E731
        decode_fn = make_decode_step_tensor_pos(model)
        compile_s = 0.0
    else:
        backend_mod.configure_backend(top_k=4, warmup=1, iters=2, enabled=True)
        t0 = time.perf_counter()
        prefill_fn = torch.compile(
            lambda toks, c: model(toks, c, 0), backend=backend_name, fullgraph=False
        )
        warm_cache = model.make_cache(1)
        with torch.no_grad():
            logits0, warm_cache = prefill_fn(token, warm_cache)
        if backend_name == "inductortune":
            infos.append(dict(backend_mod.backend_info() or {}))
        next0 = logits0[:, -1].argmax(dim=-1, keepdim=True)
        decode_fn = torch.compile(
            make_decode_step_tensor_pos(model), backend=backend_name, fullgraph=False
        )
        with torch.no_grad():
            _ = decode_fn(next0, warm_cache, torch.tensor(prompt_len, dtype=torch.long, device=DEVICE))
        if backend_name == "inductortune":
            infos.append(dict(backend_mod.backend_info() or {}))
        compile_s = time.perf_counter() - t0

    torch.manual_seed(1)
    prefill_times: list[float] = []
    with torch.no_grad():
        for _ in range(3):
            fresh = model.make_cache(1)
            _sync()
            t0 = time.perf_counter()
            logits, fresh = prefill_fn(token, fresh)
            _sync()
            prefill_times.append(time.perf_counter() - t0)
        prefill_s = statistics.median(prefill_times)
        times: list[float] = []
        repeat_tps: list[float] = []
        repeat_totals: list[float] = []
        # Repeat the decode loop three times from a freshly prefilled cache to
        # average out allocator / scheduling noise. Prefill is not included.
        for _ in range(3):
            cache = model.make_cache(1)
            logits, cache = prefill_fn(token, cache)
            next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
            rep_times: list[float] = []
            for i in range(steps):
                pos = torch.tensor(prompt_len + i, dtype=torch.long, device=DEVICE)
                t0 = time.perf_counter()
                logits, cache = decode_fn(next_token, cache, pos)
                _sync()
                rep_times.append(time.perf_counter() - t0)
                next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
            times.extend(rep_times)
            repeat_totals.append(sum(rep_times))
            repeat_tps.append(steps / sum(rep_times) if sum(rep_times) > 0 else 0.0)

    tuning_s = sum(
        float(m.get("tuning_time_s", 0.0))
        for info in infos
        for m in info.get("matches", [])
    )
    hits = sum(
        1 for info in infos for m in info.get("matches", []) if m.get("cache_hit")
    )
    misses = sum(
        1 for info in infos for m in info.get("matches", []) if not m.get("cache_hit")
    )
    total_s = statistics.median(repeat_totals)
    sorted_ms = sorted(t * 1e3 for t in times)
    p10 = sorted_ms[max(0, int(0.1 * (len(sorted_ms) - 1)))]
    p90 = sorted_ms[min(len(sorted_ms) - 1, int(0.9 * (len(sorted_ms) - 1)))]
    run = DecodeRun(
        name=name,
        backend=backend_name,
        prompt_tokens=prompt_len,
        decode_tokens=steps,
        prefill_s=prefill_s,
        decode_total_s=total_s,
        per_token_ms_median=statistics.median(sorted_ms),
        per_token_ms_p10=p10,
        per_token_ms_p90=p90,
        tokens_per_s=statistics.median(repeat_tps) if repeat_tps else 0.0,
        compile_s=compile_s,
        tuning_s=tuning_s,
        cache_hits=hits,
        cache_misses=misses,
        decode_repeats_tps=[round(x, 3) for x in repeat_tps],
    )
    all_matches = [m for info in infos for m in info.get("matches", [])]
    return run, all_matches


def _measure_inductor_hooks(smoke: bool) -> dict[str, Any]:
    """Install the hook around a real Inductor autotune compile and record stats."""
    import torch._inductor.config as inductor_config

    size = 256 if smoke else 512
    a = torch.randn(size, size, device=DEVICE)
    b = torch.randn(size, size, device=DEVICE)
    prev_max = inductor_config.max_autotune
    prev_backends = inductor_config.max_autotune_gemm_backends
    prev_caches = getattr(inductor_config, "force_disable_caches", False)
    results: dict[str, Any] = {}
    try:
        inductor_config.max_autotune = True
        inductor_config.max_autotune_gemm_backends = "ATEN"
        # A previously cached Inductor graph would skip autotuning entirely.
        inductor_config.force_disable_caches = True
        for label, install in (("without_hooks", False), ("with_hooks", True)):
            from torch import _dynamo

            _dynamo.reset()
            STATS.reset()
            ctx = (
                install_hooks_context(SPECS["cnm_v1"], None, top_k=4)
                if install
                else _null_context()
            )
            with ctx:
                t0 = time.perf_counter()
                fn = torch.compile(
                    lambda x, y: torch.mm(x, y), backend="inductor", fullgraph=True
                )
                out = fn(a, b)
                compile_s = time.perf_counter() - t0
                torch.testing.assert_close(out, torch.mm(a, b), rtol=1e-4, atol=1e-4)
                results[label] = {
                    "compile_s": compile_s,
                    "stats": STATS.to_dict(),
                }
            uninstall_inductor_hooks()
        base = results["without_hooks"]["compile_s"]
        with_hooks = results["with_hooks"]["compile_s"]
        results["comparison"] = {
            "choices_seen_with_hooks": results["with_hooks"]["stats"]["choices_seen"],
            "choices_skipped_by_pruning": results["with_hooks"]["stats"]["choices_skipped"],
            "compile_time_reduction_pct": (base - with_hooks) / base * 100.0 if base else 0.0,
            "compile_time_baseline_s": base,
            "compile_time_with_hooks_s": with_hooks,
            "effect_attributable_to_pruning": results["with_hooks"]["stats"]["choices_skipped"] > 0,
            "note": (
                "Inductor exposes 1 extern-kernel choice for GEMM on this CPU host; "
                "pruning therefore has nothing to remove here. On CUDA with "
                "max_autotune_gemm_backends=TRITON the same hook sees many Triton "
                "choices."
                if results["with_hooks"]["stats"]["choices_seen"] <= 1
                else ""
            ),
        }
    except Exception as exc:  # pragma: no cover - defensive
        results["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        inductor_config.max_autotune = prev_max
        inductor_config.max_autotune_gemm_backends = prev_backends
        inductor_config.force_disable_caches = prev_caches
        uninstall_inductor_hooks()
    return results


class _null_context:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def measure_pruning_speedup(smoke: bool = False) -> dict[str, Any]:
    """Measure brute-force tuning vs prune->rank->top-K on the same config space."""
    from inductortune.legality import prune
    from inductortune.search_space import gemm_space

    spec = SPECS["cnm_v1"]
    size = 256 if smoke else 512
    problem = {
        "op": "gemm",
        "M": size,
        "N": size,
        "K": size,
        "batch": 1,
        "dtype": "float32",
        "elem_bytes": 4,
    }
    space = gemm_space(spec, size, size, size)
    survivors, report = prune(space, spec, problem)
    template = GemmTemplate()
    inputs = template.make_inputs(problem, DEVICE)
    top_k = 8

    def runner(cfg):
        return lambda: template.run_reference(cfg, problem, inputs)

    t0 = time.perf_counter()
    with torch.no_grad():
        for cfg in survivors:
            runner(cfg)()
    brute_force_s = time.perf_counter() - t0

    from inductortune.inductor_hooks import PlacementAwareAutotuner

    tuner = PlacementAwareAutotuner(
        survivors, problem, spec=spec, top_k=top_k, warmup=1, iters=2
    )
    t0 = time.perf_counter()
    with torch.no_grad():
        result = tuner.tune(
            runner,
            baseline=lambda: torch.mm(inputs[0], inputs[1]),
            baseline_name="torch.mm eager",
        )
    topk_s = time.perf_counter() - t0
    return {
        "problem": problem,
        "candidates": report.total,
        "legal": report.legal,
        "eliminated_by_legality": report.eliminated,
        "benchmarked_bruteforce": len(survivors),
        "benchmarked_topk": result.benchmarked,
        "brute_force_wall_s": brute_force_s,
        "topk_wall_s": topk_s,
        "measured_tuning_time_reduction_pct": (1.0 - topk_s / brute_force_s) * 100.0
        if brute_force_s > 0
        else 0.0,
        "best_config": result.best_config.to_dict(),
        "best_measured_ns": result.measured_ns,
        "best_predicted_ns": result.predicted_ns,
        "baseline_ns": result.baseline_ns,
    }


def run_placement_sweep(smoke: bool = False) -> dict[str, Any]:
    from inductortune.placement import tune_for_placements

    spec = SPECS["cnm_v1"]
    placements = placement_grid()
    top_k = 2 if smoke else 3
    matmul_shapes = [(512, 512, 512)] if smoke else [(1024, 1024, 1024), (1, 1024, 1024)]
    entries: list[dict[str, Any]] = []
    matrix: dict[str, dict[str, Any]] = {}

    for (m, n, k) in matmul_shapes:
        problem = {
            "op": "gemm",
            "M": m,
            "N": n,
            "K": k,
            "batch": 1,
            "dtype": "float32",
            "elem_bytes": 4,
        }
        key = f"gemm_{m}x{n}x{k}"
        tuned = tune_for_placements("gemm", problem, placements, spec=spec, top_k=top_k)
        entries.extend(tuned["entries"])
        matrix[key] = {
            f"{e['placement']}/{e['layout']}": {
                "measured_ns": e["measured_ns"],
                "predicted_ns": e["predicted_ns"],
                "config": e["best_config"],
            }
            for e in tuned["entries"]
        }

    attn_shape = (1, 2, 64, 32) if smoke else (1, 8, 512, 64)
    b, h, s, d = attn_shape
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
    key = f"attention_B{b}H{h}S{s}D{d}"
    tuned = tune_for_placements("attention", problem, placements, spec=spec, top_k=top_k)
    entries.extend(tuned["entries"])
    matrix[key] = {
        f"{e['placement']}/{e['layout']}": {
            "measured_ns": e["measured_ns"],
            "predicted_ns": e["predicted_ns"],
            "config": e["best_config"],
        }
        for e in tuned["entries"]
    }

    best_by_op: dict[str, Any] = {}
    best_by_predicted: dict[str, Any] = {}
    for op_shape, row in matrix.items():
        measured = {k: v for k, v in row.items() if v["measured_ns"] > 0}
        if measured:
            best_key = min(measured, key=lambda kk: measured[kk]["measured_ns"])
            best_by_op[op_shape] = {
                "placement": best_key,
                "measured_ns": measured[best_key]["measured_ns"],
                "config": measured[best_key]["config"],
            }
        predicted = {k: v for k, v in row.items() if v["predicted_ns"] > 0}
        if predicted:
            best_pred_key = min(predicted, key=lambda kk: predicted[kk]["predicted_ns"])
            best_by_predicted[op_shape] = {
                "placement": best_pred_key,
                "predicted_ns": predicted[best_pred_key]["predicted_ns"],
                "config": predicted[best_pred_key]["config"],
            }
    schema_path = export_schema_json(RUNS_DIR / "placement_costs.schema.json")
    payload = {
        "exec_backend": EXEC_BACKEND,
        "host": capability_banner(),
        "cuda_note": "not measured on this host (no CUDA)" if not CUDA_AVAILABLE else "",
        "spec": spec.describe(),
        "schema": str(schema_path),
        "entries": entries,
        "matrix": matrix,
        "best_by_op": best_by_op,
        "best_by_predicted": best_by_predicted,
        "placement_measurement_note": (
            "On the sim/CPU path the reference kernel does not depend on placement; "
            "measured differences between placements are noise. Predicted costs carry "
            "the placement effect."
        ),
    }
    _write_json("placement_costs.json", payload)
    return payload


def run_e2e(smoke: bool = False, steps: int | None = None) -> dict[str, Any]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = (
        TinyGPTConfig(n_layer=1, n_head=4, d_model=128, vocab=512, max_pos=128)
        if smoke
        else TinyGPTConfig(n_layer=4, n_head=8, d_model=256, vocab=2048, max_pos=256)
    )
    prompt_len = 16 if smoke else 128
    decode_steps = steps or (16 if smoke else 128)
    decode_steps = min(decode_steps, cfg.max_pos - prompt_len)

    torch.manual_seed(0)
    base_model = TinyGPT(cfg).eval()
    state = {k: v.clone() for k, v in base_model.state_dict().items()}

    # Fresh, dedicated cache so "cold" really is cold.
    E2E_CACHE.parent.mkdir(parents=True, exist_ok=True)
    cold_cache = TuningCache(E2E_CACHE)
    cold_cache.clear()
    backend_mod._CACHE = cold_cache
    backend_mod.configure_backend(top_k=4, warmup=1, iters=2, enabled=True, use_cache=True)

    runs: list[DecodeRun] = []
    eager_run, _ = _run_tinygpt("eager", "eager", cfg, prompt_len, decode_steps, state_dict=state)
    runs.append(eager_run)
    ind_run, _ = _run_tinygpt(
        "inductor_default", "inductor", cfg, prompt_len, decode_steps, state_dict=state
    )
    runs.append(ind_run)

    cold_run, cold_matches = _run_tinygpt(
        "inductortune_cold", "inductortune", cfg, prompt_len, decode_steps, state_dict=state
    )
    # Second compile must re-enter the backend to observe warm cache hits.
    torch._dynamo.reset()
    warm_run, warm_matches = _run_tinygpt(
        "inductortune_warm", "inductortune", cfg, prompt_len, decode_steps, state_dict=state
    )
    runs.append(cold_run)
    runs.append(warm_run)

    hook_results = _measure_inductor_hooks(smoke)
    pruning_speedup = measure_pruning_speedup(smoke)
    _write_json(
        "hook_stats.json",
        hook_results.get("with_hooks", {}).get("stats", {"error": hook_results.get("error", "unavailable")}),
    )

    kernel_payload = run_kernel_sweep(smoke=smoke)
    _write_json("kernel_results.json", kernel_payload)

    placement_payload = run_placement_sweep(smoke=smoke)

    eager_tps = eager_run.tokens_per_s
    payload = {
        "exec_backend": EXEC_BACKEND,
        "host": capability_banner(),
        "platform": f"{platform.system()} {platform.machine()}",
        "capabilities": capabilities().as_dict(),
        "cuda_note": "not measured on this host (no CUDA)" if not CUDA_AVAILABLE else "",
        "triton_note": "Triton unavailable on this host; CPU tiled reference kernels were measured"
        if not TRITON_AVAILABLE
        else "",
        "model": {
            "name": "TinyGPT",
            "n_layer": cfg.n_layer,
            "n_head": cfg.n_head,
            "d_model": cfg.d_model,
            "vocab": cfg.vocab,
            "max_pos": cfg.max_pos,
            "parameters": base_model.num_parameters(),
        },
        "protocol": {
            "prompt_tokens": prompt_len,
            "decode_tokens": decode_steps,
            "static_kv_cache": True,
            "smoke": smoke,
            "theta_loaded": load_theta().metadata or {},
        },
        "runs": [r.to_dict() for r in runs],
        "inductor_hooks": hook_results,
        "pruning_speedup": pruning_speedup,
        "cache": {
            "path": str(E2E_CACHE),
            "stats_after_runs": cold_cache.stats(),
            "cold_matches": len(cold_matches),
            "warm_matches": len(warm_matches),
            "cold_hits": sum(1 for m in cold_matches if m.get("cache_hit")),
            "warm_hits": sum(1 for m in warm_matches if m.get("cache_hit")),
            "warm_hit_rate": (
                sum(1 for m in warm_matches if m.get("cache_hit")) / len(warm_matches)
                if warm_matches
                else 0.0
            ),
        },
        "speedups": {
            "inductortune_cold_vs_eager_tps": cold_run.tokens_per_s / eager_tps
            if eager_tps
            else 0.0,
            "inductortune_warm_vs_eager_tps": warm_run.tokens_per_s / eager_tps
            if eager_tps
            else 0.0,
            "inductor_vs_eager_tps": ind_run.tokens_per_s / eager_tps if eager_tps else 0.0,
        },
        "placement_file": "placement_costs.json",
    }
    _write_json("e2e_results.json", payload)
    return {
        "exec_backend": EXEC_BACKEND,
        "runs": [r.to_dict() for r in runs],
        "cache": payload["cache"],
        "speedups": payload["speedups"],
        "kernel_summary": kernel_payload["summary"],
        "placement_best": placement_payload["best_by_op"],
        "inductor_hooks": hook_results.get("comparison", hook_results),
    }
