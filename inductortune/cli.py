"""Command-line interface for InductorTune.

Subcommands: ``env``, ``calibrate``, ``tune``, ``bench``, ``e2e``, ``report``,
and ``cache``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from inductortune.accel_spec import SPECS
from inductortune.env import DEVICE, EXEC_BACKEND, TRITON_AVAILABLE, capabilities, capability_banner
from inductortune.tuner import TuneOptions, tune_problem

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


def _print_banner() -> None:
    print(capability_banner())


def _parse_shape(shape: str) -> list[int]:
    parts = shape.lower().replace(",", "x").split("x")
    return [int(p) for p in parts if p]


def _problem_for(op: str, shape: str, dtype: str = "float32") -> dict[str, Any]:
    dims = _parse_shape(shape)
    if op == "gemm":
        if len(dims) == 2:
            m, k = dims
            n = k
        elif len(dims) == 3:
            m, n, k = dims
        else:
            raise SystemExit("gemm shape must be MxNxK")
        return {"op": "gemm", "M": m, "N": n, "K": k, "batch": 1, "dtype": dtype, "elem_bytes": 4}
    if op == "attention":
        if len(dims) == 3:
            s, h, d = dims
            b = 1
        elif len(dims) == 4:
            b, h, s, d = dims
        else:
            raise SystemExit("attention shape must be BxHxSxD or HxSxD")
        return {
            "op": "attention",
            "B": b,
            "H": h,
            "S": s,
            "D": d,
            "dtype": dtype,
            "elem_bytes": 4,
            "causal": False,
        }
    if op == "elementwise":
        numel = 1
        for d in dims:
            numel *= d
        return {
            "op": "elementwise",
            "numel": numel,
            "shape": dims,
            "input_shapes": [dims],
            "n_inputs": 1,
            "n_ops": 4,
            "dtype": dtype,
            "elem_bytes": 4,
        }
    raise SystemExit(f"unknown op {op}")


def _template_for(op: str):
    from inductortune.lowering import (
        AttentionTemplate,
        ElementwiseTemplate,
        GemmTemplate,
        chain_from_function,
    )

    if op == "gemm":
        return GemmTemplate()
    if op == "attention":
        t = AttentionTemplate()
        t._scale = None
        t._causal = False
        return t
    t = ElementwiseTemplate()
    import torch.nn.functional as F

    t._chain = chain_from_function(lambda x: F.gelu(x) * 2.0 + 1.0, torch.randn(8, device=DEVICE))
    return t


def _format_table(rows: list[dict[str, Any]], limit: int = 10) -> str:
    header = (
        f"{'rank':>4} {'block_m':>7} {'block_n':>7} {'block_k':>7} {'warps':>5} "
        f"{'stages':>6} {'mapping':>16} {'load_style':>20} {'predicted_ns':>13} "
        f"{'measured_ns':>12}"
    )
    lines = [header]
    for row in rows[:limit]:
        cfg = row["config"]
        measured = row.get("measured_ns")
        lines.append(
            f"{row['rank_predicted']:>4} {cfg['block_m']:>7} {cfg['block_n']:>7} "
            f"{cfg['block_k']:>7} {cfg['num_warps']:>5} {cfg['num_stages']:>6} "
            f"{cfg['grid_mapping']:>16} {cfg['load_style']:>20} "
            f"{row['predicted_ns']:>13.1f} "
            f"{measured if measured is not None else '-':>12}"
        )
    return "\n".join(lines)


def cmd_env(args: argparse.Namespace) -> int:
    del args
    _print_banner()
    caps = capabilities().as_dict()
    caps["spec"] = SPECS["cnm_v1"].describe()
    caps["cuda_note"] = (
        "not measured on this host (no CUDA)" if not torch.cuda.is_available() else "CUDA available"
    )
    print(json.dumps(caps, indent=2))
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from inductortune.calibration import calibrate_host

    _print_banner()
    result = calibrate_host(smoke=args.smoke, save=True)
    print(json.dumps(result, indent=2))
    out = RUNS_DIR / "calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nwrote {out}")
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    from inductortune.cache import TuningCache

    _print_banner()
    spec = SPECS[args.spec]
    problem = _problem_for(args.op, args.shape)
    template = _template_for(args.op)
    options = TuneOptions(
        top_k=args.topk,
        warmup=1 if args.smoke else 2,
        iters=3 if args.smoke else 5,
        dry_run=args.dry_run,
    )
    cache = None if args.no_cache else TuningCache()
    t0 = time.perf_counter()
    result = tune_problem(problem, spec, template, options=options, cache=cache)
    wall = time.perf_counter() - t0

    print(f"\n{spec.describe()}")
    print(f"problem: {problem}")
    print(f"pruning funnel: {result.prune_report.funnel_line()}")
    print("\ntop configs ranked by predicted ns:")
    print(_format_table(result.table, limit=10))
    print(
        f"\ncandidates / legal / benchmarked / best: "
        f"{result.candidates:,} / {result.legal:,} / {result.benchmarked:,} / "
        f"{result.best_config.describe()}"
    )
    if not args.dry_run:
        print(
            f"best measured {result.measured_ns:.1f} ns vs {result.baseline_name} "
            f"{result.baseline_ns:.1f} ns -> {result.speedup_vs_baseline:.3f}x "
            f"(simulated vs baseline config: {result.simulated_speedup_vs_baseline:.3f}x)"
        )
    status = result.extra.get("cache_status", "n/a")
    print(f"cache: {status.upper()} | tuning wall-clock: {result.tuning_time_s:.3f} s")
    if result.cache_hit:
        print(
            f"cache hit saved {result.extra.get('saved_tuning_s', 0.0):.3f} s of tuning "
            f"(stored miss cost {result.extra.get('stored_tuning_s', 0.0):.3f} s)"
        )
    print(f"total CLI wall-clock: {wall:.3f} s")

    out = RUNS_DIR / "tune_last.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    print(f"wrote {out}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    """Compile a model through the custom backend and print what it lowered."""
    import inductortune.backend as backend
    from inductortune.models import TinyGPT, TinyGPTConfig

    _print_banner()
    backend.configure_backend(
        top_k=1 if args.smoke else 4,
        warmup=0 if args.smoke else 1,
        iters=1 if args.smoke else 3,
        enabled=not args.fast,
    )
    cfg = TinyGPTConfig(
        n_layer=1 if args.smoke else 4,
        n_head=8,
        d_model=256,
        vocab=2048,
        max_pos=256,
    )
    if args.op != "gemm":
        print("note: bench currently compiles TinyGPT; --op selects the reported template")
    model = TinyGPT(cfg).eval().to(DEVICE)
    cache = model.make_cache(1)
    tokens = torch.randint(0, cfg.vocab, (1, 8), device=DEVICE)
    compiled = torch.compile(model, backend="inductortune")
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, _ = compiled(tokens, cache, 0)
    compile_s = time.perf_counter() - t0
    info = backend.backend_info() or {}
    print(f"graph signature: {info.get('signature')}")
    print(f"shape key: {info.get('shape_key')}")
    print(f"parameters: {info.get('graph', {}).get('parameter_count'):,}")
    print(
        f"matched/lowered subgraphs: {info.get('match_count')} "
        f"(fallback={info.get('fallback')})"
    )
    for i, match in enumerate(info.get("matches", [])):
        p = match["problem"]
        if p["op"] == "gemm":
            shape = f"{p.get('M')}x{p.get('N')}x{p.get('K')}"
        elif p["op"] == "attention":
            shape = f"B{p['B']}H{p['H']}S{p['S']}D{p['D']}"
        else:
            shape = f"numel={p.get('numel')}"
        bcfg = match["best_config"]
        print(
            f"  [{i:02d}] {match['template']:<12} {shape:<22} "
            f"cfg={bcfg.get('block_m')}x{bcfg.get('block_n')}x{bcfg.get('block_k')} "
            f"legal={match['legal']:>5} predicted={match['predicted_ns']:.1f}ns "
            f"measured={match['measured_ns']:.1f}ns cache_hit={match['cache_hit']}"
        )
    print(f"logits shape: {tuple(logits.shape)} | compile+run: {compile_s:.3f} s")
    print(f"exec backend: {EXEC_BACKEND} | triton available: {TRITON_AVAILABLE}")
    return 0


def cmd_e2e(args: argparse.Namespace) -> int:
    from inductortune.e2e import run_e2e

    _print_banner()
    summary = run_e2e(smoke=args.smoke, steps=args.steps)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from inductortune.report import render_report

    _print_banner()
    path = render_report(placement_only=args.placement)
    print(f"wrote {path}")
    if args.placement:
        print((RUNS_DIR / "placement_matrix.txt").read_text() if (RUNS_DIR / "placement_matrix.txt").exists() else "")
    return 0


def cmd_cache(args: argparse.Namespace) -> int:
    from inductortune.cache import TuningCache

    cache = TuningCache()
    if args.clear:
        n = cache.clear()
        print(f"cleared {n} entries from {cache.path}")
    if args.export:
        path = cache.export_json(args.export)
        print(f"exported to {path}")
    print(json.dumps(cache.stats(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inductortune", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_env = sub.add_parser("env", help="print capability report")
    p_env.set_defaults(func=cmd_env)

    p_cal = sub.add_parser("calibrate", help="calibrate the cost model on this host")
    p_cal.add_argument("--smoke", action="store_true", help="fewer samples")
    p_cal.set_defaults(func=cmd_calibrate)

    p_tune = sub.add_parser("tune", help="prune, rank, benchmark top-K, cache")
    p_tune.add_argument("--op", choices=["gemm", "attention", "elementwise"], default="gemm")
    p_tune.add_argument("--shape", default="1024x1024x1024")
    p_tune.add_argument("--topk", type=int, default=8)
    p_tune.add_argument("--spec", default="cnm_v1")
    p_tune.add_argument("--dry-run", action="store_true")
    p_tune.add_argument("--no-cache", action="store_true")
    p_tune.add_argument("--smoke", action="store_true")
    p_tune.set_defaults(func=cmd_tune)

    p_bench = sub.add_parser("bench", help="compile through the custom backend")
    p_bench.add_argument("--model", default="tinygpt")
    p_bench.add_argument("--op", choices=["gemm", "attention", "elementwise"], default="gemm")
    p_bench.add_argument("--once", action="store_true")
    p_bench.add_argument("--smoke", action="store_true")
    p_bench.add_argument("--fast", action="store_true", help="select configs without benchmarking")
    p_bench.set_defaults(func=cmd_bench)

    p_e2e = sub.add_parser("e2e", help="end-to-end LLM decode + kernel sweep")
    p_e2e.add_argument("--smoke", action="store_true")
    p_e2e.add_argument("--steps", type=int, default=128)
    p_e2e.set_defaults(func=cmd_e2e)

    p_report = sub.add_parser("report", help="render runs/RESULTS.md")
    p_report.add_argument("--placement", action="store_true")
    p_report.set_defaults(func=cmd_report)

    p_cache = sub.add_parser("cache", help="inspect or clear the tuning cache")
    p_cache.add_argument("--clear", action="store_true")
    p_cache.add_argument("--export", default=None)
    p_cache.set_defaults(func=cmd_cache)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
