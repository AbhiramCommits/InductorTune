"""Check the cost model against every candidate config on a real GPU.

``measure`` times each distinct kernel in the search space, including the configs
the legality rules reject. ``analyse`` needs no GPU: it compares the predicted
order with the measured one, under the rules of the simulated accelerator and under
those for a GPU, before and after recalibration on the other problems.

    python scripts/gpu_cost_model.py warm --shard 0 --shards 1     # optional, in parallel
    python scripts/gpu_cost_model.py measure --out results/gpu
    python scripts/gpu_cost_model.py analyse --out results/gpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from inductortune.accel_spec import SPECS
from inductortune.cost_model import (
    CalibrationSample,
    Theta,
    calibrate,
    simulate,
)
from inductortune.legality import prune, register_limit
from inductortune.search_space import KernelConfig

SPEC = SPECS["a40"]
TOP_K = (1, 4, 8, 16)
FIT_PER_PROBLEM = 40


def problems() -> list[dict]:
    base = {"dtype": "float32", "elem_bytes": 4}
    out = [
        {"op": "gemm", "M": m, "N": n, "K": k, "batch": 1, **base}
        for m, n, k in [(512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048), (2048, 512, 1024)]
    ]
    out += [
        {"op": "attention", "B": 1, "H": 8, "S": s, "D": d, "causal": False, **base}
        for s, d in [(256, 64), (1024, 64), (2048, 128)]
    ]
    out += [
        {"op": "elementwise", "numel": n, "shape": [n], "input_shapes": [[n]], "n_inputs": 1,
         "n_ops": 3, **base}
        for n in (2**18, 2**20, 2**24)
    ]
    return out


def label(p: dict) -> str:
    if p["op"] == "gemm":
        return f"gemm {p['M']}x{p['N']}x{p['K']}"
    if p["op"] == "attention":
        return f"attention h{p['H']} s{p['S']} d{p['D']}"
    return f"elementwise n={p['numel']}"


def groups(problem: dict) -> dict[tuple, list[KernelConfig]]:
    """Every candidate, grouped by the kernel it launches."""
    from inductortune.lowering import AttentionTemplate, ElementwiseTemplate, GemmTemplate

    template = {"gemm": GemmTemplate, "attention": AttentionTemplate,
                "elementwise": ElementwiseTemplate}[problem["op"]]()
    out: dict[tuple, list[KernelConfig]] = {}
    for cfg in template.search_space(SPEC, problem):
        out.setdefault(cfg.execution_key(problem["op"], on_gpu=True), []).append(cfg)
    return out


def warm_cache(shard: int, shards: int) -> None:
    """Compile this shard's kernels into Triton's cache on disk, without timing them."""
    import torch

    from inductortune.execute import OutOfResources, exact_configs
    from inductortune.lowering import AttentionTemplate, GemmTemplate

    done = set()
    for problem in problems():
        if problem["op"] == "elementwise":
            continue
        template = {"gemm": GemmTemplate, "attention": AttentionTemplate}[problem["op"]]()
        inputs = None
        for i, (key, cfgs) in enumerate(groups(problem).items()):
            # The compiled kernel does not depend on the matrix sizes, only on the head size.
            kernel = (problem["op"], problem.get("D"), key)
            if i % shards != shard or kernel in done or not register_limit(cfgs[0], SPEC, problem)[0]:
                continue
            done.add(kernel)
            inputs = inputs or template.make_inputs(problem, torch.device("cuda"))
            try:
                with exact_configs(), torch.no_grad():
                    template.torch_reference(cfgs[0])(*inputs)
            except OutOfResources:
                pass


def measure_all(out: Path, limit: int | None) -> None:
    import torch

    from inductortune.env import CUDA_TRITON
    from inductortune.execute import EXECUTIONS, exact_configs
    from inductortune.harness import measure
    from inductortune.lowering import (
        AttentionTemplate,
        ElementwiseTemplate,
        GemmTemplate,
        chain_from_function,
    )

    if not CUDA_TRITON:
        sys.exit("measuring needs CUDA and Triton")
    device = torch.device("cuda")
    results = []
    for problem in problems():
        template = {"gemm": GemmTemplate, "attention": AttentionTemplate,
                    "elementwise": ElementwiseTemplate}[problem["op"]]()
        if problem["op"] == "elementwise":
            template._chain = chain_from_function(
                lambda x: torch.nn.functional.gelu(x) * 2.0 + 1.0, torch.randn(8, device=device)
            )
        inputs = template.make_inputs(problem, device)
        EXECUTIONS.clear()
        rows, failed = [], 0
        t0 = time.perf_counter()
        for i, (key, cfgs) in enumerate(groups(problem).items()):
            if limit and i >= limit:
                break
            fits, why = register_limit(cfgs[0], SPEC, problem)
            if not fits:  # ptxas works on these for many minutes, only to spill registers
                failed += 1
                rows.append({"key": list(key), "error": f"skipped: {why}"})
                continue
            run = template.torch_reference(cfgs[0])
            try:
                with exact_configs():
                    m = measure(lambda run=run, inputs=inputs: run(*inputs), warmup=3, iters=15)
            except Exception as exc:  # a kernel the compiler rejects is a result too
                failed += 1
                rows.append({"key": list(key), "error": f"{type(exc).__name__}: {exc}"[:300]})
                continue
            rows.append({"key": list(key), "measured_ns": m.median_ns, "p10": m.p10_ns, "p90": m.p90_ns})
        assert all(impl == "triton" for _, impl in EXECUTIONS), dict(EXECUTIONS)
        results.append({"problem": problem, "rows": rows, "wall_s": time.perf_counter() - t0})
        print(label(problem), len(rows), "kernels,", failed, "failed,", f"{results[-1]['wall_s']:.0f} s", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / "cost_model_measurements.json").write_text(
            json.dumps({"gpu": torch.cuda.get_device_name(0), "problems": results}) + "\n"
        )


def score(
    problem: dict, entries: list[tuple[list[KernelConfig], float]], theta: Theta, spec, best: float
) -> dict:
    """How well predictions order the kernels; slowdowns are relative to the best kernel of all."""
    from scipy.stats import spearmanr

    pred = np.array([min(simulate(c, problem, spec, theta=theta).total_ns for c in cfgs) for cfgs, _ in entries])
    meas = np.array([ns for _, ns in entries])
    order, truth = np.argsort(pred, kind="stable"), np.argsort(meas, kind="stable")
    out = {
        "spearman": float(spearmanr(pred, meas).statistic),
        "mape_pct": float(np.mean(np.abs(pred - meas) / meas) * 100),
    }
    for k in TOP_K:
        k_eff = min(k, len(entries))
        out[f"recall@{k}"] = len(set(order[:k_eff]) & set(truth[:k_eff])) / k_eff
        out[f"slowdown@{k}"] = float(meas[order[:k_eff]].min() / best)
        # What a random choice of k configs would reach, for comparison.
        rng = np.random.default_rng(0)
        draws = [meas[rng.choice(len(meas), k_eff, replace=False)].min() for _ in range(2000)]
        out[f"random_slowdown@{k}"] = float(np.mean(draws) / best)
    return out


def analyse(out: Path) -> None:
    data = json.loads((out / "cost_model_measurements.json").read_text())
    report: dict = {"gpu": data["gpu"], "rules": {}}
    for name in ("cnm_v1", "a40"):
        spec = SPECS[name]
        prepared = []
        for entry in data["problems"]:
            by_key = groups(entry["problem"])
            legal, _ = prune([c for cfgs in by_key.values() for c in cfgs], spec, entry["problem"])
            legal_ids = {c.key for c in legal}
            ran = [row for row in entry["rows"] if "measured_ns" in row]
            kept = []
            for row in ran:
                cfgs = [c for c in by_key[tuple(row["key"])] if c.key in legal_ids]
                if cfgs:
                    kept.append((cfgs, row["measured_ns"]))
            prepared.append((entry["problem"], kept, min(r["measured_ns"] for r in ran), len(entry["rows"]), len(ran)))

        rng = np.random.default_rng(0)
        samples = []
        for problem, kept, *_ in prepared:
            pick = rng.choice(len(kept), min(FIT_PER_PROBLEM, len(kept)), replace=False) if kept else []
            samples.append([CalibrationSample(problem, kept[i][0][0], kept[i][1]) for i in pick])

        rows = []
        for i, (problem, kept, best, n_all, n_ran) in enumerate(prepared):
            row = {"problem": label(problem), "distinct_kernels": n_all, "ran": n_ran, "legal": len(kept)}
            rows.append(row)
            if not kept:
                continue
            train = [s for j, group in enumerate(samples) if j != i for s in group]
            fitted = calibrate(train, spec, holdout_fraction=0.0, initial=Theta(), save=False).theta
            # Above 1.0 the rules threw away the fastest kernel.
            row["best_legal_vs_best_overall"] = min(ns for _, ns in kept) / best
            row["worst_legal_vs_best_overall"] = max(ns for _, ns in kept) / best
            row["before_calibration"] = score(problem, kept, Theta(), spec, best)
            row["calibrated_on_other_problems"] = score(problem, kept, fitted, spec, best)
            print(f"{name:<7} {row['problem']:<26} legal {len(kept):>3}/{n_all:<4}", *(
                f"{k}: rho {row[k]['spearman']:+.2f} @8 {row[k]['slowdown@8']:.2f}"
                for k in ("before_calibration", "calibrated_on_other_problems")
            ), f"random @8 {row['before_calibration']['random_slowdown@8']:.2f}", flush=True)
        report["rules"][name] = rows
    (out / "cost_model.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["warm", "measure", "analyse"])
    p.add_argument("--out", type=Path, default=Path("results/gpu"))
    p.add_argument("--limit", type=int, help="kernels per problem, for a quick check")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if args.command == "warm":
        warm_cache(args.shard, args.shards)
    elif args.command == "measure":
        measure_all(args.out, args.limit)
    else:
        analyse(args.out)


if __name__ == "__main__":
    main()
