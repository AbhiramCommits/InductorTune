"""Benchmark tuned Triton kernels against eager PyTorch and default Inductor.

Every kernel goes through ``torch.compile(backend="inductortune")``: the backend
matches the op, tunes it and rewrites the graph, and the compiled function is what
gets timed. Each variant is timed with CUDA events after a warmup, in rounds that
alternate between variants, and medians carry bootstrap 95% intervals.

    python scripts/gpu_benchmark.py --out results/gpu
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import inductortune.backend as backend
from inductortune.cache import TuningCache
from inductortune.env import CUDA_TRITON, capabilities
from inductortune.execute import EXECUTIONS
from inductortune.models import TinyGPT, TinyGPTConfig, make_decode_step_tensor_pos

DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


def cases(smoke: bool):
    """``(name, function, input shapes)`` for every benchmarked kernel."""
    gemm = [(256, 256, 256), (1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096),
            (1, 4096, 4096), (1, 1024, 4096)]
    attn = [(8, 128, 128, 64), (8, 512, 512, 64), (8, 2048, 2048, 64), (8, 1, 2048, 64)]
    chain = [2**16, 2**20, 2**24]
    if smoke:
        gemm, attn, chain = gemm[:1], attn[:1], chain[:1]
    for m, n, k in gemm:
        yield f"gemm {m}x{n}x{k}", torch.mm, [(m, k), (k, n)]
    for h, sq, sk, d in attn:
        yield (
            f"attention h{h} q{sq} kv{sk} d{d}",
            lambda q, k, v: F.scaled_dot_product_attention(q, k, v),
            [(1, h, sq, d), (1, h, sk, d), (1, h, sk, d)],
        )
    for n in chain:
        yield f"gelu(x)*2+1 n={n}", lambda x: F.gelu(x) * 2.0 + 1.0, [(n,)]
        yield f"silu(x)*y+x n={n}", lambda x, y: F.silu(x) * y + x, [(n,), (n,)]


def sample(fn, args, reps: int) -> list[float]:
    out = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        end.record()
        torch.cuda.synchronize()
        out.append(start.elapsed_time(end) * 1e3)
    return out


def interval(samples: list[float], rng) -> dict:
    x = np.asarray(samples)
    meds = np.median(x[rng.integers(0, len(x), (4000, len(x)))], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return {"median_us": float(np.median(x)), "ci95_us": [float(lo), float(hi)], "n": len(x)}


def ratio(base: list[float], other: list[float], rng) -> dict:
    """Speedup of ``other`` over ``base`` with a bootstrap interval."""
    a, b = np.asarray(base), np.asarray(other)
    r = np.median(a[rng.integers(0, len(a), (4000, len(a)))], axis=1) / np.median(
        b[rng.integers(0, len(b), (4000, len(b)))], axis=1
    )
    lo, hi = np.percentile(r, [2.5, 97.5])
    return {"speedup": float(np.median(a) / np.median(b)), "ci95": [float(lo), float(hi)]}


def bench_kernels(args) -> list[dict]:
    rng = np.random.default_rng(0)
    rows = []
    for dtype_name, dtype in DTYPES.items():
        for name, fn, shapes in cases(args.smoke):
            gen = torch.Generator(device="cuda").manual_seed(0)
            inputs = [torch.randn(s, device="cuda", dtype=dtype, generator=gen) for s in shapes]
            torch._dynamo.reset()
            variants = {
                "eager": fn,
                "inductor": torch.compile(fn, backend="inductor"),
                "inductortune": torch.compile(fn, backend="inductortune"),
            }
            row = {"case": name, "dtype": dtype_name}
            with torch.no_grad():
                expected = fn(*inputs).float()
                for label, variant in variants.items():
                    t0 = time.perf_counter()
                    got = variant(*inputs)
                    torch.cuda.synchronize()
                    row[f"{label}_first_call_s"] = time.perf_counter() - t0
                    err = (got.float() - expected).abs().max() / expected.abs().max().clamp_min(1e-12)
                    row[f"{label}_max_rel_error"] = float(err)
                info = backend.backend_info() or {}
                row["fallback"] = bool(info.get("fallback"))
                row["matches"] = [
                    {k: m[k] for k in ("template", "best_config", "legal", "candidates", "benchmarked",
                                       "tuning_time_s", "cache_hit")}
                    for m in info.get("matches", [])
                ]
                EXECUTIONS.clear()
                variants["inductortune"](*inputs)
                row["executed"] = {f"{op}:{impl}": n for (op, impl), n in EXECUTIONS.items()}
                for variant in variants.values():
                    sample(variant, inputs, args.warmup)
                times: dict[str, list[float]] = {label: [] for label in variants}
                for _ in range(args.rounds):
                    for label, variant in variants.items():
                        times[label] += sample(variant, inputs, args.reps)
            for label, samples in times.items():
                row[label] = interval(samples, rng)
            row["vs_eager"] = ratio(times["eager"], times["inductortune"], rng)
            row["vs_inductor"] = ratio(times["inductor"], times["inductortune"], rng)
            rows.append(row)
            print(
                f"{dtype_name} {name:<32} eager {row['eager']['median_us']:>9.1f}  "
                f"inductor {row['inductor']['median_us']:>9.1f}  "
                f"tuned {row['inductortune']['median_us']:>9.1f} us  "
                f"vs inductor {row['vs_inductor']['speedup']:.2f}x  {row['executed']}",
                flush=True,
            )
            del inputs, expected, got, variants
            torch.cuda.empty_cache()
    return rows


def bench_decode(args) -> list[dict]:
    """Greedy decoding of a randomly initialised TinyGPT, one token at a time."""
    cfg = TinyGPTConfig(n_layer=4, n_head=8, d_model=256, vocab=2048, max_pos=256)
    prompt, steps = 128, 16 if args.smoke else 100
    torch.manual_seed(0)
    model = TinyGPT(cfg).eval().cuda()
    tokens = torch.randint(0, cfg.vocab, (1, prompt), device="cuda")
    rng = np.random.default_rng(0)
    times: dict[str, list[float]] = {}
    rows, outputs = [], {}
    with torch.no_grad():
        logits, prefilled = model(tokens, model.make_cache(1), 0)
        first = logits[:, -1].argmax(-1, keepdim=True)
        for label in ("eager", "inductor", "inductortune"):
            torch._dynamo.reset()
            step = make_decode_step_tensor_pos(model)
            if label != "eager":
                step = torch.compile(step, backend=label)
            row = {"variant": label}
            times[label] = []
            for run in range(1 + args.rounds):  # run 0 is warmup
                cache = [(k.clone(), v.clone()) for k, v in prefilled]
                token, picked, last = first, [], None
                for i in range(steps):
                    pos = torch.tensor(prompt + i, device="cuda")
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    last, cache = step(token, cache, pos)
                    torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) * 1e6
                    if run:
                        times[label].append(dt)
                    elif i == 0:
                        row["first_call_s"] = dt / 1e6
                    token = last[:, -1].argmax(-1, keepdim=True)
                    picked.append(int(token))
            outputs[label] = (picked, last)
            row.update(interval(times[label], rng))
            row["tokens_per_s"] = 1e6 / row["median_us"]
            row["same_tokens_as_eager"] = picked == outputs["eager"][0]
            row["max_logit_difference"] = float((last - outputs["eager"][1]).abs().max())
            if label == "inductortune":
                info = backend.backend_info() or {}
                row["fallback"] = bool(info.get("fallback"))
                row["matched"] = [m["template"] for m in info.get("matches", [])]
                row["tuning_time_s"] = sum(m["tuning_time_s"] for m in info.get("matches", []))
                EXECUTIONS.clear()
                step(first, prefilled, torch.tensor(prompt, device="cuda"))
                row["executed"] = {f"{op}:{impl}": n for (op, impl), n in EXECUTIONS.items()}
            row["speedup_vs_eager"] = ratio(times["eager"], times[label], rng)
            if "inductor" in times:
                row["speedup_vs_inductor"] = ratio(times["inductor"], times[label], rng)
            rows.append(row)
            print("decode", row, flush=True)
    return rows


def compile_once(args) -> dict:
    """Compile a set of kernels with the persistent cache; report hits and tuning time."""
    hits = total = 0
    tuning = 0.0
    t0 = time.perf_counter()
    for name, fn, shapes in cases(args.smoke):
        if "4096x4096x4096" in name or f"n={2**24}" in name:
            continue
        torch._dynamo.reset()
        inputs = [torch.randn(s, device="cuda") for s in shapes]
        with torch.no_grad():
            torch.compile(fn, backend="inductortune")(*inputs)
        for m in (backend.backend_info() or {}).get("matches", []):
            total += 1
            hits += bool(m["cache_hit"])
            tuning += m["tuning_time_s"]
    return {"kernels": total, "cache_hits": hits, "tuning_s": tuning, "wall_s": time.perf_counter() - t0}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results/gpu"))
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--reps", type=int, default=25)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--compile-once", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if not CUDA_TRITON:
        sys.exit("this benchmark needs CUDA and Triton")
    backend.configure_backend(top_k=8, warmup=3, iters=15, use_cache=bool(args.compile_once), enabled=True)
    if args.compile_once:
        backend._CACHE = TuningCache(args.compile_once)
        print(json.dumps(compile_once(args)))
        return

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "capabilities": capabilities().as_dict(),
        "protocol": {"warmup": args.warmup, "reps": args.reps * args.rounds, "top_k": 8,
                     "timer": "CUDA events (kernels), synchronised wall clock (decode)"},
        "kernels": bench_kernels(args),
        "decode": bench_decode(args),
    }
    # Separate processes share only the SQLite cache on disk.
    db = args.out / "cache_runs.db"
    db.unlink(missing_ok=True)
    cmd = [sys.executable, __file__, "--compile-once", str(db)] + (["--smoke"] if args.smoke else [])
    runs = []
    for _ in range(3):
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
        runs.append(json.loads(out.strip().splitlines()[-1]))
        print("cache run", runs[-1], flush=True)
    db.unlink(missing_ok=True)
    payload["cache_runs"] = runs
    (args.out / "benchmark.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
