# InductorTune

A `torch.compile` backend that replaces matrix multiplies, attention and chains of
elementwise operations with its own Triton kernels. It tries several tile sizes for each,
keeps the fastest, and stores the choice in SQLite so the next process skips the search.

**Environment for the GPU results:** NVIDIA A40, driver 595.112.07, PyTorch 2.8.0+cu128, Triton 3.4.0, Python 3.12.

## GPU results

The tuned kernels are correct but slower than Inductor in all 32 cases. They beat eager
PyTorch only on large elementwise chains. Medians of 100 runs in µs, from
[`benchmark.json`](results/gpu/benchmark.json), which also has the 95% intervals:

| Case | dtype | Eager | Inductor | InductorTune | vs Inductor |
|---|---|---:|---:|---:|---:|
| Matmul 1024³ | fp32 | 138 | 171 | 266 | 0.65x |
| Matmul 4096³ | fp32 | 6,092 | 6,089 | 7,454 | 0.82x |
| Matmul 4096³ | fp16 | 1,256 | 1,299 | 1,500 | 0.87x |
| Attention, 2048 tokens | fp32 | 1,025 | 1,064 | 1,817 | 0.59x |
| Attention, 1 query, 2048 keys | fp32 | 295 | 330 | 364 | 0.91x |
| `gelu(x)*2+1`, 16.8M values | fp32 | 735 | 274 | 329 | 0.83x |
| `silu(x)*y+x`, 16.8M values | fp32 | 974 | 395 | 451 | 0.87x |

Small cases do worst (0.35x to 0.55x): no tuned kernel took less than 125 µs, while Inductor
needed as little as 60.

**Text generation** (a small untrained GPT, one token at a time): eager 499 tokens/s, Inductor 910,
InductorTune 203. All three produce the same tokens.

**Tuning cache:** tuning 13 kernels took 7.3 s in the first process. The next two processes
found all 13 in the cache in under 1 ms.

### Rules for the wrong hardware

The first version pruned tiles with the rules of an imaginary accelerator, even on a real
GPU. With GPU rules instead ([before](results/gpu/benchmark_simulated_rules.json), µs):

| Case | Simulated rules | GPU rules |
|---|---:|---:|
| Matmul 4096³, fp16 | 21,306 | 1,500 |
| Matmul 2048³, fp16 | 2,561 | 314 |
| Matmul 2048³, fp32 | 1,289 | 1,108 |
| Matmul 4096³, fp32 | 7,310 | 7,454 |
| Attention 512 and 2048 tokens, fp16 | no legal tile | 196 and 283 |

### Does the cost model predict real speed?

Not for matmuls. For ten problems I timed every distinct kernel that fits on the A40, leaving
out those that need more than 255 registers, and compared the order with the model's ([`cost_model.json`](results/gpu/cost_model.json)). "Best of 8" is
how much slower the best of eight tried kernels is than the fastest of all:

| Problem | Rank correlation | Best of 8, model | After recalibration | Best of 8, random |
|---|---:|---:|---:|---:|
| Matmul 512³ | -0.34 | 1.36x | 1.21x | 1.03x |
| Matmul 1024³ | 0.30 | 1.08x | 1.25x | 1.06x |
| Matmul 2048³ | 0.64 | 1.13x | 1.30x | 1.08x |
| Matmul 2048×512×1024 | 0.33 | 1.08x | 1.27x | 1.07x |

Eight random kernels beat the model's eight on all four, and recalibrating on the other
problems helped only one. On the three attention and three elementwise problems, with 11 to 21
allowed kernels each, the model's eight were as good as random or slightly better on five and
slightly worse on one. GPU tuning therefore benchmarks a fixed random sample of the
allowed kernels.

## Simulated accelerator

Without a GPU, the same pipeline runs against `cnm_v1`, a made-up chip with a 256 KiB
scratchpad per core and no caches. Its numbers are model output, not measurements of any
hardware. The CPU timings next to them come from tiled PyTorch reference kernels, not
Triton. See [`runs/RESULTS.md`](runs/RESULTS.md),
[the cost model](docs/cost_model.md) and [the pruning rules](docs/legality_rules.md).

## Validated and not validated

- **Validated on the A40:** all 98 tests pass. The benchmark counts kernel launches, and
  every case ran the Triton kernel with no fallback.
- **Validated in CI:** the tests that need no GPU, and a short simulator run.
- **Not validated:** other GPUs, trained models, and any real compute-near-memory chip.

## How to run

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"          # on a CUDA machine also: pip install triton
pytest -q

# GPU
python scripts/gpu_benchmark.py
python scripts/gpu_cost_model.py measure
python scripts/gpu_cost_model.py analyse

# Simulator and CPU reference
python -m inductortune.cli e2e --smoke
python -m inductortune.cli report
```

## Limitations

- For speed, use Inductor. This project is useful for studying tuning, not for faster models.
- The register limit in the GPU rules was chosen from the same A40 sweep it is judged on.
- The sweep covers fp32 only. In fp16 the same rule was tested only through the benchmark.
- `specs/a40.json` holds approximate figures and is used for every CUDA GPU.
- The hook into Inductor's own autotuner depends on private PyTorch functions and may break
  with a new release.

## What I learned

- A tuner is only as good as its rules. Mine rejected the fast tiles because they described
  a chip that doesn't exist, and nothing looked wrong until I ran it on a GPU.
- Random choice is the baseline a cost model has to beat. Mine had a positive rank
  correlation on three of four matmuls and still picked worse kernels than chance on all four.
- Triton uses reduced-precision TF32 multiplies by default and PyTorch doesn't. That one
  setting caused 19 of my 20 first GPU test failures.
- When a kernel needs more registers than the GPU has, it still runs, just up to 16 times slower.
