# InductorTune

InductorTune is a placement-aware auto-tuning framework exposed as a real
`torch.compile` backend (`backend="inductortune"`). It captures the Dynamo FX
graph, normalizes it to aten, computes a stable graph signature, matches GEMM,
attention and pointwise-chain subgraphs, and lowers them to tunable Triton
kernel templates. A few thousand candidate tile/launch configurations are
enumerated per problem, pruned against a simulated cache-less scratchpad
budget and DMA burst rules *before* anything is benchmarked, ranked by a
calibrated roofline + DMA + launch cost model, and only the top-K survivors are
measured. Winning configs are persisted in a SQLite cache keyed by graph
signature, shapes, dtype, layout and placement, and tuned per-op costs are
exported as a JSON artifact for a downstream placement pass.

The project runs end to end on CPU-only machines. Two execution paths are
detected at import time:

* `cuda_triton` — CUDA and Triton are available: real Triton kernels are
  launched and wall-clock benchmarked with CUDA events.
* `sim` — otherwise: the same configs are evaluated by a deterministic
  accelerator simulator (cycle estimates; C++ core + Python fallback) **and**
  by real CPU wall-clock timings of tiled torch reference kernels.

Every artifact records which path produced it. On this machine the `sim` path
was used; CUDA was unavailable and is labelled as such everywhere.

## Architecture

```
                 torch.compile(model, backend="inductortune")
                                   │
                        Dynamo FX capture (gm + inputs)
                                   │
                   make_fx → aten graph, ShapeProp metadata
                                   │
                 graph_signature = sha256(nodes, targets, shapes,
                                          dtype, strides, layout, placement)
                                   │
                         lowering.match_graph()
             ┌─────────────────────┼──────────────────────┐
       AttentionTemplate      GemmTemplate        ElementwiseTemplate
   (matmul→scale→mask→       (mm / addmm / bmm /   (maximal pointwise
    softmax→matmul, sdpa)     2-D matmul)           chains)
             └─────────────────────┼──────────────────────┘
                                   │
              search_space.gemm_space / attention_space /
                     elementwise_space   (3,456 / 1,152 / 144)
                                   │
                    legality.prune()  ── scratchpad, vector width,
                     (BEFORE benchmarks)   DMA burst, bank conflicts,
                                            occupancy, grid bound
                                   │
              cost_model.simulate()  ── compute + DMA + latency +
                     (calibrated θ, C++ tile-loop core)   launch, roofline
                                   │
                 top-K only (default 8) → harness.measure()
                     real wall-clock / CUDA events, warmup, median
                                   │
            ops.* custom ops + Inductor fallback codegen for the rest
                                   │
          cache.TuningCache (SQLite)  ←  (signature, shape, dtype,
             ~/.cache/inductortune/tuning.db   layout, spec, backend, version)
                                   │
              placement.TensorPlacement per operand (SRAM / near / HBM)
                                   │
           runs/placement_costs.json, runs/kernel_results.json,
                   runs/e2e_results.json → runs/RESULTS.md
```

`inductor_hooks` additionally wraps Inductor's own autotune decision path
(`AlgorithmSelectorCache.__call__`, version-guarded) so an Inductor GEMM choice
list is pruned and reordered by the same cost model before Inductor benchmarks
it, and `PlacementAwareAutotuner` offers the same procedure as a drop-in
`triton.autotune` replacement.

### Modules

| module | responsibility |
|---|---|
| `env.py` | detect CUDA/Triton, expose `EXEC_BACKEND`, device, dtype, banner |
| `accel_spec.py` | `AcceleratorSpec`, JSON/YAML round trip, `SPECS` registry |
| `signature.py` | stable graph sha256 and shape key |
| `backend.py` | registered Dynamo backend, FX → aten, match, tune, rewrite, Inductor fallback |
| `lowering.py` | `LoweringRegistry`, `GemmTemplate`, `AttentionTemplate`, `ElementwiseTemplate`, FX subgraph matchers |
| `kernels/` | real Triton GEMM and flash-attention sources + launchers |
| `ops.py` | `torch.library.custom_op` wrappers that carry config ids through Inductor |
| `reference.py` | config-respecting tiled torch kernels (CPU path + correctness reference) |
| `models.py` | TinyGPT decoder with a static KV cache |
| `search_space.py` | `KernelConfig` and the three config enumerators |
| `legality.py` | six independently testable rules and exact `PruneReport` accounting |
| `sim_core.py` / `csrc/sim_core.cpp` | C++ tile-loop simulator with pure-Python fallback |
| `cost_model.py` | roofline + DMA + latency + launch model, `theta` calibration |
| `harness.py` | warmup/median/p10/p90/stddev measurement, top-K benchmark, baselines |
| `cache.py` | SQLite tuning cache with exact invalidation |
| `inductor_hooks.py` | Inductor choice-ranking hook + `PlacementAwareAutotuner` |
| `placement.py` | placements/layouts, cost-model effects, artifact schema |
| `e2e.py` | kernel sweep, TinyGPT prefill+decode, placement sweep |
| `calibration.py` | host calibration samples and fit |
| `report.py` | render `runs/RESULTS.md` from run artifacts |
| `cli.py` | `env`, `calibrate`, `tune`, `bench`, `e2e`, `report`, `cache` |

### The accelerator model

The default spec `specs/cnm_v1.json` models a compute-near-memory part with
16 cores, a 256 KiB software-managed scratchpad per core, a 512 GB/s DMA engine,
a 1024 GB/s HBM link, 64 TFLOP/s fp32 peak, 600 ns DMA latency, 2500 ns launch
overhead, 64 B vector width, 512 B minimum DMA burst and 8 SRAM banks. It is
**cache-less**: every A/B (or Q/K/V) tile is explicitly DMA'd; there are no
caches to hide traffic. That makes scratchpad footprint and DMA burst legality
first-class tuning constraints and is why the legality pass runs before the
benchmark pass.

`AcceleratorSpec` also carries `max_grid_blocks`; `specs/cnm_v1.json` can be
overridden with `INDUCTORTUNE_SPEC_DIR` or a custom JSON passed to the API.

## How to run

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install torch numpy scipy pytest ruff pybind11 ninja
pip install -e . --no-deps          # optional; `python -m inductortune.cli` works without it
# pip install triton                # only on CUDA hosts; optional

python -m inductortune.cli env
python -m inductortune.cli calibrate
python -m inductortune.cli tune --op gemm --shape 4096x4096x4096 --topk 8
python -m inductortune.cli tune --op attention --shape 1x8x512x64 --dry-run
python -m inductortune.cli bench --model tinygpt --op gemm --once
python -m inductortune.cli e2e
python -m inductortune.cli report
python -m inductortune.cli report --placement
pytest -q
ruff check .
```

A fresh-clone smoke flow:

```bash
rm -rf ~/.cache/inductortune
python -m inductortune.cli e2e --smoke
python -m inductortune.cli report
```

The C++ simulator core is compiled on demand into
`~/.cache/inductortune/cpp`; `INDUCTORTUNE_FORCE_PYTHON_SIM=1` forces the
pure-Python fallback. The tuning cache location is overridable with
`INDUCTORTUNE_CACHE` (use `:memory:` for an ephemeral cache).

## Results

<!-- RESULTS-START -->
This file is generated by `python -m inductortune.cli report` from `runs/*.json` artifacts produced by actual runs on the host below.

## Host and execution path

- capability banner: `[InductorTune] exec_backend=sim | torch 2.15.0 | cuda unavailable | triton unavailable | device=cpu | dtype=float32 | Darwin arm64`
- execution backend: **sim**
- accelerator spec: cnm_v1: 16 cores x 256 KiB SRAM, 1024 GB/s HBM, 512 GB/s DMA, 64 TFLOP/s peak
- CUDA: **not measured on this host (no CUDA)** — Triton kernels are present in the repo but were not executed here.
- All kernel timings below are real CPU wall-clock measurements of the tiled torch reference kernels; all accelerator figures are deterministic simulator output.

## Cost-model calibration

Fitted with `scipy.optimize.least_squares` on log-ratio residuals between predicted and measured times.

| coefficient | value |
|---|---:|
| compute_eff | 1.000 |
| dma_eff | 0.009 |
| latency_scale | 72.323 |
| launch_scale | 1.001e-04 |

| metric | value |
|---|---:|
| train samples / holdout samples | 27 / 9 |
| MAE (train) | 1.219 ms |
| MAPE (train) | 53.9% |
| MAPE at default θ=1 (before calibration) | 97.8% |
| MAPE (holdout) | 96.9% |
| Spearman rank correlation (train) | 0.925 |
| simulator backend | cpp |
| calibration wall-clock | 2.995 s |

## Kernel-level sweep

### Pruning funnel (before any benchmark)

| op | candidates | legal after pruning | eliminated | rejected by rule |
|---|---:|---:|---:|---|
| gemm | 13,824 | 5,088 | 8,736 (63.2%) | dma_burst_legal=5,184, fits_scratchpad=3,072, warp_occupancy=480 |
| attention | 3,456 | 1,044 | 2,412 (69.8%) | dma_burst_legal=2,160, fits_scratchpad=144, warp_occupancy=108 |

The simulated accelerator is cache-less: every A/B tile is DMA'd. The scratchpad rule rejects blocks whose working set exceeds 256 KiB per core; the DMA rule rejects tiles whose contiguous burst is below 512 B.

### Per-shape results

| op | shape | candidates | legal | benchmarked | predicted | measured best | eager | Inductor | speedup vs eager | speedup vs Inductor | MAPE | Spearman | top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| gemm | 4096x4096x4096 | 3,456 | 1,272 | 3 | 853.775 ms | 1,630.375 ms | 416.886 ms | 327.604 ms | 0.256× | 0.201× | 53.6% | 0.500 | no |
| gemm | 8192x4096x4096 | 3,456 | 1,272 | 3 | 1,705.110 ms | 3,172.818 ms | 537.191 ms | 794.114 ms | 0.169× | 0.250× | 56.0% | 1.000 | yes |
| gemm | 1x4096x4096 | 3,456 | 1,272 | 4 | 23.320 ms | 12.045 ms | 3.087 ms | 3.505 ms | 0.256× | 0.291× | 47.2% | 0.400 | yes |
| gemm | 1x1024x4096 | 3,456 | 1,272 | 4 | 5.853 ms | 2.000 ms | 0.382 ms | 0.328 ms | 0.191× | 0.164× | 112.3% | 0.400 | yes |
| attention | B1H8S128D64 | 1,152 | 348 | 4 | 0.308 ms | 0.667 ms | 0.243 ms | 0.306 ms | 0.364× | 0.459× | 66.0% | 0.000 | no |
| attention | B1H8S512D64 | 1,152 | 348 | 4 | 2.557 ms | 20.442 ms | 2.384 ms | 2.961 ms | 0.117× | 0.145× | 90.9% | 0.000 | no |
| attention | B1H8S2048D64 | 1,152 | 348 | 4 | 33.537 ms | 229.202 ms | 31.032 ms | 31.201 ms | 0.135× | 0.136× | 90.7% | -0.600 | no |

Aggregate: 17,280 candidates, 6,132 legal, 26 benchmarked. Mean MAPE 73.8%, mean Spearman 0.243, top-1 hit rate 0.429.

`predicted` is the calibrated analytic cost; `measured best` is the fastest of the top-K configs on this host. The simulated speedup relative to a vendor-like baseline config is in `runs/kernel_results.json` (`simulated_speedup`).

## End-to-end TinyGPT decode

TinyGPT: 4 layers, 8 heads, d_model=256, vocab=2048, 3,749,376 parameters. Prefill 128 tokens, then 128 autoregressive decode steps with a static KV cache.

| configuration | tokens/s | median ms/token | p10 | p90 | prefill | compile | tuning | cache hits / misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 420.660 | 2.021 | 1.326 | 4.134 | 12.813 ms | 0.000 s | 0 s | 0 / 0 |
| inductor_default | 232.920 | 2.395 | 1.510 | 6.134 | 25.175 ms | 6.513 s | 0 s | 0 / 0 |
| inductortune_cold | 98.347 | 8.636 | 5.937 | 13.760 | 89.944 ms | 8.610 s | 6.403 s | 36 / 16 |
| inductortune_warm | 94.370 | 8.441 | 5.456 | 13.021 | 131.050 ms | 2.511 s | 9.694e-04 s | 52 / 0 |

Decode-loop repeat throughputs (three repeats, tokens/s): eager: 463.6, 226.9, 420.7; inductor_default: 410.6, 232.9, 143.8; inductortune_cold: 98.3, 93.1, 116.7; inductortune_warm: 94.4, 94.0, 145.2.


Cache: cold run 36/52 hits, warm run 52/52 hits (100.0%).
Cold tuning wall-clock: 6.403 s; warm tuning wall-clock: 9.694e-04 s.

On this CPU host the tuned path executes tiled torch reference kernels; it is slower than MKL-backed eager/BLAS for large GEMMs and GPT decode. The CUDA path replaces the same configs with Triton kernels and was **not measured on this host (no CUDA)**.

### Inductor autotune hook

- candidates visible to the hook: 1; skipped by cost-model pruning: 0
- Inductor exposes 1 extern-kernel choice for GEMM on this CPU host; pruning therefore has nothing to remove here. On CUDA with max_autotune_gemm_backends=TRITON the same hook sees many Triton choices.
- Because Inductor exposes a single extern-kernel choice for GEMM on this CPU host, the hook cannot reduce Inductor's own candidate list here; the mechanism is exercised and version-guarded, and `runs/hook_stats.json` records the real counts. The measured Inductor compile times in `runs/e2e_results.json` are not attributable to pruning when zero choices were skipped.

### Pruning effect on tuning time (measured)

| metric | value |
|---|---:|
| config space | 3,456 |
| legal after scratchpad/DMA rules | 1,272 |
| benchmarked brute force | 1,272 |
| benchmarked top-K | 8 |
| brute-force wall-clock | 15.367 s |
| top-K wall-clock | 0.412 s |
| measured tuning-time reduction | 97.3% |

## Placement-aware tuning

Placement changes effective DMA bandwidth, latency and scratchpad budget. Cells are the fastest measured config for that (op, placement); `on_chip_sram` operands consume scratchpad but generate no DMA.

| op / shape | hbm/row_major | hbm/col_major | near_memory_bank/row_major | on_chip_sram/row_major | on_chip_sram/col_major | best |
|---|---|---|---|---|---|---|
| gemm_1024x1024x1024 | 20.324 ms | 21.923 ms | 24.013 ms | 27.130 ms | 23.328 ms | hbm/row_major (20.324 ms) |
| gemm_1x1024x1024 | 0.444 ms | 0.397 ms | 0.381 ms | 1.243 ms | 1.260 ms | near_memory_bank/row_major (0.381 ms) |
| attention_B1H8S512D64 | 9.187 ms | 13.800 ms | 9.948 ms | 9.361 ms | 9.305 ms | hbm/row_major (9.187 ms) |

### Placement costs (every tuned cell)

| op | shapes | placement / layout | best config | predicted | measured | SRAM | DMA bytes | confidence |
|---|---|---|---|---:|---:|---:|---:|:---:|
| gemm | M=1024, N=1024, K=1024 | hbm/row_major | 128x128x64 g8 w8 s2 swizzle_grouped/dma_double_buffered | 14.071 ms | 20.324 ms | 262,144 B | 7.130e+07 | measured |
| gemm | M=1024, N=1024, K=1024 | hbm/col_major | 128x128x64 g8 w4 s2 swizzle_grouped/dma_double_buffered | 14.147 ms | 21.923 ms | 262,144 B | 7.130e+07 | measured |
| gemm | M=1024, N=1024, K=1024 | near_memory_bank/row_major | 128x128x64 g8 w4 s2 swizzle_grouped/dma_double_buffered | 7.522 ms | 24.013 ms | 262,144 B | 7.130e+07 | measured |
| gemm | M=1024, N=1024, K=1024 | on_chip_sram/row_major | 128x128x64 g8 w4 s2 swizzle_grouped/dma_bulk | 0.846 ms | 27.130 ms | 163,840 B | 4.194e+06 | measured |
| gemm | M=1024, N=1024, K=1024 | on_chip_sram/col_major | 128x128x64 g8 w4 s2 swizzle_grouped/dma_bulk | 0.846 ms | 23.328 ms | 163,840 B | 4.194e+06 | measured |
| gemm | M=1, N=1024, K=1024 | hbm/row_major | 32x128x128 g8 w8 s2 swizzle_grouped/dma_double_buffered | 1.525 ms | 0.444 ms | 196,608 B | 5.374e+06 | measured |
| gemm | M=1, N=1024, K=1024 | hbm/col_major | 32x128x128 g8 w8 s2 swizzle_grouped/dma_double_buffered | 1.525 ms | 0.397 ms | 196,608 B | 5.374e+06 | measured |
| gemm | M=1, N=1024, K=1024 | near_memory_bank/row_major | 32x128x128 g8 w8 s2 swizzle_grouped/dma_double_buffered | 0.786 ms | 0.381 ms | 196,608 B | 5.374e+06 | measured |
| gemm | M=1, N=1024, K=1024 | on_chip_sram/row_major | 16x32x128 g8 w4 s2 swizzle_grouped/dma_bulk | 0.023 ms | 1.243 ms | 34,816 B | 65,536.000 | measured |
| gemm | M=1, N=1024, K=1024 | on_chip_sram/col_major | 16x32x128 g8 w4 s2 swizzle_grouped/dma_bulk | 0.023 ms | 1.260 ms | 34,816 B | 65,536.000 | measured |
| attention | B=1, H=8, S=512, D=64 | hbm/row_major | 128x128x32 g8 w8 s2 swizzle_grouped/dma_double_buffered | 2.519 ms | 9.187 ms | 262,144 B | 1.049e+07 | measured |
| attention | B=1, H=8, S=512, D=64 | hbm/col_major | 128x128x32 g8 w4 s2 swizzle_grouped/dma_double_buffered | 2.557 ms | 13.800 ms | 262,144 B | 1.049e+07 | measured |
| attention | B=1, H=8, S=512, D=64 | near_memory_bank/row_major | 128x128x32 g8 w8 s2 swizzle_grouped/dma_double_buffered | 1.392 ms | 9.948 ms | 262,144 B | 1.049e+07 | measured |
| attention | B=1, H=8, S=512, D=64 | on_chip_sram/row_major | 128x128x32 g8 w8 s2 swizzle_grouped/dma_bulk | 0.246 ms | 9.361 ms | 147,456 B | 1.049e+06 | measured |
| attention | B=1, H=8, S=512, D=64 | on_chip_sram/col_major | 128x128x32 g8 w4 s2 swizzle_grouped/dma_bulk | 0.246 ms | 9.305 ms | 147,456 B | 1.049e+06 | measured |

On this CPU host the reference kernel is placement-invariant (the placement only changes the simulator's DMA/latency/SRAM terms), so the measured spread between placements is run-to-run noise; the predicted column is the placement signal. Both winners are shown.

### Best placement per op/shape

| op / shape | best by measured | best by predicted | predicted config | measured |
|---|---|---|---|---:|
| gemm_1024x1024x1024 | hbm/row_major | on_chip_sram/row_major | 128x128x64 g8 w8 s2 swizzle_grouped/dma_double_buffered | 20.324 ms |
| gemm_1x1024x1024 | near_memory_bank/row_major | on_chip_sram/row_major | 32x128x128 g8 w8 s2 swizzle_grouped/dma_double_buffered | 0.381 ms |
| attention_B1H8S512D64 | hbm/row_major | on_chip_sram/row_major | 128x128x32 g8 w8 s2 swizzle_grouped/dma_double_buffered | 9.187 ms |

## Inductor hook statistics

| metric | value |
|---|---:|
| installed | yes |
| version_guard | ok |
| prune_events | 0 |
| choices_seen | 1 |
| choices_kept | 1 |
| choices_skipped | 0 |
| unparsed_choice_lists | 0 |
| install_count | 1 |
| uninstall_count | 0 |
| total_inductor_tuning_s | 3.210e-04 |

## Tests and CI

- local pytest: **61 passed**, 0 failed, 2 skipped in 15.260 s
- ruff: clean
- CI workflow: `.github/workflows/ci.yml` (GitHub Actions, ubuntu-latest, Python 3.11)
- CI status: workflow committed; not executed on GitHub from this host

## Files

- `runs/calibration.json`
- `runs/kernel_results.json`
- `runs/e2e_results.json`
- `runs/placement_costs.json`
<!-- RESULTS-END -->

## Limitations and next steps

* **Simulator fidelity.** The accelerator model is analytic: tile traffic,
  latency, overlap and issue overhead are modelled, but there is no detailed
  bank mapping, DRAM row-buffer or multi-tenant interference model. The
  calibration coefficients absorb the gap to the host that produced the
  measurements; the raw spec-limit prediction (`raw_total_ns`) is kept next to
  the calibrated one. A cycle-accurate simulator or real CNM hardware would
  replace the coefficients with measured efficiencies.
* **CPU host is a reference path.** On a CPU-only host, the tuned kernels are
  tiled torch/BLAS calls. They are genuinely config-dependent and correctly
  measured, but they are not the Triton kernels the model targets; large GEMMs
  and decode steps are slower than MKL-backed eager/Inductor. The Triton path
  is present and unit-tested for shape/legality logic but **not measured on
  this host (no CUDA)**.
* **Inductor hook is version-coupled.** The hook wraps
  `torch._inductor.select_algorithm.AlgorithmSelectorCache.__call__`. The
  install path checks the signature and falls back to a documented no-op shim
  with a warning if a future torch changes it. The supported version here is
  torch 2.15.0. On CPU, Inductor exposes a single extern-kernel GEMM choice, so
  there is nothing for the hook to prune; on CUDA with
  `max_autotune_gemm_backends="TRITON"` the choice list is large.
* **What an upstream hook should look like.** Rather than monkey-patching the
  selector cache, upstream Inductor should expose a pre-benchmark ranking /
  filtering callback on `autotune_select_algorithm` (choices + problem
  descriptor in, ordered subset out), and a stable `ChoiceCaller.config`
  accessor so external tuners do not have to parse choice names. The
  `PlacementAwareAutotuner` shows the intended interface: prune with explicit
  legality, rank with a cost model, benchmark a bounded top-K, persist the
  winner.
* **Placement pass.** `runs/placement_costs.json` is designed to be consumed by
  an upstream placement/partitioning pass; this repository tunes and exports
  costs but does not implement the global placement solver itself.
* **Measurement variance.** This is a shared CPU host without frequency
  pinning. The harness uses warmup, median + p10/p90 and outlier rejection, and
  the decode loop is repeated three times, but full-pipeline reruns still move
  absolute timings by tens of percent. Cold and warm InductorTune execute
  byte-identical compiled graphs; the meaningful cache effect is the tuning
  wall-clock (seconds to sub-millisecond), not the tokens/s difference between
  those two rows.
* **Search space.** The enumerators cover a curated grid (block sizes up to
  256, three load styles, three grid mappings). It is large enough to make
  pruning matter and small enough to tune in seconds, but not exhaustive over
  every Triton meta-parameter (e.g. num_ctas, warp specialization, TMA
  descriptors).
