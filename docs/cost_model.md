# Cost model

The model describes the simulated accelerator. On an A40 its best eight
matmul kernels were slower than eight random ones (`results/gpu/cost_model.json`), so GPU tuning does not use it to
choose what to benchmark.

The model predicts the execution time of one `KernelConfig` on one problem for
the `AcceleratorSpec` (default `cnm_v1`). All times are nanoseconds.

## Terms

### Compute

```
padded_flops   = grid_blocks × steps_per_block × flops_per_step
compute_ns     = padded_flops / (peak_flops_per_ns × θ_compute)
```

`peak_flops_per_ns = peak_flops_tflops × 1e12 / 1e9`. Padded (tile-rounded)
FLOPs are used so partial edge tiles pay for the full tile.

### DMA

The accelerator is cache-less: every operand tile is DMA'd from its placement.

```
A_bytes = grid × k_steps × block_m × block_k × elem
B_bytes = grid × k_steps × block_k × block_n × elem
C_bytes = grid × block_m × block_n × elem
dma_ns  = (A_bytes / bw_A + B_bytes / bw_B + C_bytes / dma_bw) / θ_dma
```

`bw_A/bw_B` depend on placement:

| placement | effective bandwidth | latency factor |
|---|---|---|
| `hbm` | `dma_bandwidth_gbps` | 1.0 |
| `near_memory_bank` | `min(hbm_bandwidth_gbps, 2 × dma_bandwidth_gbps)` | 0.6 |
| `on_chip_sram` | no DMA (resident) | 0 |

Grid mapping and grouping add a locality factor to `dma_ns`
(`swizzle_grouped` 0.94, `col_major` 1.02, `row_major` 1.0; `group_m > 1` 0.96)
and resident operands add to the scratchpad footprint, which the legality rules
check separately.

A **tile-regularity** factor models pipeline under-utilisation for very
rectangular or shallow-K tiles:

```
tile_eff = max(0.7, (min(bm,bn)/max(bm,bn) × min(bk,64)/64) ** 0.25)
dma_ns  /= tile_eff          (GEMM and attention only)
```

It is a structural term, not part of the fitted `theta`.

During top-K benchmarking, configs whose CPU execution is identical (same tile
shape and thread count) are benchmarked once
(`KernelConfig.measurement_key`); the highest-ranked representative is kept.
Pipeline depth, grid mapping and load style only change the accelerator's
predicted cost, not the tiled torch reference kernel's wall-clock.

### Latency and pipeline fill

Exposed transfer latency depends on the load style:

```
double buffered: exposed = blocks × num_stages + grid            # fill + writeback
dma bulk:        exposed = blocks × k_steps + grid
streaming:       exposed = blocks × k_steps × 2 + grid
latency_ns = exposed × dma_latency_ns × θ_latency
             / min(num_cores, blocks)
             × latency_factor(num_warps, placement)
fill_ns    = num_stages × dma_latency_ns × 0.25   (double buffered only)
```

A fixed DMA issue overhead of 30 ns per request is added; this is what makes
finer K tiling measurably different from coarse tiling.

### Launch

```
launch_ns = launch_overhead_ns × θ_launch
```

### Composition

```
streaming:          total = compute + dma + latency + fill + launch
dma_bulk:           total = max(compute, dma) + latency + launch
dma_double_buffered total = max(compute, dma) + 0.5 × latency + fill + launch
```

### Roofline classification

```
arithmetic_intensity = measured_flops / bytes_moved
machine_balance      = peak_flops_per_ns / dma_bytes_per_ns   # FLOP/byte
bound                = "compute" if AI >= balance else "bandwidth"
```

A raw, uncalibrated prediction (`raw_total_ns`, spec limits, θ = 1) is stored
alongside the calibrated `total_ns`.

## Calibration

`θ = (compute_eff, dma_eff, latency_scale, launch_scale)` lives in
`calibration/theta.json`. `calibrate(samples)` minimises

```
r_i(θ) = log(predicted_total_ns(θ, sample_i)) − log(measured_ns_i)
```

with `scipy.optimize.least_squares(method="trf", bounds=[1e-5, 1e3])`.
Every fourth sample is held out deterministically; the reported holdout MAPE is
computed on samples the optimiser never saw.

Metrics reported by `cli calibrate`:

* MAE and MAPE on the training samples,
* MAPE at the default θ = 1 (the uncalibrated "before" number),
* holdout MAPE,
* Spearman rank correlation between predicted and measured times,
* the simulator backend used (`cpp` or `python`) and the calibration wall time.

On a CPU the samples are wall-clock measurements of the tiled
torch reference kernels. On a CUDA host the same procedure measures the Triton
kernels. θ therefore absorbs the difference between the paper accelerator and
the machine actually used; the uncalibrated `raw_total_ns` preserves the
spec-limit prediction.

## Simulator core

`csrc/sim_core.cpp` accumulates compute, DMA and latency over the tile loop and
is loaded through `torch.utils.cpp_extension.load`. `sim_core.py` contains the
identical Python loop. `tests/test_cost_model.py` asserts agreement within
1e-6 relative error, and `INDUCTORTUNE_FORCE_PYTHON_SIM=1` forces the fallback.
