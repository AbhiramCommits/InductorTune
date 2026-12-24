# Legality rules

The six rules below describe the simulated accelerator `cnm_v1`. On a GPU
(`"scratchpad": false` in the spec, e.g. `specs/a40.json`) only `divisibility`,
`grid_bound` and `register_limit` apply:

```
registers = (tiles read per step + fp32 accumulator, in 32-bit words) / (32 × num_warps)
```

Rejected when `registers > 200`. The limit was picked from the A40 sweep in
`results/gpu/cost_model_measurements.json`, so it is not an independent test. A
kernel that needs too much shared memory is found when Triton raises
`OutOfResources`, and skipped.

# Rules of the simulated accelerator

Candidates are rejected **before any benchmark**. `legality.prune` applies the
rules in the order below; a config rejected by several rules is attributed to
the first one, so `total == legal + Σ rejected_by_rule`.

Every predicate has the signature `(config, spec, problem) -> (bool, reason)`
and is individually testable.

## 1. `fits_scratchpad` — cache-less SRAM budget

```
working_set = (A_tile + B_tile + accumulator) × double_buffer_factor + resident_bytes
A_tile      = block_m × block_k × elem          (GEMM)
B_tile      = block_k × block_n × elem          (GEMM)
accumulator = block_m × block_n × elem
budget      = config.buffer_budget_bytes or spec.sram_bytes_per_core
```

`double_buffer_factor` is 2 for `dma_double_buffered` and `streaming`, 1 for
`dma_bulk`. Attention uses Q, K+V and scores+output tiles; elementwise uses one
chunk. `resident_bytes` is the scratchpad occupied by operands placed
`on_chip_sram` (they need no DMA but still consume the budget).

Rejected when `working_set > budget`.

## 2. `divisibility` — vector width and loop legality

```
for each tile extent used by the op:
    (extent × elem_bytes) % spec.vector_width == 0
block_k ≤ reduction extent (K for GEMM, D for attention)
block_n ≤ N, block_m ≤ M   (GEMM, when the dimension is at least one vector)
num_warps ∈ {1,2,4,8,16,32}, num_stages ≥ 1
```

`vector_width` is interpreted in **bytes** (64 B); fp32 tiles of 16 elements
are legal, a single-element tile is not.

## 3. `dma_burst_legal` — minimum burst

```
tile_elems = max(block_k, block_n)   (GEMM)
           = max(block_m, block_n)   (attention)
           = block_m                 (elementwise)
extent     = max(K, N) / max(S, D) / numel
burst      = min(tile_elems, extent) × elem_bytes
floor      = extent × elem_bytes
legal      = burst ≥ min_dma_burst_bytes OR floor < min_dma_burst_bytes
```

The second clause handles problems whose whole contiguous extent is smaller
than the preferred burst (small GEMMs, D=64 attention): no configuration could
ever satisfy the rule, so the op is legal but flagged as under-utilising the
DMA engine.

## 4. `bank_conflict_free`

```
stride_elems = block_n + row_padding        (row_major)
             = block_n                     (blocked)
             = block_m + row_padding       (col_major)
rejected when (stride_elems × elem_bytes) % (num_sram_banks × elem_bytes) == 0
```

A row stride that is a multiple of the bank count maps every row of the tile to
the same bank. Real kernels insert one element of padding; `row_padding_elems`
models that, and `layout="blocked"` deliberately exposes unpadded conflicts.

## 5. `warp_occupancy`

```
elems_per_thread = block_m × block_n / (num_warps × 32)      (GEMM/attention)
                 = block_m / (num_warps × 32)                 (elementwise)
0.5 ≤ elems_per_thread ≤ 256
```

Then the pipeline must coexist with the accumulator:

```
stage_bytes = (A_tile + B_tile) / double_buffer_factor
required    = accumulator + stage_bytes × num_stages + resident_bytes
rejected when required > budget
```

## 6. `grid_bound`

```
grid = ceil(M/block_m) × ceil(N/block_n)          (GEMM)
     = B × H × ceil(S/block_m)                     (attention)
     = ceil(numel/block_m)                         (elementwise)
rejected when grid > spec.max_grid_blocks
```

## Pruning funnel

`PruneReport` records `total`, `legal`, `rejected_by_rule` (first failure),
`per_rule_failures` (all failures) and one concrete example per rule. The CLI
prints it for every tuning run:

```
3,456 candidates -> 1,272 legal (63.2% eliminated);
rejected: fits_scratchpad=768, dma_burst_legal=1,296, warp_occupancy=120
```
