# Placement-cost artifact schema

`python -m inductortune.cli e2e` writes `runs/placement_costs.json`. A
downstream placement pass can consume it without importing InductorTune.

## Top level

```json
{
  "exec_backend": "sim | cuda_triton",
  "host": "<capability banner>",
  "cuda_note": "not measured on this host (no CUDA) | ''",
  "spec": "cnm_v1: ...",
  "schema": "runs/placement_costs.schema.json",
  "entries": [ <entry>, ... ],
  "matrix": { "<op>_<shape>": { "<placement>/<layout>": {...} } },
  "best_by_op": { "<op>_<shape>": { "placement": ..., "measured_ns": ..., "config": ... } }
}
```

## Entry

| field | type | meaning |
|---|---|---|
| `op` | string | `gemm` or `attention` |
| `shapes` | object | problem dimensions (`M,N,K` or `B,H,S,D`) |
| `dtype` | string | element dtype |
| `placement` | enum | `on_chip_sram`, `near_memory_bank`, `hbm` |
| `layout` | enum | `row_major`, `col_major`, `blocked` |
| `best_config` | object | tuned `KernelConfig` (tiles, warps, stages, mapping, load style) |
| `predicted_ns` | number | calibrated cost-model prediction |
| `measured_ns` | number | fastest measured top-K wall-clock on this host (0 if unmeasured) |
| `sram_bytes` | integer | working set after placement-induced residency |
| `bytes_dma` | number | DMA bytes moved for the winning config |
| `confidence` | enum | `measured` (benchmarked) or `model-only` (dry run) |
| `operand` | string | which operand carries the placement (`a` or `q`) |
| `spec_name` | string | accelerator spec name |
| `exec_backend` | string | which execution path produced the measurement |

Validation: `inductortune.placement.validate_placement_entry` and
`validate_placement_artifact` implement the required keys, numeric types and
enums. `tests/test_placement.py` validates both a synthesized entry and the
generated artifact.

## Semantics

A placement changes the model in three places:

1. **DMA traffic** — an `on_chip_sram` operand is resident and contributes no
   DMA bytes; `near_memory_bank` runs at up to twice the DMA rate.
2. **Latency** — near-memory transfers expose 0.6× the HBM latency; on-chip
   operands expose none.
3. **Scratchpad** — a resident operand consumes one tile of the per-core SRAM
   budget, which the `fits_scratchpad` and `warp_occupancy` rules account for,
   so legality itself can flip with placement.

The cache key includes the placement tag
(`<location>/<layout>/b<bank>/s<shard>`), so a placement change never reuses a
stale winner.
