"""One test per legality rule, plus exact pruning accounting."""

from __future__ import annotations

from dataclasses import replace

from inductortune import SPECS
from inductortune.legality import (
    PruneReport,
    bank_conflict_free,
    divisibility,
    dma_burst_legal,
    fits_scratchpad,
    grid_bound,
    prune,
    warp_occupancy,
    working_set_bytes,
)
from inductortune.search_space import KernelConfig, gemm_space

SPEC = SPECS["cnm_v1"]
PROBLEM = {"op": "gemm", "M": 1024, "N": 1024, "K": 1024, "dtype": "float32", "elem_bytes": 4}


def _cfg(**kwargs) -> KernelConfig:
    base = dict(
        block_m=64,
        block_n=64,
        block_k=64,
        group_m=1,
        num_warps=4,
        num_stages=2,
        grid_mapping="row_major",
        load_style="dma_double_buffered",
    )
    base.update(kwargs)
    return KernelConfig(**base)


def test_fits_scratchpad_exactly_at_budget() -> None:
    cfg = _cfg()
    used = working_set_bytes(cfg, PROBLEM)
    fits = replace(cfg, buffer_budget_bytes=used)
    over = replace(cfg, buffer_budget_bytes=used - 1)
    assert fits_scratchpad(fits, SPEC, PROBLEM)[0] is True
    ok, reason = fits_scratchpad(over, SPEC, PROBLEM)
    assert ok is False
    assert "scratchpad" in reason


def test_divisibility_rejects_non_vector_multiple() -> None:
    # 1 fp32 element = 4 B, not a multiple of the 64 B vector width.
    cfg = _cfg(block_k=1)
    ok, reason = divisibility(cfg, SPEC, PROBLEM)
    assert ok is False
    assert "vector_width" in reason
    assert divisibility(_cfg(), SPEC, PROBLEM)[0] is True


def test_dma_burst_rejects_small_burst_for_large_problem() -> None:
    cfg = _cfg(block_k=16, block_n=32)
    ok, reason = dma_burst_legal(cfg, SPEC, PROBLEM)
    assert ok is False
    assert "burst" in reason
    assert dma_burst_legal(_cfg(block_k=128, block_n=128), SPEC, PROBLEM)[0] is True


def test_bank_conflict_rule() -> None:
    # blocked layout with block_n=8: row stride = 8*4 = 32 B = 8 banks * 4 B.
    cfg = _cfg(block_n=8, layout="blocked")
    ok, reason = bank_conflict_free(cfg, SPEC, PROBLEM)
    assert ok is False
    assert "banks" in reason
    assert bank_conflict_free(_cfg(block_n=8, layout="row_major"), SPEC, PROBLEM)[0] is True


def test_warp_occupancy_rejects_starved_block() -> None:
    cfg = _cfg(block_m=8, block_n=8, num_warps=32)
    ok, reason = warp_occupancy(cfg, SPEC, PROBLEM)
    assert ok is False
    assert "starves" in reason


def test_warp_occupancy_rejects_pipeline_over_budget() -> None:
    used = working_set_bytes(_cfg(block_m=128, block_n=128, block_k=64), PROBLEM)
    cfg = _cfg(block_m=128, block_n=128, block_k=64, num_stages=8, buffer_budget_bytes=used)
    ok, reason = warp_occupancy(cfg, SPEC, PROBLEM)
    assert ok is False
    assert "pipeline" in reason


def test_grid_bound_rule() -> None:
    tiny = replace(SPEC, max_grid_blocks=4)
    ok, reason = grid_bound(_cfg(block_m=64, block_n=64), tiny, PROBLEM)
    assert ok is False
    assert "grid" in reason
    assert grid_bound(_cfg(), SPEC, PROBLEM)[0] is True


def test_prune_accounting_is_exact() -> None:
    configs = gemm_space(SPEC, 1024, 1024, 1024)
    survivors, report = prune(configs, SPEC, PROBLEM)
    assert isinstance(report, PruneReport)
    assert report.total == len(configs)
    assert report.legal == len(survivors)
    assert report.total == report.legal + sum(report.rejected_by_rule.values())
    assert report.eliminated == report.total - report.legal
    assert report.funnel_line().startswith(f"{len(configs):,} candidates")


def test_prune_leaves_a_healthy_search_space() -> None:
    configs = gemm_space(SPEC, 1024, 1024, 1024)
    survivors, report = prune(configs, SPEC, PROBLEM)
    assert 0 < len(survivors) < len(configs)
    assert report.legal == len(survivors)
    assert report.rejected_by_rule["fits_scratchpad"] > 0


def test_gpu_rules_reject_tiles_that_spill_and_keep_the_fast_ones() -> None:
    from inductortune.accel_spec import SPECS
    from inductortune.legality import prune

    gpu = SPECS["a40"]
    gemm = {"op": "gemm", "M": 1024, "N": 1024, "K": 1024, "dtype": "float32", "elem_bytes": 4}
    fast = KernelConfig(64, 128, 32, num_warps=4, num_stages=3)
    spilled = KernelConfig(64, 128, 128, num_warps=4, num_stages=2)  # measured 7.6x slower
    legal, report = prune([fast, spilled], gpu, gemm)
    assert legal == [fast]
    assert report.rejected_by_rule["register_limit"] == 1
    # The simulated accelerator's burst rule used to reject this half-precision tile.
    half = {**gemm, "dtype": "float16", "elem_bytes": 2}
    assert prune([fast], gpu, half)[0] == [fast]
    assert prune([fast], SPECS["cnm_v1"], half)[0] == []
