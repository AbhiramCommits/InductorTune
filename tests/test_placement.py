"""Placement model and exported placement-cost schema tests."""

from __future__ import annotations

import json

import pytest

from inductortune import SPECS
from inductortune.cost_model import simulate
from inductortune.legality import working_set_bytes
from inductortune.placement import (
    PLACEMENT_SCHEMA,
    PlacementLocation,
    TensorPlacement,
    validate_placement_artifact,
    validate_placement_entry,
)
from inductortune.search_space import KernelConfig
from inductortune.tuner import TuneOptions, tune_problem

SPEC = SPECS["cnm_v1"]
PROBLEM = {"op": "gemm", "M": 512, "N": 512, "K": 512, "dtype": "float32", "elem_bytes": 4}


def test_placement_changes_ranking_and_dma() -> None:
    cfg = KernelConfig(64, 64, 64, group_m=1, num_warps=4, num_stages=2, load_style="dma_double_buffered")
    hbm = simulate(cfg, PROBLEM, SPEC, placements={"a": TensorPlacement("hbm")})
    near = simulate(cfg, PROBLEM, SPEC, placements={"a": TensorPlacement("near_memory_bank")})
    sram = simulate(cfg, PROBLEM, SPEC, placements={"a": TensorPlacement("on_chip_sram")})
    assert hbm.total_ns != near.total_ns or hbm.total_ns != sram.total_ns
    assert sram.bytes_moved < hbm.bytes_moved
    assert sram.sram_bytes_used > working_set_bytes(cfg, PROBLEM)


def test_placement_parse_and_tags() -> None:
    p = TensorPlacement.parse("on_chip_sram")
    assert p.location is PlacementLocation.ON_CHIP_SRAM
    assert "on_chip_sram" in p.cache_tag
    assert TensorPlacement.from_dict(p.to_dict()) == p


def test_placement_entry_schema_validator() -> None:
    entry = {
        "op": "gemm",
        "shapes": {"M": 512, "N": 512, "K": 512},
        "dtype": "float32",
        "placement": "hbm",
        "layout": "row_major",
        "best_config": {"block_m": 64, "block_n": 64, "block_k": 64},
        "predicted_ns": 100.0,
        "measured_ns": 120.0,
        "sram_bytes": 100000,
        "bytes_dma": 2048,
        "confidence": "measured",
    }
    assert validate_placement_entry(entry) == []
    broken = dict(entry)
    broken.pop("measured_ns")
    assert validate_placement_entry(broken)
    broken["confidence"] = "guess"
    assert any("confidence" in e for e in validate_placement_entry({**entry, "confidence": "guess"}))
    assert PLACEMENT_SCHEMA["items"]["required"][0] == "op"


def test_tune_problem_with_placement_emits_measurable_entry() -> None:
    from inductortune.lowering import GemmTemplate

    result = tune_problem(
        PROBLEM,
        SPEC,
        GemmTemplate(),
        options=TuneOptions(top_k=1, warmup=0, iters=1, use_cache=False),
        placements={"a": TensorPlacement("hbm")},
    )
    entry = {
        "op": "gemm",
        "shapes": {"M": 512, "N": 512, "K": 512},
        "dtype": "float32",
        "placement": "hbm",
        "layout": "row_major",
        "best_config": result.best_config.to_dict(),
        "predicted_ns": result.predicted_ns,
        "measured_ns": result.measured_ns,
        "sram_bytes": working_set_bytes(result.best_config, PROBLEM),
        "bytes_dma": result.extra.get("bytes_dma", 1),
        "confidence": "measured" if result.benchmarked else "model-only",
    }
    assert validate_placement_entry(entry) == []


def test_generated_placement_artifact_matches_schema() -> None:
    from inductortune.report import RUNS_DIR

    path = RUNS_DIR / "placement_costs.json"
    if not path.exists():
        pytest.skip("run `python -m inductortune.cli e2e` to generate placement_costs.json")
    data = json.loads(path.read_text())
    assert validate_placement_artifact(data["entries"]) == []
    assert data["best_by_op"]


def test_placement_aware_cost_export_has_required_fields() -> None:
    from inductortune.report import RUNS_DIR

    path = RUNS_DIR / "placement_costs.json"
    if not path.exists():
        pytest.skip("run `python -m inductortune.cli e2e` to generate placement_costs.json")
    data = json.loads(path.read_text())
    for entry in data["entries"]:
        assert entry["exec_backend"] in ("sim", "cuda_triton")
        assert entry["placement"] in (
            "on_chip_sram",
            "near_memory_bank",
            "hbm",
        )
        assert entry["confidence"] in ("measured", "model-only")
        assert entry["predicted_ns"] > 0
        assert entry["bytes_dma"] >= 0
