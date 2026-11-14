"""Tensor placement and layout model.

Placement is a first-class tuning dimension: the same kernel shape can be fed
from HBM, from a near-memory bank, or from data already resident in the core's
scratchpad. Each location changes the effective DMA bandwidth, the latency per
transfer, and — for on-chip operands — the scratchpad budget available to the
kernel (the operand consumes SRAM but needs no DMA at all).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

__all__ = [
    "PlacementLocation",
    "TensorLayout",
    "TensorPlacement",
    "ALL_PLACEMENTS",
    "placement_grid",
    "export_schema_json",
    "validate_placement_entry",
    "validate_placement_artifact",
    "tune_for_placements",
    "placement_sram_bytes",
    "placement_dma_bytes",
]


class PlacementLocation(StrEnum):
    ON_CHIP_SRAM = "on_chip_sram"
    NEAR_MEMORY_BANK = "near_memory_bank"
    HBM = "hbm"


class TensorLayout(StrEnum):
    ROW_MAJOR = "row_major"
    COL_MAJOR = "col_major"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class TensorPlacement:
    """Where and how one operand lives."""

    location: PlacementLocation | str = PlacementLocation.HBM
    layout: TensorLayout | str = TensorLayout.ROW_MAJOR
    bank: int = -1
    shard: int = -1

    def __post_init__(self) -> None:
        object.__setattr__(self, "location", PlacementLocation(self.location))
        object.__setattr__(self, "layout", TensorLayout(self.layout))

    @property
    def tag(self) -> str:
        return self.location.value

    @property
    def cache_tag(self) -> str:
        """Stable tag folded into cache keys."""
        return f"{self.location.value}/{self.layout.value}/b{self.bank}/s{self.shard}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["location"] = self.location.value
        data["layout"] = self.layout.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TensorPlacement:
        return cls(**{k: data[k] for k in ("location", "layout", "bank", "shard") if k in data})

    @classmethod
    def parse(cls, value: TensorPlacement | str | dict[str, Any]) -> TensorPlacement:
        if isinstance(value, TensorPlacement):
            return value
        if isinstance(value, dict):
            return cls.from_dict(value)
        return cls(location=value)

    def describe(self) -> str:
        return f"{self.location.value}@{self.layout.value}" + (
            f"/bank{self.bank}" if self.bank >= 0 else ""
        )


HBM = TensorPlacement(PlacementLocation.HBM)
NEAR = TensorPlacement(PlacementLocation.NEAR_MEMORY_BANK)
SRAM = TensorPlacement(PlacementLocation.ON_CHIP_SRAM)
SRAM_COL = TensorPlacement(PlacementLocation.ON_CHIP_SRAM, TensorLayout.COL_MAJOR)
HBM_COL = TensorPlacement(PlacementLocation.HBM, TensorLayout.COL_MAJOR)

#: Placement combinations exercised by ``cli report --placement``.
ALL_PLACEMENTS: tuple[TensorPlacement, ...] = (HBM, HBM_COL, NEAR, SRAM, SRAM_COL)

PLACEMENT_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "required": [
            "op",
            "shapes",
            "dtype",
            "placement",
            "layout",
            "best_config",
            "predicted_ns",
            "measured_ns",
            "sram_bytes",
            "bytes_dma",
            "confidence",
        ],
        "properties": {
            "op": {"type": "string"},
            "shapes": {"type": "object"},
            "dtype": {"type": "string"},
            "placement": {"type": "string"},
            "layout": {"type": "string"},
            "best_config": {"type": "object"},
            "predicted_ns": {"type": "number"},
            "measured_ns": {"type": "number"},
            "sram_bytes": {"type": "integer"},
            "bytes_dma": {"type": "number"},
            "confidence": {"type": "string", "enum": ["measured", "model-only"]},
        },
    },
}


def placement_grid() -> list[TensorPlacement]:
    return list(ALL_PLACEMENTS)


REQUIRED_ENTRY_KEYS = (
    "op",
    "shapes",
    "dtype",
    "placement",
    "layout",
    "best_config",
    "predicted_ns",
    "measured_ns",
    "sram_bytes",
    "bytes_dma",
    "confidence",
)


def validate_placement_entry(entry: dict[str, Any]) -> list[str]:
    """Return a list of schema violations (empty means valid)."""
    errors: list[str] = []
    for key in REQUIRED_ENTRY_KEYS:
        if key not in entry:
            errors.append(f"missing key {key!r}")
    for key in ("predicted_ns", "measured_ns", "bytes_dma"):
        if key in entry and not isinstance(entry[key], (int, float)):
            errors.append(f"{key} must be numeric")
    if "sram_bytes" in entry and not isinstance(entry["sram_bytes"], int):
        errors.append("sram_bytes must be an integer")
    if "best_config" in entry and not isinstance(entry["best_config"], dict):
        errors.append("best_config must be an object")
    if "shapes" in entry and not isinstance(entry["shapes"], dict):
        errors.append("shapes must be an object")
    if entry.get("confidence") not in ("measured", "model-only"):
        errors.append("confidence must be 'measured' or 'model-only'")
    return errors


def validate_placement_artifact(entries: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    for i, entry in enumerate(entries):
        errors.extend(f"entry[{i}]: {err}" for err in validate_placement_entry(entry))
    return errors


def placement_sram_bytes(config: Any, problem: dict[str, Any], placements: Any) -> int:
    """Scratchpad footprint after placement-induced residency."""
    from inductortune.accel_spec import SPECS
    from inductortune.cost_model import placement_effects
    from inductortune.legality import working_set_bytes

    work = dict(problem)
    resident = 0
    elem = int(work.get("elem_bytes", 4))
    if isinstance(placements, dict):
        for placement in placements.values():
            bw, _, extra = placement_effects(TensorPlacement.parse(placement), SPECS["cnm_v1"])
            if bw is None:
                resident += int(config.block_m * config.block_k * elem * extra["resident_bytes_factor"])
    work["resident_bytes"] = resident
    return working_set_bytes(config, work)


def placement_dma_bytes(config: Any, problem: dict[str, Any], spec: Any, placements: Any) -> float:
    from inductortune.cost_model import simulate

    return simulate(config, problem, spec, placements=placements).bytes_moved


def tune_for_placements(
    op: str,
    problem: dict[str, Any],
    placements: Any,
    *,
    spec: Any = None,
    top_k: int = 3,
    warmup: int = 1,
    iters: int = 2,
    template: Any = None,
) -> dict[str, Any]:
    """Tune ``problem`` once per placement and return artifact-shaped entries.

    ``placements`` is a sequence of :class:`TensorPlacement` (or parseable
    strings). The placement is applied to operand ``a`` for GEMM/elementwise
    and ``q`` for attention. Each entry validates against
    :data:`PLACEMENT_SCHEMA`.
    """
    from inductortune.accel_spec import SPECS
    from inductortune.env import EXEC_BACKEND
    from inductortune.lowering import AttentionTemplate, ElementwiseTemplate, GemmTemplate
    from inductortune.tuner import TuneOptions, tune_problem

    spec = spec or SPECS["cnm_v1"]
    if template is None:
        template = {
            "gemm": GemmTemplate,
            "attention": AttentionTemplate,
            "elementwise": ElementwiseTemplate,
        }[op]()
        if op == "attention":
            template._causal = False
        if op == "elementwise":
            import torch

            template._chain = lambda ts: torch.nn.functional.gelu(ts[0]) * 2.0 + 1.0

    operand = "q" if op == "attention" else "a"
    entries: list[dict[str, Any]] = []
    for placement in placements:
        pl = TensorPlacement.parse(placement)
        placement_map = {operand: pl}
        result = tune_problem(
            problem,
            spec,
            template,
            options=TuneOptions(top_k=top_k, warmup=warmup, iters=iters, use_cache=False),
            placements=placement_map,
        )
        entries.append(
            {
                "op": op,
                "shapes": {
                    k: problem[k]
                    for k in ("M", "N", "K", "B", "H", "S", "D")
                    if k in problem
                },
                "dtype": problem.get("dtype", "float32"),
                "placement": pl.location.value,
                "layout": pl.layout.value,
                "best_config": result.best_config.to_dict(),
                "predicted_ns": result.predicted_ns,
                "measured_ns": result.measured_ns,
                "sram_bytes": int(placement_sram_bytes(result.best_config, problem, placement_map)),
                "bytes_dma": float(placement_dma_bytes(result.best_config, problem, spec, placement_map)),
                "confidence": "measured" if result.benchmarked > 0 else "model-only",
                "operand": operand,
                "spec_name": spec.name,
                "exec_backend": EXEC_BACKEND,
            }
        )
    return {"op": op, "problem": dict(problem), "entries": entries}


def export_schema_json(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(PLACEMENT_SCHEMA, indent=2) + "\n")
    return p
