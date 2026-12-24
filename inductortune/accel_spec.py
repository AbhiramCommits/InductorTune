"""Accelerator specification for the simulated compute-near-memory part.

The default spec, ``cnm_v1``, models a cache-less, DMA-driven accelerator:
16 SM-like cores each with a 256 KiB software-managed scratchpad (SRAM), a
512 GB/s DMA engine, a 1024 GB/s HBM link, and 64 TFLOP/s of peak fp32.
Every tile an op touches must be explicitly DMA'd into a scratchpad; there are
no caches to hide traffic. That makes scratchpad footprint and DMA burst
legality first-class tuning constraints.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

SPEC_DIR = Path(__file__).resolve().parent.parent / "specs"
DEFAULT_SPEC_FILE = SPEC_DIR / "cnm_v1.json"


def _spec_dir() -> Path:
    override = os.environ.get("INDUCTORTUNE_SPEC_DIR")
    return Path(override) if override else SPEC_DIR


@dataclass
class AcceleratorSpec:
    """Parameters of a cache-less, DMA-driven accelerator."""

    name: str = "cnm_v1"
    num_cores: int = 16
    sram_bytes_per_core: int = 256 * 1024
    dma_bandwidth_gbps: float = 512.0
    hbm_bandwidth_gbps: float = 1024.0
    peak_flops_tflops: float = 64.0
    dma_latency_ns: float = 600.0
    launch_overhead_ns: float = 2500.0
    vector_width: int = 64
    min_dma_burst_bytes: int = 512
    num_sram_banks: int = 8
    #: Maximum number of thread blocks the runtime accepts per launch.
    max_grid_blocks: int = 1_048_576
    #: True for the imaginary accelerator. A GPU has caches and registers instead, and
    #: Triton itself reports a kernel that needs too much shared memory.
    scratchpad: bool = True
    #: free-form provenance / notes preserved across round trips
    extra: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AcceleratorSpec:
        known = {f.name for f in fields(cls)}
        payload = {k: v for k, v in data.items() if k in known}
        unknown = {k: v for k, v in data.items() if k not in known}
        spec = cls(**payload)
        if unknown:
            spec.extra.update(unknown)
        return spec

    @classmethod
    def from_json(cls, path: str | Path) -> AcceleratorSpec:
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_yaml(cls, path: str | Path) -> AcceleratorSpec:
        """Load a spec from YAML.

        PyYAML is not a project dependency; a minimal flat ``key: value``
        parser is used so spec files stay dependency-free.
        """
        text = Path(path).read_text()
        data: dict[str, Any] = {}
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            key, value = key.strip(), value.strip()
            if value == "":
                continue
            if (value.startswith('"') and value.endswith('"')) or (
                value.startswith("'") and value.endswith("'")
            ):
                data[key] = value[1:-1]
                continue
            try:
                data[key] = int(value)
            except ValueError:
                try:
                    data[key] = float(value)
                except ValueError:
                    data[key] = value
        return cls.from_dict(data)

    @classmethod
    def from_file(cls, path: str | Path) -> AcceleratorSpec:
        p = Path(path)
        if p.suffix in (".yaml", ".yml"):
            return cls.from_yaml(p)
        return cls.from_json(p)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return p

    # -------------------------------------------------------------- helpers
    @property
    def dma_bytes_per_ns(self) -> float:
        """Peak DMA throughput in bytes per nanosecond."""
        return self.dma_bandwidth_gbps  # 1 GB/s == 1 byte/ns

    @property
    def hbm_bytes_per_ns(self) -> float:
        return self.hbm_bandwidth_gbps

    @property
    def peak_flops_per_ns(self) -> float:
        return self.peak_flops_tflops * 1e12 / 1e9  # TFLOP/s -> FLOP/ns

    @property
    def machine_balance(self) -> float:
        """FLOP/byte break-even point of the roofline model (DMA-fed)."""
        return self.peak_flops_per_ns / self.dma_bytes_per_ns

    def describe(self) -> str:
        return (
            f"{self.name}: {self.num_cores} cores x {self.sram_bytes_per_core // 1024} KiB SRAM, "
            f"{self.hbm_bandwidth_gbps:g} GB/s HBM, {self.dma_bandwidth_gbps:g} GB/s DMA, "
            f"{self.peak_flops_tflops:g} TFLOP/s peak"
        )


def load_spec(name: str = "cnm_v1") -> AcceleratorSpec:
    """Load a registered spec by name (``cnm_v1`` unless overridden on disk)."""
    path = _spec_dir() / f"{name}.json"
    if path.exists():
        spec = AcceleratorSpec.from_json(path)
        if spec.name != name:
            spec.name = name
        return spec
    return AcceleratorSpec(name=name)


SPECS: dict[str, AcceleratorSpec] = {"cnm_v1": load_spec("cnm_v1"), "a40": load_spec("a40")}


def default_spec() -> AcceleratorSpec:
    """The GPU's description where Triton kernels run, else the simulated accelerator."""
    from inductortune.env import CUDA_TRITON

    return SPECS["a40" if CUDA_TRITON else "cnm_v1"]


def register_spec(spec: AcceleratorSpec) -> AcceleratorSpec:
    SPECS[spec.name] = spec
    return spec


__all__ = ["AcceleratorSpec", "SPECS", "default_spec", "load_spec", "register_spec", "DEFAULT_SPEC_FILE"]
