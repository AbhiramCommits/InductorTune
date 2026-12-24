"""Tunable kernel configuration space.

A :class:`KernelConfig` is the unit of tuning. The search-space builders
enumerate a few thousand candidates per problem shape; the legality rules in
:mod:`inductortune.legality` then reject the ones the simulated accelerator
cannot execute (chiefly scratchpad overflows) before anything is benchmarked.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from itertools import product
from typing import Any

from inductortune.accel_spec import AcceleratorSpec

__all__ = [
    "KernelConfig",
    "gemm_space",
    "attention_space",
    "elementwise_space",
    "config_from_dict",
    "DTYPE_BYTES",
]

DTYPE_BYTES: dict[str, int] = {
    "torch.float32": 4,
    "torch.float16": 2,
    "torch.bfloat16": 2,
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
}

GRID_MAPPINGS = ("row_major", "col_major", "swizzle_grouped")
LOAD_STYLES = ("dma_bulk", "dma_double_buffered", "streaming")


def dtype_bytes(dtype: Any) -> int:
    if isinstance(dtype, int):
        return dtype
    name = str(dtype)
    if name in DTYPE_BYTES:
        return DTYPE_BYTES[name]
    raise ValueError(f"unsupported dtype {dtype!r}")


@dataclass(frozen=True)
class KernelConfig:
    """One tile/launch configuration for a Triton kernel template.

    ``buffer_budget_bytes`` overrides the spec's per-core SRAM budget when
    non-zero (used by legality tests and by placement-aware tuning, where an
    operand may already occupy part of the scratchpad).
    """

    block_m: int
    block_n: int
    block_k: int
    group_m: int = 8
    num_warps: int = 4
    num_stages: int = 2
    grid_mapping: str = "row_major"
    load_style: str = "dma_double_buffered"
    buffer_budget_bytes: int = 0
    layout: str = "row_major"
    row_padding_elems: int = 1
    extra: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    # ------------------------------------------------------------------ misc
    @property
    def tile_bytes(self) -> int:
        """Output tile footprint in bytes (fp32 assumption replaced by helper)."""
        return self.block_m * self.block_n * 4

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not data["extra"]:
            data.pop("extra")
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KernelConfig:
        known = {f for f in cls.__dataclass_fields__}
        payload = {k: v for k, v in data.items() if k in known}
        extra = payload.pop("extra", {})
        cfg = cls(**payload)
        if extra:
            object.__setattr__(cfg, "extra", extra)
        return cfg

    @property
    def key(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()[:16]

    @property
    def measurement_key(self) -> tuple[int, int, int, int]:
        """Configs with the same key execute identical work on the CPU path.

        The CPU reference kernel is sensitive to tile shape and thread count;
        pipeline depth, grid mapping and load style only change the simulated
        accelerator's cost. Benchmarking one representative per executable
        tile avoids spending the top-K budget on duplicate kernels.
        """
        return (self.block_m, self.block_n, self.block_k, self.num_warps)

    def execution_key(self, op: str, on_gpu: bool) -> tuple[Any, ...]:
        """Configs with the same key launch the same kernel for ``op``.

        ``load_style`` only exists in the simulated accelerator, so it never
        changes what runs. The Triton GEMM does use the grid mapping, grouping
        and pipeline depth, which the CPU reference ignores.
        """
        if not on_gpu:
            return self.measurement_key
        if op == "elementwise":
            return (self.block_m, self.num_warps)
        if op == "attention":
            return (self.block_m, self.block_n, self.num_warps, self.num_stages)
        group = self.group_m if self.grid_mapping == "swizzle_grouped" else 0
        return (
            self.block_m, self.block_n, self.block_k, self.num_warps, self.num_stages,
            self.grid_mapping, group,
        )

    def describe(self) -> str:
        return (
            f"{self.block_m}x{self.block_n}x{self.block_k} g{self.group_m} "
            f"w{self.num_warps} s{self.num_stages} {self.grid_mapping}/{self.load_style}"
        )

    def copy_with(self, **kwargs: Any) -> KernelConfig:
        data = self.to_dict()
        data.update(kwargs)
        return KernelConfig.from_dict(data)


def config_from_dict(data: dict[str, Any]) -> KernelConfig:
    return KernelConfig.from_dict(data)


# --------------------------------------------------------------------------
# Search-space enumeration
# --------------------------------------------------------------------------

_GEMM_TILES: tuple[tuple[int, int], ...] = (
    (16, 32),
    (32, 32),
    (32, 64),
    (32, 128),
    (64, 32),
    (64, 64),
    (64, 128),
    (128, 64),
    (128, 128),
    (128, 256),
    (256, 128),
    (256, 256),
)
_GEMM_BLOCK_K = (16, 32, 64, 128)
_GROUP_M = (1, 8)
_WARPS = (4, 8)
_STAGES = (2, 3)


def gemm_space(
    spec: AcceleratorSpec,
    M: int,
    N: int,
    K: int,
    dtype: Any = "float32",
    *,
    max_candidates: int | None = None,
) -> list[KernelConfig]:
    """Enumerate the GEMM config space for an ``M x N x K`` problem.

    Every combination of tile shape, K tile, grouping, warps, pipeline depth,
    grid mapping and load style is generated (3,456 candidates by default).
    """
    del K  # the space is shape-independent; feasibility is checked by legality
    del spec
    out: list[KernelConfig] = []
    for (bm, bn), bk, gm, warps, stages, mapping, load in product(
        _GEMM_TILES, _GEMM_BLOCK_K, _GROUP_M, _WARPS, _STAGES, GRID_MAPPINGS, LOAD_STYLES
    ):
        out.append(
            KernelConfig(
                block_m=bm,
                block_n=bn,
                block_k=bk,
                group_m=gm,
                num_warps=warps,
                num_stages=stages,
                grid_mapping=mapping,
                load_style=load,
                layout="row_major",
            )
        )
        if max_candidates is not None and len(out) >= max_candidates:
            return out
    return out


_ATTN_TILES = ((16, 32), (16, 64), (32, 32), (32, 64), (64, 64), (64, 128), (128, 64), (128, 128))
_ATTN_BLOCK_K = (32, 64)


def attention_space(
    spec: AcceleratorSpec,
    B: int,
    H: int,
    S: int,
    D: int,
    dtype: Any = "float32",
    *,
    max_candidates: int | None = None,
) -> list[KernelConfig]:
    """Enumerate flash-attention style ``(query block, kv block)`` configs."""
    del spec, B, H, S, D
    out: list[KernelConfig] = []
    for (bm, bn), bk, gm, warps, stages, mapping, load in product(
        _ATTN_TILES, _ATTN_BLOCK_K, _GROUP_M, _WARPS, _STAGES, GRID_MAPPINGS, LOAD_STYLES
    ):
        out.append(
            KernelConfig(
                block_m=bm,
                block_n=bn,
                block_k=bk,
                group_m=gm,
                num_warps=warps,
                num_stages=stages,
                grid_mapping=mapping,
                load_style=load,
                layout="row_major",
            )
        )
        if max_candidates is not None and len(out) >= max_candidates:
            return out
    return out


_EW_BLOCKS = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def elementwise_space(
    spec: AcceleratorSpec,
    numel: int,
    dtype: Any = "float32",
    *,
    max_candidates: int | None = None,
) -> list[KernelConfig]:
    """Enumerate chunk sizes for a fused pointwise chain.

    ``block_m`` is the number of elements handled per program; ``block_n=1``
    and ``block_k=1`` keep the same dataclass usable across templates.
    """
    del spec, numel
    out: list[KernelConfig] = []
    for bm, warps, mapping, load in product(_EW_BLOCKS, (2, 4), GRID_MAPPINGS, LOAD_STYLES):
        out.append(
            KernelConfig(
                block_m=bm,
                block_n=1,
                block_k=1,
                group_m=1,
                num_warps=warps,
                num_stages=1,
                grid_mapping=mapping,
                load_style=load,
                layout="row_major",
            )
        )
        if max_candidates is not None and len(out) >= max_candidates:
            return out
    return out
