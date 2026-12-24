"""Legality rules for the simulated scratchpad/DMA accelerator.

Each rule is an independent predicate returning ``(ok, reason)``. The rules are
applied in a fixed order by :func:`prune`; a config rejected by multiple rules
is attributed to the first one, so the funnel arithmetic is exact:
``total == legal + sum(rejected_by_rule)``.

Formulas are documented in ``docs/legality_rules.md``.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

from inductortune.accel_spec import AcceleratorSpec
from inductortune.search_space import KernelConfig, dtype_bytes

__all__ = [
    "RuleResult",
    "PruneReport",
    "working_set_bytes",
    "tile_row_stride_elems",
    "fits_scratchpad",
    "divisibility",
    "dma_burst_legal",
    "bank_conflict_free",
    "warp_occupancy",
    "grid_bound",
    "register_limit",
    "tile_registers",
    "RULES",
    "GPU_RULES",
    "rules_for",
    "prune",
]

RuleResult = tuple[bool, str]


def _elem_bytes(problem: dict[str, Any]) -> int:
    return int(problem.get("elem_bytes") or dtype_bytes(problem.get("dtype", "float32")))


def _double_buffer(config: KernelConfig) -> int:
    return 2 if config.load_style in ("dma_double_buffered", "streaming") else 1


def tile_row_stride_elems(config: KernelConfig, problem: dict[str, Any]) -> int:
    """Innermost row stride in elements for the config's layout.

    * ``row_major``: ``block_n + row_padding_elems``
    * ``blocked``:   ``block_n`` (no padding)
    * ``col_major``: ``block_m + row_padding_elems``

    ``row_padding_elems`` defaults to 1, which is what real kernels do to break
    power-of-two bank aliasing.
    """
    layout = config.layout
    if layout == "blocked":
        return config.block_n
    if layout == "col_major":
        return config.block_m + config.row_padding_elems
    return config.block_n + config.row_padding_elems


def _operand_bytes(config: KernelConfig, problem: dict[str, Any]) -> tuple[int, int, int]:
    """(A tile, B tile, accumulator) bytes for the config's problem class."""
    elem = _elem_bytes(problem)
    op = problem.get("op", "gemm")
    if op == "attention":
        bm, bn, bk = config.block_m, config.block_n, config.block_k
        q_tile = bm * bk * elem
        k_tile = bn * bk * elem
        v_tile = bn * bk * elem
        scores = bm * bn * elem
        # A "tile" is Q, B "tile" is K+V, accumulator is scores + output.
        return q_tile, k_tile + v_tile, scores + bm * bk * elem
    if op == "elementwise":
        bm = config.block_m
        return bm * elem, bm * elem, bm * elem
    bm, bn, bk = config.block_m, config.block_n, config.block_k
    return bm * bk * elem, bk * bn * elem, bm * bn * elem


def working_set_bytes(config: KernelConfig, problem: dict[str, Any]) -> int:
    """Bytes of scratchpad a single thread block needs.

    ``(A_tile + B_tile + accumulator) * double_buffer_factor`` plus any
    operands pinned in the scratchpad by placement. This is the number the
    cache-less memory budget rule compares against ``sram_bytes_per_core``.
    """
    a, b, acc = _operand_bytes(config, problem)
    total = (a + b + acc) * _double_buffer(config)
    total += int(problem.get("resident_bytes", 0))
    return total


def fits_scratchpad(config: KernelConfig, spec: AcceleratorSpec, problem: dict[str, Any]) -> RuleResult:
    """Rule 1: the block's working set must fit the per-core scratchpad."""
    used = working_set_bytes(config, problem)
    budget = config.buffer_budget_bytes or spec.sram_bytes_per_core
    if used <= budget:
        return True, ""
    return False, f"working set {used} B > scratchpad {budget} B"


def divisibility(config: KernelConfig, spec: AcceleratorSpec, problem: dict[str, Any]) -> RuleResult:
    """Rule 2: tile extents are vector-width multiples and the K loop is legal."""
    vw = spec.vector_width  # vector width in BYTES
    elem = _elem_bytes(problem)
    op = problem.get("op", "gemm")
    dims = ("block_m",) if op == "elementwise" else ("block_m", "block_n", "block_k")
    for name in dims:
        value = getattr(config, name)
        if value <= 0:
            return False, f"{name} must be positive (got {value})"
        if (value * elem) % vw != 0:
            return False, (
                f"{name}={value} elements ({value * elem} B) is not a multiple of "
                f"vector_width={vw} B"
            )
    if op == "elementwise":
        if config.num_warps not in (1, 2, 4, 8, 16, 32):
            return False, f"num_warps={config.num_warps} unsupported"
        return True, ""
    k = int(
        problem.get("D", 0)
        if problem.get("op") == "attention"
        else problem.get("K", problem.get("numel", 0))
    )
    if k > 0 and config.block_k > k:
        return False, f"block_k={config.block_k} exceeds the reduction extent {k}"
    if problem.get("op", "gemm") == "gemm":
        n = int(problem.get("N", 0))
        if n > 0 and config.block_n > n:
            return False, f"block_n={config.block_n} exceeds N={n}"
        m = int(problem.get("M", 0))
        if m > 0 and config.block_m > m and m >= spec.vector_width:
            return False, f"block_m={config.block_m} exceeds M={m}"
    if config.num_warps not in (1, 2, 4, 8, 16, 32):
        return False, f"num_warps={config.num_warps} unsupported"
    if config.num_stages < 1:
        return False, f"num_stages={config.num_stages} must be >= 1"
    return True, ""


def dma_burst_legal(config: KernelConfig, spec: AcceleratorSpec, problem: dict[str, Any]) -> RuleResult:
    """Rule 3: each contiguous DMA burst must be at least ``min_dma_burst_bytes``."""
    elem = _elem_bytes(problem)
    op = problem.get("op", "gemm")
    if op == "elementwise":
        tile_elems = config.block_m
        extent = int(problem.get("numel", config.block_m))
    elif op == "attention":
        tile_elems = max(config.block_m, config.block_n)
        extent = max(int(problem.get("S", 1)), int(problem.get("D", 1)))
    else:
        tile_elems = max(config.block_k, config.block_n)
        extent = max(int(problem.get("K", 1)), int(problem.get("N", 1)))
    burst = min(tile_elems, extent) * elem
    # If the problem's contiguous extent is itself below the minimum burst,
    # no configuration could ever satisfy the hardware's preferred burst size;
    # the config is legal but will simply under-utilise the DMA engine.
    floor = extent * elem
    if burst >= spec.min_dma_burst_bytes or floor < spec.min_dma_burst_bytes:
        return True, ""
    return False, f"burst {burst} B < min burst {spec.min_dma_burst_bytes} B"


def bank_conflict_free(config: KernelConfig, spec: AcceleratorSpec, problem: dict[str, Any]) -> RuleResult:
    """Rule 4: tile row stride must not alias one SRAM bank for every row."""
    elem = _elem_bytes(problem)
    stride_elems = tile_row_stride_elems(config, problem)
    bank_stride = spec.num_sram_banks * elem
    stride_bytes = stride_elems * elem
    if stride_bytes % bank_stride == 0:
        return False, (
            f"row stride {stride_bytes} B aliases {spec.num_sram_banks} banks "
            f"(stride is a multiple of {bank_stride} B)"
        )
    return True, ""


def warp_occupancy(config: KernelConfig, spec: AcceleratorSpec, problem: dict[str, Any]) -> RuleResult:
    """Rule 5: warps are neither starved nor oversubscribed, and stages fit SRAM."""
    threads = config.num_warps * 32
    if problem.get("op", "gemm") == "elementwise":
        elems_per_thread = config.block_m / threads
    else:
        elems_per_thread = (config.block_m * config.block_n) / threads
    if elems_per_thread < 0.5:
        return False, f"{elems_per_thread:.2f} elements/thread starves the warp grid"
    if elems_per_thread > 256:
        return False, f"{elems_per_thread:.2f} elements/thread exceeds register budget"

    a, b, acc = _operand_bytes(config, problem)
    budget = config.buffer_budget_bytes or spec.sram_bytes_per_core
    stage_bytes = (a + b) // max(1, _double_buffer(config))
    # Pipeline stages must coexist alongside the accumulator and residents.
    required = acc + stage_bytes * config.num_stages + int(problem.get("resident_bytes", 0))
    if required > budget:
        return False, f"{config.num_stages}-stage pipeline needs {required} B > {budget} B"
    return True, ""


def grid_bound(config: KernelConfig, spec: AcceleratorSpec, problem: dict[str, Any]) -> RuleResult:
    """Rule 6: the launch grid must not exceed the runtime's block limit."""
    grid = grid_blocks(config, problem)
    if grid <= spec.max_grid_blocks:
        return True, ""
    return False, f"grid {grid} > max {spec.max_grid_blocks}"


def grid_blocks(config: KernelConfig, problem: dict[str, Any]) -> int:
    op = problem.get("op", "gemm")
    if op == "attention":
        b = int(problem.get("B", 1))
        h = int(problem.get("H", 1))
        s = int(problem.get("S", 1))
        return b * h * math.ceil(s / max(1, config.block_m))
    numel = int(problem.get("numel", problem.get("M", 1) * problem.get("N", 1)))
    if op == "elementwise":
        return math.ceil(numel / max(1, config.block_m))
    m = int(problem.get("M", 1))
    n = int(problem.get("N", 1))
    batch = max(1, int(problem.get("batch", 1)))
    return batch * math.ceil(m / max(1, config.block_m)) * math.ceil(n / max(1, config.block_n))


#: An NVIDIA GPU has 255 registers per thread; addresses, masks and indices need some of
#: them. The limit was chosen from the A40 sweep in ``results/gpu/cost_model_measurements.json``:
#: the 83 kernels that need 208 or more were 2.2 to 16 times slower than the best one, most
#: likely because registers spill to memory; with 112 to 192 the worst was 2.25 times slower.
MAX_TILE_REGISTERS = 200


def tile_registers(config: KernelConfig, problem: dict[str, Any]) -> float:
    """32-bit registers per thread that hold the tiles of one loop step."""
    bm, bn, bk = config.block_m, config.block_n, config.block_k
    words = _elem_bytes(problem) / 4
    if problem.get("op", "gemm") == "attention":
        d = int(problem["D"])
        # Q, K and V tiles; fp32 output accumulator and scores.
        total = (bm + 2 * bn) * d * words + bm * d + bm * bn
    else:
        total = (bm + bn) * bk * words + bm * bn
    return total / (32 * config.num_warps)


def register_limit(config: KernelConfig, spec: AcceleratorSpec, problem: dict[str, Any]) -> RuleResult:
    """GPU only: the tiles of one loop step must fit in registers."""
    if problem.get("op", "gemm") == "elementwise":
        return True, ""
    need = tile_registers(config, problem)
    if need <= MAX_TILE_REGISTERS:
        return True, ""
    return False, f"tiles need {need:.0f} registers per thread > {MAX_TILE_REGISTERS}"


RULES: OrderedDict[str, Callable[[KernelConfig, AcceleratorSpec, dict], RuleResult]] = OrderedDict(
    (
        ("fits_scratchpad", fits_scratchpad),
        ("divisibility", divisibility),
        ("dma_burst_legal", dma_burst_legal),
        ("bank_conflict_free", bank_conflict_free),
        ("warp_occupancy", warp_occupancy),
        ("grid_bound", grid_bound),
    )
)


GPU_RULES: OrderedDict[str, Callable[[KernelConfig, AcceleratorSpec, dict], RuleResult]] = OrderedDict(
    (("divisibility", divisibility), ("register_limit", register_limit), ("grid_bound", grid_bound))
)


def rules_for(spec: AcceleratorSpec):
    """The scratchpad, burst and bank rules only describe the simulated accelerator."""
    return RULES if spec.scratchpad else GPU_RULES


@dataclass
class PruneReport:
    """Exact accounting of why candidates were eliminated."""

    total: int
    legal: int
    rejected_by_rule: dict[str, int] = field(default_factory=dict)
    examples: dict[str, str] = field(default_factory=dict)
    per_rule_failures: dict[str, int] = field(default_factory=dict)

    @property
    def eliminated(self) -> int:
        return self.total - self.legal

    @property
    def eliminated_fraction(self) -> float:
        return self.eliminated / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "legal": self.legal,
            "eliminated": self.eliminated,
            "eliminated_fraction": round(self.eliminated_fraction, 6),
            "rejected_by_rule": dict(self.rejected_by_rule),
            "per_rule_failures": dict(self.per_rule_failures),
            "examples": dict(self.examples),
        }

    def funnel_line(self) -> str:
        rejects = ", ".join(f"{k}={v:,}" for k, v in self.rejected_by_rule.items() if v)
        pct = 100.0 * self.eliminated_fraction
        return (
            f"{self.total:,} candidates -> {self.legal:,} legal "
            f"({pct:.1f}% eliminated); rejected: {rejects or 'none'}"
        )


def prune(
    configs: list[KernelConfig],
    spec: AcceleratorSpec,
    problem: dict[str, Any],
) -> tuple[list[KernelConfig], PruneReport]:
    """Apply every legality rule in order and return survivors + accounting."""
    rules = rules_for(spec)
    report = PruneReport(total=len(configs), legal=0)
    report.rejected_by_rule = {name: 0 for name in rules}
    report.per_rule_failures = {name: 0 for name in rules}
    survivors: list[KernelConfig] = []
    for cfg in configs:
        rejected = False
        for name, rule in rules.items():
            ok, reason = rule(cfg, spec, problem)
            if not ok:
                report.per_rule_failures[name] += 1
            if not ok and not rejected:
                rejected = True
                report.rejected_by_rule[name] += 1
                report.examples.setdefault(name, f"{cfg.describe()}: {reason}")
        if not rejected:
            survivors.append(cfg)
    report.legal = len(survivors)
    return survivors, report
