"""Calibrated analytic cost model for the cache-less accelerator.

The model composes a roofline compute term, an explicit DMA term (no caches:
every tile is moved), a per-transfer latency term and a kernel-launch term,
then overlaps them according to ``load_style``. Four learnable coefficients
(``theta``) scale compute efficiency, DMA efficiency, latency and launch cost;
they are fitted to real measured times with ``scipy.optimize.least_squares`` on
log-ratio residuals. See ``docs/cost_model.md`` for the equations.

All times are nanoseconds. The simulator never invents a measurement: it
produces a *prediction* and every artifact records whether that prediction was
compared against a real measurement on the host.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from inductortune.accel_spec import AcceleratorSpec
from inductortune.env import CUDA_TRITON
from inductortune.legality import working_set_bytes
from inductortune.placement import PlacementLocation, TensorPlacement
from inductortune.search_space import KernelConfig, dtype_bytes
from inductortune.sim_core import sim_backend, simulate_tile_loop

__all__ = [
    "Theta",
    "CostBreakdown",
    "CalibrationSample",
    "CalibrationResult",
    "simulate",
    "calibrate",
    "load_theta",
    "save_theta",
    "default_theta_path",
    "placement_effects",
    "top1_hit_rate",
]

CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "calibration"
DEFAULT_THETA_PATH = CALIBRATION_DIR / "theta.json"


def default_theta_path() -> Path:
    override = os.environ.get("INDUCTORTUNE_THETA")
    if override:
        return Path(override)
    # CPU timings say nothing about a GPU, so each target has its own fit.
    return CALIBRATION_DIR / "theta_cuda.json" if CUDA_TRITON else DEFAULT_THETA_PATH


@dataclass
class Theta:
    """Learnable efficiency coefficients of the cost model."""

    compute_eff: float = 1.0
    dma_eff: float = 1.0
    latency_scale: float = 1.0
    launch_scale: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def scaled(self, **kwargs: float) -> Theta:
        data = asdict(self)
        data.pop("metadata")
        data.update({k: v for k, v in kwargs.items() if k in data})
        return Theta(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Theta:
        extra = dict(data.get("metadata", {}))
        return cls(
            compute_eff=float(data.get("compute_eff", 1.0)),
            dma_eff=float(data.get("dma_eff", 1.0)),
            latency_scale=float(data.get("latency_scale", 1.0)),
            launch_scale=float(data.get("launch_scale", 1.0)),
            metadata=extra,
        )


def load_theta(path: str | Path | None = None) -> Theta:
    p = Path(path) if path else default_theta_path()
    if p.exists():
        try:
            return Theta.from_dict(json.loads(p.read_text()))
        except Exception:
            pass
    return Theta()


def save_theta(theta: Theta, path: str | Path | None = None) -> Path:
    p = Path(path) if path else default_theta_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(theta.to_dict(), indent=2) + "\n")
    return p


@dataclass
class CostBreakdown:
    """Predicted cost of one config on one problem."""

    compute_ns: float
    dma_ns: float
    latency_ns: float
    launch_ns: float
    total_ns: float
    raw_total_ns: float
    bytes_moved: float
    flops: float
    arithmetic_intensity: float
    roofline_bound: str
    sram_bytes_used: int
    occupancy: float
    grid_blocks: int
    transfers: float
    transfer_latency_ns: float
    fill_ns: float
    sim_backend: str
    theta: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in (
            "compute_ns",
            "dma_ns",
            "latency_ns",
            "launch_ns",
            "total_ns",
            "raw_total_ns",
        ):
            data[key] = round(float(data[key]), 4)
        data["bytes_moved"] = int(round(self.bytes_moved))
        data["flops"] = int(round(self.flops))
        data["arithmetic_intensity"] = round(float(self.arithmetic_intensity), 6)
        data["occupancy"] = round(float(self.occupancy), 6)
        return data


# --------------------------------------------------------------------------
# Placement effects
# --------------------------------------------------------------------------


def placement_effects(
    placement: TensorPlacement | None, spec: AcceleratorSpec
) -> tuple[float | None, float, dict[str, float]]:
    """Return ``(dma_bytes_per_ns, latency_factor, extra)`` for a placement.

    ``None`` as the first element means the operand is resident in SRAM and
    generates no DMA traffic.
    """
    placement = placement or TensorPlacement()
    loc = placement.location
    extra: dict[str, float] = {"resident_bytes_factor": 0.0}
    if loc is PlacementLocation.ON_CHIP_SRAM:
        extra["resident_bytes_factor"] = 1.0
        return None, 0.0, extra
    if loc is PlacementLocation.NEAR_MEMORY_BANK:
        # A near-memory bank sits between SRAM and HBM: at most twice the DMA
        # rate and 0.6x the latency of a full HBM round trip.
        bw = min(spec.hbm_bytes_per_ns, 2.0 * spec.dma_bytes_per_ns)
        return bw, 0.6, extra
    return spec.dma_bytes_per_ns, 1.0, extra


def _placement_of(placements: Any, key: str) -> TensorPlacement | None:
    if placements is None:
        return None
    if isinstance(placements, TensorPlacement):
        return placements
    if isinstance(placements, str):
        return TensorPlacement(location=placements)
    if isinstance(placements, dict):
        value = placements.get(key)
        if value is None and len(placements) == 1:
            value = next(iter(placements.values()))
        return TensorPlacement.parse(value) if value is not None else None
    if isinstance(placements, (list, tuple)) and placements:
        return TensorPlacement.parse(placements[0])
    return None


def _weighted_dma(
    byte_chunks: Sequence[tuple[float, float | None]], default_bw: float
) -> tuple[float, int]:
    """Total DMA time and bytes for ``(bytes, bw)`` chunks; ``bw=None`` is free."""
    total_ns = 0.0
    total_bytes = 0.0
    for nbytes, bw in byte_chunks:
        if nbytes <= 0:
            continue
        if bw is not None:
            total_bytes += nbytes
            total_ns += nbytes / bw
    return total_ns, int(round(total_bytes))


def _compose_total(
    compute_ns: float,
    dma_ns: float,
    latency_ns: float,
    launch_ns: float,
    fill_ns: float,
    load_style: str,
) -> float:
    if load_style == "streaming":
        return compute_ns + dma_ns + latency_ns + fill_ns + launch_ns
    if load_style == "dma_bulk":
        return max(compute_ns, dma_ns) + latency_ns + fill_ns + launch_ns
    # double buffered: DMA overlaps compute; half of the exposed latency stays.
    return max(compute_ns, dma_ns) + 0.5 * latency_ns + fill_ns + launch_ns


def _effective(
    problem: dict[str, Any],
    config: KernelConfig,
    spec: AcceleratorSpec,
    placements: Any,
) -> dict[str, Any]:
    elem = int(problem.get("elem_bytes") or dtype_bytes(problem.get("dtype", "float32")))
    op = problem.get("op", "gemm")
    bm, bn, bk = config.block_m, config.block_n, config.block_k
    cores = max(1, spec.num_cores)

    a_pl = _placement_of(placements, "a")
    b_pl = _placement_of(placements, "b")
    a_bw, a_lat, a_extra = placement_effects(a_pl, spec)
    b_bw, b_lat, b_extra = placement_effects(b_pl, spec)
    # Resident operands occupy scratchpad: reserve one tile per resident operand.
    resident = 0
    if a_bw is None:
        resident += int(bm * bk * elem * a_extra["resident_bytes_factor"])
    if b_bw is None:
        resident += int(bk * bn * elem * b_extra["resident_bytes_factor"])
    if "resident_bytes" in problem:
        resident = max(resident, int(problem["resident_bytes"]))

    transfers_per_step = {"dma_bulk": 1, "dma_double_buffered": 2, "streaming": 2}[
        config.load_style
    ]
    lat_factor = max(a_lat, b_lat, 0.0) if (a_bw is not None or b_bw is not None) else 0.0

    if op == "gemm":
        m, n, k = int(problem["M"]), int(problem["N"]), int(problem["K"])
        batch = max(1, int(problem.get("batch", 1)))
        gm = math.ceil(m / bm)
        gn = math.ceil(n / bn)
        grid = gm * gn * batch
        k_steps = max(1, math.ceil(k / bk))
        flops_step = 2.0 * bm * bn * bk
        a_bytes_step = bm * bk * elem
        b_bytes_step = bk * bn * elem
        a_total = grid * k_steps * a_bytes_step
        b_total = grid * k_steps * b_bytes_step
        out_total = grid * bm * bn * elem
        dma_ns_a, bytes_a = _weighted_dma([(a_total, a_bw)], spec.dma_bytes_per_ns)
        dma_ns_b, bytes_b = _weighted_dma([(b_total, b_bw)], spec.dma_bytes_per_ns)
        # Writeback always goes through the DMA engine to HBM.
        dma_ns_out = out_total / spec.dma_bytes_per_ns
        flops_padded = grid * k_steps * flops_step
        bytes_step = (a_bytes_step + b_bytes_step)
        flops_step_model = flops_step
        steps = k_steps
        out_transfers = grid
        steps_per_block = k_steps
    elif op == "attention":
        b, h, s, d = (
            int(problem["B"]),
            int(problem["H"]),
            int(problem["S"]),
            int(problem["D"]),
        )
        q_blocks = max(1, math.ceil(s / bm))
        kv_steps = max(1, math.ceil(int(problem.get("S_KV", s)) / bn))
        grid = b * h * q_blocks
        flops_step = 4.0 * bm * bn * d
        a_bytes_step = bm * bk * elem  # Q tile (D tiled at bk)
        b_bytes_step = 2 * bn * bk * elem  # K and V tiles
        q_total = grid * bm * d * elem
        kv_total = grid * kv_steps * (2 * bn * d * elem)
        out_total = grid * bm * d * elem
        dma_ns_a, bytes_a = _weighted_dma([(q_total, a_bw)], spec.dma_bytes_per_ns)
        dma_ns_b, bytes_b = _weighted_dma([(kv_total, b_bw)], spec.dma_bytes_per_ns)
        dma_ns_out = out_total / spec.dma_bytes_per_ns
        flops_padded = grid * kv_steps * flops_step
        bytes_step = a_bytes_step + b_bytes_step
        flops_step_model = flops_step
        steps = kv_steps
        out_transfers = grid
        steps_per_block = kv_steps
    elif op == "elementwise":
        numel = int(problem["numel"])
        n_inputs = int(problem.get("n_inputs", 1))
        n_ops = float(problem.get("n_ops", 4.0))
        grid = max(1, math.ceil(numel / bm))
        a_bytes_step = bm * elem * n_inputs
        b_bytes_step = 0
        out_total = numel * elem
        a_total = numel * elem * n_inputs
        dma_total_ns_a = 0.0 if a_bw is None else a_total / a_bw
        bytes_a = 0 if a_bw is None else int(round(a_total))
        dma_ns_a = dma_total_ns_a
        dma_ns_b = 0.0
        bytes_b = 0
        dma_ns_out = out_total / spec.dma_bytes_per_ns
        flops_padded = numel * n_ops
        flops_step_model = bm * n_ops
        bytes_step = a_bytes_step
        steps = 1
        out_transfers = grid
        steps_per_block = 1
    else:  # pragma: no cover - defensive
        raise ValueError(f"unsupported op {op!r}")

    dma_total_ns = dma_ns_a + dma_ns_b + dma_ns_out
    bytes_moved = bytes_a + bytes_b + out_total
    return {
        "grid": grid,
        "steps": steps,
        "steps_per_block": steps_per_block,
        "flops_step": flops_step_model,
        "bytes_step": bytes_step,
        "dma_ns": dma_total_ns,
        "bytes_moved": bytes_moved,
        "flops_padded": flops_padded,
        "transfers_per_step": transfers_per_step,
        "lat_factor": lat_factor,
        "resident_bytes": resident,
        "out_transfers": out_transfers,
        "cores": cores,
    }


def simulate(
    config: KernelConfig,
    problem: dict[str, Any],
    spec: AcceleratorSpec,
    theta: Theta | None = None,
    placements: Any = None,
) -> CostBreakdown:
    """Predict the cost of ``config`` on ``problem``.

    ``placements`` may be a single :class:`TensorPlacement` or a mapping from
    operand (``"a"``, ``"b"``) to a placement.
    """
    theta = theta or load_theta()
    problem = dict(problem)
    eff = _effective(problem, config, spec, placements)
    problem_with_resident = dict(problem)
    problem_with_resident["resident_bytes"] = eff["resident_bytes"]

    blocks = max(1, int(eff["grid"]))
    steps = max(1, int(eff["steps_per_block"]))
    peak_flops = spec.peak_flops_per_ns * max(theta.compute_eff, 1e-9)
    # Use an aggregate DMA rate; per-operand bandwidths are already folded into
    # dma_ns, so the tile loop's DMA time is cosmetic and replaced below.
    dma_rate = spec.dma_bytes_per_ns * max(theta.dma_eff, 1e-9)

    loop = simulate_tile_loop(
        blocks=blocks,
        steps=steps,
        flops_per_step=eff["flops_step"],
        bytes_per_step=eff["bytes_step"],
        peak_flops_per_ns=peak_flops,
        dma_bytes_per_ns=dma_rate,
        latency_ns=spec.dma_latency_ns * max(theta.latency_scale, 1e-9),
        transfers_per_step=eff["transfers_per_step"],
        overlap_factor=1.0,
    )
    compute_ns = loop[0]
    if config.load_style == "dma_double_buffered":
        # Software pipelining hides steady-state latency; only the pipeline
        # fill per block and the final writeback are exposed.
        exposed = float(blocks * config.num_stages + eff["out_transfers"])
        fill_ns = config.num_stages * spec.dma_latency_ns * 0.25 * eff["lat_factor"]
    elif config.load_style == "dma_bulk":
        exposed = float(blocks * steps + eff["out_transfers"])
        fill_ns = 0.0
    else:  # streaming: every DMA request waits
        exposed = float(blocks * steps * eff["transfers_per_step"] + eff["out_transfers"])
        fill_ns = 0.0
    transfers = exposed
    # Per-core serialization of exposed transfer latency.
    latency_ns = exposed * spec.dma_latency_ns * theta.latency_scale / min(eff["cores"], blocks)
    latency_ns *= eff["lat_factor"] * (4.0 / max(1, config.num_warps)) ** 0.5
    # DMA issue overhead: every request costs a fixed handful of ns on top of
    # bandwidth; this is what makes finer K tiling (more requests) measurable.
    issue_ns = 30.0 * blocks * steps * eff["transfers_per_step"]
    latency_ns += issue_ns
    dma_ns = eff["dma_ns"] / max(theta.dma_eff, 1e-9)
    if problem.get("op", "gemm") in ("gemm", "attention"):
        # Tile regularity: very rectangular or shallow-K tiles under-utilise
        # the DMA/MMA pipeline. This is a structural correction, not a fitted
        # coefficient.
        aspect = min(config.block_m, config.block_n) / max(config.block_m, config.block_n)
        depth = min(config.block_k, 64) / 64.0
        tile_eff = max(0.7, (aspect * depth) ** 0.25)
        dma_ns /= tile_eff
    mapping_factor = {"row_major": 1.0, "col_major": 1.02, "swizzle_grouped": 0.94}.get(
        config.grid_mapping, 1.0
    )
    group_factor = 1.0 if config.group_m <= 1 else 0.96
    dma_ns *= mapping_factor * group_factor
    launch_ns = spec.launch_overhead_ns * theta.launch_scale
    total_ns = _compose_total(
        compute_ns, dma_ns, latency_ns, launch_ns, fill_ns, config.load_style
    )

    # Raw (uncalibrated, spec-limit) prediction for reference.
    raw_compute = compute_ns / max(theta.compute_eff, 1e-9)
    raw_latency = latency_ns / max(theta.latency_scale, 1e-9)
    raw_launch = spec.launch_overhead_ns
    raw_dma = dma_ns / max(theta.dma_eff, 1e-9)
    raw_fill = (
        config.num_stages * spec.dma_latency_ns * 0.25 * eff["lat_factor"]
        if config.load_style == "dma_double_buffered"
        else 0.0
    )
    raw_total = _compose_total(
        raw_compute, raw_dma, raw_latency, raw_launch, raw_fill, config.load_style
    )

    flops_actual = _actual_flops(problem)
    ai = flops_actual / max(1.0, float(eff["bytes_moved"]))
    bound = "compute" if ai >= spec.machine_balance else "bandwidth"
    sram = working_set_bytes(config, problem_with_resident)
    threads = max(1, config.num_warps * 32)
    occupancy = min(1.0, (config.block_m * config.block_n) / (threads * 4.0))
    if problem.get("op") == "elementwise":
        occupancy = min(1.0, config.block_m / (threads * 4.0))

    return CostBreakdown(
        compute_ns=compute_ns,
        dma_ns=dma_ns,
        latency_ns=latency_ns,
        launch_ns=launch_ns,
        total_ns=total_ns,
        raw_total_ns=raw_total,
        bytes_moved=float(eff["bytes_moved"]),
        flops=float(flops_actual),
        arithmetic_intensity=float(ai),
        roofline_bound=bound,
        sram_bytes_used=int(sram),
        occupancy=float(occupancy),
        grid_blocks=int(eff["grid"]),
        transfers=transfers,
        transfer_latency_ns=spec.dma_latency_ns * theta.latency_scale,
        fill_ns=fill_ns,
        sim_backend=sim_backend(),
        theta={
            "compute_eff": theta.compute_eff,
            "dma_eff": theta.dma_eff,
            "latency_scale": theta.latency_scale,
            "launch_scale": theta.launch_scale,
        },
    )


def _actual_flops(problem: dict[str, Any]) -> float:
    op = problem.get("op", "gemm")
    if op == "gemm":
        return 2.0 * int(problem["M"]) * int(problem["N"]) * int(problem["K"])
    if op == "attention":
        b, h, s, d = (int(problem[k]) for k in ("B", "H", "S", "D"))
        return 4.0 * b * h * s * int(problem.get("S_KV", s)) * d
    return float(problem.get("numel", 0)) * float(problem.get("n_ops", 4.0))


def _spec_fill_ns(stages: int, spec: AcceleratorSpec) -> float:  # pragma: no cover - compat shim
    return stages * spec.dma_latency_ns * 0.25


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


@dataclass
class CalibrationSample:
    problem: dict[str, Any]
    config: KernelConfig
    measured_ns: float
    label: str = ""
    placements: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem": self.problem,
            "config": self.config.to_dict(),
            "measured_ns": self.measured_ns,
            "label": self.label,
            "placements": (
                self.placements.to_dict()
                if isinstance(self.placements, TensorPlacement)
                else self.placements
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationSample:
        return cls(
            problem=data["problem"],
            config=KernelConfig.from_dict(data["config"]),
            measured_ns=float(data["measured_ns"]),
            label=data.get("label", ""),
            placements=data.get("placements"),
        )


@dataclass
class CalibrationResult:
    theta: Theta
    mae_ns: float
    mape_pct: float
    spearman: float
    n_samples: int
    n_holdout: int
    holdout_mape_pct: float | None = None
    baseline_mape_pct: float | None = None
    optimizer_cost: float = 0.0
    sim_backend: str = "python"

    def to_dict(self) -> dict[str, Any]:
        return {
            "theta": self.theta.to_dict(),
            "mae_ns": self.mae_ns,
            "mape_pct": self.mape_pct,
            "spearman": self.spearman,
            "n_samples": self.n_samples,
            "n_holdout": self.n_holdout,
            "holdout_mape_pct": self.holdout_mape_pct,
            "baseline_mape_pct": self.baseline_mape_pct,
            "optimizer_cost": self.optimizer_cost,
            "sim_backend": self.sim_backend,
        }


def _predict_all(
    samples: Sequence[CalibrationSample], spec: AcceleratorSpec, theta: Theta
) -> np.ndarray:
    return np.array(
        [simulate(s.config, s.problem, spec, theta=theta, placements=s.placements).total_ns for s in samples],
        dtype=np.float64,
    )


def _residuals(
    x: np.ndarray, samples: Sequence[CalibrationSample], spec: AcceleratorSpec
) -> np.ndarray:
    theta = Theta(
        compute_eff=float(x[0]),
        dma_eff=float(x[1]),
        latency_scale=float(x[2]),
        launch_scale=float(x[3]),
    )
    pred = _predict_all(samples, spec, theta)
    measured = np.array([s.measured_ns for s in samples], dtype=np.float64)
    return np.log(np.maximum(pred, 1e-12)) - np.log(np.maximum(measured, 1e-12))


def _mape(pred: np.ndarray, measured: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - measured) / np.maximum(measured, 1e-12)) * 100.0)


def calibrate(
    samples: Sequence[CalibrationSample],
    spec: AcceleratorSpec,
    *,
    holdout_fraction: float = 0.25,
    initial: Theta | None = None,
    baseline: Theta | None = None,
    save: bool = True,
    path: str | Path | None = None,
) -> CalibrationResult:
    """Fit ``theta`` on log-ratio residuals and report accuracy metrics.

    A deterministic tail split (every fourth sample) is held out; the reported
    holdout MAPE is measured on samples the optimizer never saw.
    """
    from scipy.optimize import least_squares
    from scipy.stats import spearmanr

    if not samples:
        raise ValueError("calibrate() needs at least one sample")
    ordered = list(samples)
    n_hold = int(round(len(ordered) * holdout_fraction)) if holdout_fraction > 0 else 0
    if n_hold >= len(ordered):
        n_hold = max(0, len(ordered) - 1)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(ordered))
    holdout_idx = set(perm[-n_hold:].tolist()) if n_hold else set()
    holdout = [s for i, s in enumerate(ordered) if i in holdout_idx]
    train = [s for i, s in enumerate(ordered) if i not in holdout_idx]

    init = initial or Theta()
    x0 = np.array([init.compute_eff, init.dma_eff, init.latency_scale, init.launch_scale])
    solve = least_squares(
        _residuals,
        x0,
        args=(train, spec),
        bounds=(np.array([1e-5, 1e-5, 1e-4, 1e-4]), np.array([1e3, 1e3, 1e3, 1e3])),
        method="trf",
        max_nfev=400,
    )
    theta = Theta(
        compute_eff=float(solve.x[0]),
        dma_eff=float(solve.x[1]),
        latency_scale=float(solve.x[2]),
        launch_scale=float(solve.x[3]),
        metadata={
            "fit_samples": len(train),
            "holdout_samples": len(holdout),
            "method": "least_squares(log-ratio residuals, trf)",
            "sim_backend": sim_backend(),
        },
    )

    pred = _predict_all(train, spec, theta)
    measured = np.array([s.measured_ns for s in train])
    mae = float(np.mean(np.abs(pred - measured)))
    mape = _mape(pred, measured)
    rho = float(spearmanr(pred, measured).statistic) if len(train) > 2 else float("nan")
    if np.isnan(rho):
        rho = 0.0

    holdout_mape = None
    if holdout:
        hp = _predict_all(holdout, spec, theta)
        hm = np.array([s.measured_ns for s in holdout])
        holdout_mape = _mape(hp, hm)
    baseline_theta = baseline or Theta()
    baseline_mape = _mape(_predict_all(train, spec, baseline_theta), measured)

    if save:
        save_theta(theta, path)
    return CalibrationResult(
        theta=theta,
        mae_ns=mae,
        mape_pct=mape,
        spearman=rho,
        n_samples=len(train),
        n_holdout=len(holdout),
        holdout_mape_pct=holdout_mape,
        baseline_mape_pct=baseline_mape,
        optimizer_cost=float(solve.cost),
        sim_backend=sim_backend(),
    )


def top1_hit_rate(
    predicted: Sequence[float], measured: Sequence[float], group: Sequence[Any] | None = None
) -> float:
    """Fraction of groups where the predicted-best config is the measured-best."""
    groups: dict[Any, list[tuple[float, float]]] = {}
    for i, (p, m) in enumerate(zip(predicted, measured, strict=True)):
        key = group[i] if group is not None else 0
        groups.setdefault(key, []).append((float(p), float(m)))
    hits = 0
    for rows in groups.values():
        if not rows:
            continue
        best_by_pred = min(rows, key=lambda r: r[0])
        best_by_meas = min(rows, key=lambda r: r[1])
        if abs(best_by_pred[0] - best_by_meas[0]) < 1e-12 or best_by_pred[1] <= best_by_meas[1] * 1.0001:
            hits += 1
    return hits / len(groups) if groups else 0.0
