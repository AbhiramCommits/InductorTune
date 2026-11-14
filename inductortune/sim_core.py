"""Tile-loop simulator with a C++ fast path and a pure-Python fallback.

The C++ extension (``csrc/sim_core.cpp``) is compiled on demand with
``torch.utils.cpp_extension.load``. If compilation is unavailable, or
``INDUCTORTUNE_FORCE_PYTHON_SIM=1`` is set, the pure-Python loop is used.
Both paths perform the same arithmetic in the same order, so results agree to
well within 1e-6 relative error.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

__all__ = ["simulate_tile_loop", "python_tile_loop", "load_cpp_core", "sim_backend", "PURE_PYTHON_FALLBACK"]

PURE_PYTHON_FALLBACK: bool = os.environ.get("INDUCTORTUNE_FORCE_PYTHON_SIM", "0") == "1"

_CPP: Any = None
_CPP_ERROR: str | None = None
_LOCK = threading.Lock()


def python_tile_loop(
    blocks: int,
    steps: int,
    flops_per_step: float,
    bytes_per_step: float,
    peak_flops_per_ns: float,
    dma_bytes_per_ns: float,
    latency_ns: float,
    transfers_per_step: int,
    overlap_factor: float,
) -> list[float]:
    """Pure-Python reference implementation of the tile-loop accumulator."""
    compute_ns = 0.0
    dma_ns = 0.0
    latency_total_ns = 0.0
    for _b in range(blocks):
        for _s in range(steps):
            compute_ns += flops_per_step / peak_flops_per_ns
            dma_ns += bytes_per_step / dma_bytes_per_ns
            latency_total_ns += latency_ns * float(transfers_per_step)
    latency = latency_total_ns * overlap_factor
    return [compute_ns, dma_ns, latency, compute_ns + dma_ns + latency]


def load_cpp_core() -> Any:
    """Compile and load the C++ extension once; return ``None`` on failure."""
    global _CPP, _CPP_ERROR
    if PURE_PYTHON_FALLBACK:
        return None
    if _CPP is not None or _CPP_ERROR is not None:
        return _CPP
    with _LOCK:
        if _CPP is not None or _CPP_ERROR is not None:
            return _CPP
        try:
            from torch.utils.cpp_extension import load

            try:  # make a pip-installed ninja visible even without venv activation
                import ninja as _ninja

                os.environ["PATH"] = os.pathsep.join(
                    [str(_ninja.BIN_DIR), os.environ.get("PATH", "")]
                )
            except Exception:
                pass

            src = Path(__file__).resolve().parent / "csrc" / "sim_core.cpp"
            build_dir = Path.home() / ".cache" / "inductortune" / "cpp"
            build_dir.mkdir(parents=True, exist_ok=True)
            _CPP = load(
                name="inductortune_sim_core",
                sources=[str(src)],
                extra_cflags=["-O3"],
                build_directory=str(build_dir),
                verbose=False,
            )
        except Exception as exc:  # pragma: no cover - toolchain dependent
            _CPP_ERROR = f"{type(exc).__name__}: {exc}"
            _CPP = None
        return _CPP


def sim_backend() -> str:
    """``"cpp"`` when the extension is loaded, otherwise ``"python"``."""
    if PURE_PYTHON_FALLBACK:
        return "python"
    return "cpp" if load_cpp_core() is not None else "python"


def simulate_tile_loop(
    blocks: int,
    steps: int,
    flops_per_step: float,
    bytes_per_step: float,
    peak_flops_per_ns: float,
    dma_bytes_per_ns: float,
    latency_ns: float,
    transfers_per_step: int,
    overlap_factor: float,
) -> list[float]:
    """Dispatch to the C++ core when available, else the Python fallback."""
    core = None if PURE_PYTHON_FALLBACK else load_cpp_core()
    if core is not None:
        result = core.simulate_tile_loop(
            int(blocks),
            int(steps),
            float(flops_per_step),
            float(bytes_per_step),
            float(peak_flops_per_ns),
            float(dma_bytes_per_ns),
            float(latency_ns),
            int(transfers_per_step),
            float(overlap_factor),
        )
        return [float(x) for x in result]
    return python_tile_loop(
        blocks,
        steps,
        flops_per_step,
        bytes_per_step,
        peak_flops_per_ns,
        dma_bytes_per_ns,
        latency_ns,
        transfers_per_step,
        overlap_factor,
    )
