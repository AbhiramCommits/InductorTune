"""Execution-path detection.

InductorTune has two execution paths:

``cuda_triton``
    CUDA is available and Triton imports. Kernels are generated from the
    Triton source templates in :mod:`inductortune.kernels` and wall-clock
    benchmarked on the device.

``sim``
    No CUDA / no Triton. The same config space is evaluated by the
    deterministic accelerator simulator (cycle estimates) and by real CPU
    wall-clock timings of tiled torch reference kernels. Numbers are real
    measurements/simulations, never invented.

The decision is made once at import time and exposed as ``EXEC_BACKEND``.
"""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass
from typing import Literal

import torch

try:  # Triton is optional on CPU-only hosts.
    import triton

    TRITON_AVAILABLE = True
    TRITON_VERSION: str | None = getattr(triton, "__version__", "unknown")
except Exception:  # pragma: no cover - platform dependent
    triton = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False
    TRITON_VERSION = None

CUDA_AVAILABLE: bool = bool(torch.cuda.is_available())

ExecBackend = Literal["cuda_triton", "sim"]

EXEC_BACKEND: ExecBackend = "cuda_triton" if (CUDA_AVAILABLE and TRITON_AVAILABLE) else "sim"
#: Convenience boolean for ``@pytest.mark.skipif(not CUDA_TRITON)`` markers.
CUDA_TRITON: bool = EXEC_BACKEND == "cuda_triton"

#: Cache key component: a config tuned on one GPU model says nothing about another.
EXEC_TARGET: str = (
    f"{EXEC_BACKEND}:{torch.cuda.get_device_name(0)}" if EXEC_BACKEND == "cuda_triton" else EXEC_BACKEND
)

DEVICE: torch.device = torch.device("cuda" if CUDA_AVAILABLE else "cpu")
DEFAULT_DTYPE: torch.dtype = torch.float32
DEFAULT_DTYPE_NAME: str = "float32"

#: Number of CPU threads the harness pins itself to, for stable timings.
CPU_THREADS: int = max(1, min(4, torch.get_num_threads()))

#: Human-readable note used in every artifact when the CUDA path is unavailable.
CUDA_UNAVAILABLE_NOTE = (
    "not measured on this host (no CUDA)"
    if not CUDA_AVAILABLE
    else ""
)


@dataclass(frozen=True)
class Capabilities:
    """Snapshot of the host capabilities InductorTune detected."""

    exec_backend: str
    torch_version: str
    cuda_available: bool
    cuda_version: str | None
    triton_available: bool
    triton_version: str | None
    device: str
    default_dtype: str
    cpu_threads: int
    platform: str
    python_version: str

    def as_dict(self) -> dict[str, object]:
        return {
            "exec_backend": self.exec_backend,
            "torch_version": self.torch_version,
            "cuda_available": self.cuda_available,
            "cuda_version": self.cuda_version,
            "triton_available": self.triton_available,
            "triton_version": self.triton_version,
            "device": self.device,
            "default_dtype": self.default_dtype,
            "cpu_threads": self.cpu_threads,
            "platform": self.platform,
            "python_version": self.python_version,
        }


def capabilities() -> Capabilities:
    """Return a freshly-probed capability snapshot."""
    return Capabilities(
        exec_backend=EXEC_BACKEND,
        torch_version=torch.__version__,
        cuda_available=CUDA_AVAILABLE,
        cuda_version=torch.version.cuda if CUDA_AVAILABLE else None,
        triton_available=TRITON_AVAILABLE,
        triton_version=TRITON_VERSION,
        device=str(DEVICE),
        default_dtype=DEFAULT_DTYPE_NAME,
        cpu_threads=torch.get_num_threads(),
        platform=f"{platform.system()} {platform.machine()}",
        python_version=sys.version.split()[0],
    )


def capability_banner() -> str:
    """One-line capability banner, printed at import by the CLI."""
    caps = capabilities()
    triton_note = f"triton {caps.triton_version}" if caps.triton_available else "triton unavailable"
    cuda_note = f"cuda {caps.cuda_version}" if caps.cuda_available else "cuda unavailable"
    return (
        f"[InductorTune] exec_backend={caps.exec_backend} | torch {caps.torch_version} | "
        f"{cuda_note} | {triton_note} | device={caps.device} | dtype={caps.default_dtype} | "
        f"{caps.platform}"
    )


def configure_determinism(seed: int = 0) -> None:
    """Seed every RNG used by the project and pin CPU threads where possible."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if CUDA_AVAILABLE:  # pragma: no cover - GPU only
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    try:
        torch.set_num_threads(CPU_THREADS)
    except Exception:  # pragma: no cover - defensive
        pass


if __name__ == "__main__":  # pragma: no cover
    print(capability_banner())
