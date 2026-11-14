"""InductorTune: placement-aware auto-tuning for PyTorch + Triton kernels.

Exposed as a real ``torch.compile`` backend named ``inductortune``. It captures
FX graphs, tunes GEMM / attention / elementwise kernels against a simulated
cache-less, DMA-driven accelerator model (or real Triton on CUDA hosts), prunes
the config space with scratchpad legality rules, ranks survivors with a
calibrated roofline cost model, and persists winners in a SQLite cache.
"""

from __future__ import annotations

__version__ = "0.1.0"

from inductortune.accel_spec import SPECS, AcceleratorSpec
from inductortune.env import EXEC_BACKEND, capability_banner

__all__ = ["AcceleratorSpec", "SPECS", "EXEC_BACKEND", "capability_banner", "__version__"]

# Importing the backend registers ``backend="inductortune"`` with Dynamo.
from inductortune import backend as _backend  # noqa: E402,F401
