"""Triton kernel sources for the CUDA execution path.

On CPU-only hosts these modules are import-safe (they do not import Triton at
module scope) and are used for their source strings and config metadata only.
"""

from __future__ import annotations

from inductortune.kernels.attention_triton import ATTENTION_SOURCE, attention_source
from inductortune.kernels.gemm_triton import GEMM_SOURCE, gemm_source

__all__ = ["GEMM_SOURCE", "ATTENTION_SOURCE", "gemm_source", "attention_source"]
