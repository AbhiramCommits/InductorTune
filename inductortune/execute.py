"""One place that decides which implementation runs a tuned config.

The compiled graph's custom ops, the tuner and the calibration all call these
functions, so the kernel that gets timed is the kernel that later runs. On CUDA
with Triton that is the Triton kernel; elsewhere it is the tiled reference.

``EXECUTIONS`` counts calls per ``(op, implementation)``. Tests use it to prove
that a compiled graph reached the Triton kernels.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import torch
from torch import Tensor

from inductortune.env import TRITON_AVAILABLE
from inductortune.reference import (
    tiled_attention,
    tiled_bmm,
    tiled_elementwise,
    tiled_gemm,
)
from inductortune.search_space import KernelConfig

__all__ = ["EXECUTIONS", "run_gemm", "run_addmm", "run_attention", "run_elementwise"]

#: ``(op, "triton" | "reference" | "eager") -> calls``
EXECUTIONS: Counter[tuple[str, str]] = Counter()

_KERNEL_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _use_triton(*tensors: Tensor) -> bool:
    return TRITON_AVAILABLE and all(t.is_cuda and t.dtype in _KERNEL_DTYPES for t in tensors)


def run_gemm(a: Tensor, b: Tensor, config: KernelConfig) -> Tensor:
    if _use_triton(a, b):  # pragma: no cover - CUDA only
        from inductortune.kernels.gemm_triton import run_gemm_triton

        EXECUTIONS["gemm", "triton"] += 1
        return run_gemm_triton(a, b, config)
    EXECUTIONS["gemm", "reference"] += 1
    return tiled_gemm(a, b, config) if a.dim() == 2 else tiled_bmm(a, b, config)


def run_addmm(
    bias: Tensor, a: Tensor, b: Tensor, config: KernelConfig, beta: float = 1.0, alpha: float = 1.0
) -> Tensor:
    prod = run_gemm(a, b, config)
    if alpha != 1.0:
        prod = prod * alpha
    return prod if beta == 0.0 else prod + bias * beta


def run_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None,
    config: KernelConfig,
    *,
    scale: float | None = None,
    causal: bool = False,
) -> Tensor:
    if _use_triton(q, k, v):  # pragma: no cover - CUDA only
        from inductortune.kernels.attention_triton import run_attention_triton

        EXECUTIONS["attention", "triton"] += 1
        return run_attention_triton(q, k, v, mask, config, causal=causal, scale=scale)
    EXECUTIONS["attention", "reference"] += 1
    return tiled_attention(q, k, v, mask, config, scale=scale, causal=causal)


def run_elementwise(chain: Any, inputs: Sequence[Tensor], config: KernelConfig) -> Tensor:
    if inputs and inputs[0].is_cuda:  # pragma: no cover - CUDA only
        from inductortune.kernels.elementwise_triton import (
            elementwise_supported,
            run_elementwise_triton,
        )

        if TRITON_AVAILABLE and elementwise_supported(chain, inputs):
            EXECUTIONS["elementwise", "triton"] += 1
            return run_elementwise_triton(chain, inputs, config)
        # Launching one PyTorch op per chunk makes no sense on a GPU.
        EXECUTIONS["elementwise", "eager"] += 1
        return chain(inputs)
    EXECUTIONS["elementwise", "reference"] += 1
    return tiled_elementwise(chain, inputs, config)
