"""Tiled reference implementations of the tunable kernels.

These are real, config-respecting CPU implementations. They serve three
purposes:

* the correctness reference for the custom ops the backend emits,
* the CPU execution path when CUDA/Triton is unavailable (``backend="sim"``),
* the measured kernel in the benchmark harness (tile/loop choices genuinely
  change wall-clock time, so top-K benchmarking is meaningful).

On the ``cuda_triton`` path the same configs are executed by the Triton
kernels in :mod:`inductortune.kernels`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch

from inductortune.search_space import KernelConfig

__all__ = [
    "tiled_gemm",
    "tiled_bmm",
    "tiled_addmm",
    "tiled_attention",
    "tiled_elementwise",
]


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def tiled_gemm(a: torch.Tensor, b: torch.Tensor, config: KernelConfig) -> torch.Tensor:
    """``a @ b`` evaluated as ``ceil(M/bm) * ceil(N/bn)`` BLAS tile calls."""
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError("tiled_gemm expects 2-D operands")
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError(f"shape mismatch: {tuple(a.shape)} @ {tuple(b.shape)}")
    bm, bn, bk = config.block_m, config.block_n, config.block_k
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for m0 in range(0, m, bm):
        m1 = min(m0 + bm, m)
        for n0 in range(0, n, bn):
            n1 = min(n0 + bn, n)
            acc = torch.zeros((m1 - m0, n1 - n0), dtype=_acc_dtype(a.dtype), device=a.device)
            for k0 in range(0, k, bk):
                k1 = min(k0 + bk, k)
                acc = torch.addmm(acc, a[m0:m1, k0:k1], b[k0:k1, n0:n1])
            out[m0:m1, n0:n1] = acc.to(a.dtype)
    return out


def tiled_bmm(a: torch.Tensor, b: torch.Tensor, config: KernelConfig) -> torch.Tensor:
    """Batched matmul; each batch is tiled with the same config."""
    if a.dim() != 3 or b.dim() != 3:
        raise ValueError("tiled_bmm expects 3-D operands")
    outs = [tiled_gemm(a[i], b[i], config) for i in range(a.shape[0])]
    return torch.stack(outs, dim=0)


def tiled_addmm(
    bias: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    config: KernelConfig,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> torch.Tensor:
    """``beta * bias + alpha * (a @ b)`` with tiled multiplication."""
    prod = tiled_gemm(a, b, config)
    if alpha != 1.0:
        prod = prod * alpha
    if beta == 0.0:
        return prod
    return prod + bias * beta


def tiled_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None,
    config: KernelConfig,
    *,
    scale: float | None = None,
    causal: bool = False,
) -> torch.Tensor:
    """Flash-style tiled attention with an online softmax (fp32 accumulation).

    ``q`` is ``(B, H, Sq, D)``, ``k``/``v`` are ``(B, H, Sk, D)``. ``mask`` is
    either boolean (True = attend) or additive float, broadcastable to
    ``(B, H, Sq, Sk)``.
    """
    if q.dim() == 3 and k.dim() == 3 and v.dim() == 3:
        out = tiled_attention(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), mask, config,
            scale=scale, causal=causal,
        )
        return out.squeeze(0)
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("tiled_attention expects (B, H, S, D) tensors")
    b, h, sq, d = q.shape
    sk = k.shape[2]
    scale = scale if scale is not None else 1.0 / math.sqrt(d)
    bm, bn = config.block_m, config.block_n
    out = torch.empty((b, h, sq, d), dtype=q.dtype, device=q.device)
    kt = k.transpose(-1, -2)
    for q0 in range(0, sq, bm):
        q1 = min(q0 + bm, sq)
        qb = q[:, :, q0:q1, :]
        row_max = torch.full((b, h, q1 - q0), float("-inf"), dtype=torch.float32, device=q.device)
        row_sum = torch.zeros((b, h, q1 - q0), dtype=torch.float32, device=q.device)
        acc = torch.zeros((b, h, q1 - q0, d), dtype=torch.float32, device=q.device)
        for k0 in range(0, sk, bn):
            k1 = min(k0 + bn, sk)
            scores = torch.matmul(qb, kt[:, :, :, k0:k1]).float() * scale
            if mask is not None:
                m = mask[..., q0:q1, k0:k1] if mask.dim() >= 2 else mask
                if m.dtype == torch.bool:
                    scores = scores.masked_fill(~m, float("-inf"))
                else:
                    scores = scores + m
            elif causal:
                q_pos = torch.arange(q0, q1, device=q.device).unsqueeze(-1)
                k_pos = torch.arange(k0, k1, device=k.device).unsqueeze(0)
                scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
            block_max = scores.amax(dim=-1)
            new_max = torch.maximum(row_max, block_max)
            # Until a row sees an unmasked key its maximum is -inf, and
            # -inf - -inf would turn the whole row into NaN.
            base = new_max.masked_fill(torch.isneginf(new_max), 0.0)
            alpha = torch.exp(row_max - base)
            probs = torch.exp(scores - base.unsqueeze(-1))
            row_sum = row_sum * alpha + probs.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(probs, v[:, :, k0:k1, :].float())
            row_max = new_max
        acc = acc / row_sum.clamp_min(1e-20).unsqueeze(-1)
        out[:, :, q0:q1, :] = acc.to(q.dtype)
    return out


def tiled_elementwise(
    fn: Callable[[Sequence[torch.Tensor]], torch.Tensor],
    inputs: Sequence[torch.Tensor],
    config: KernelConfig,
) -> torch.Tensor:
    """Apply a fused pointwise chain in ``block_m``-element chunks.

    Chunking is only applied when every tensor input is contiguous and has the
    same number of elements (the common case for fused pointwise chains);
    otherwise the chain runs on whole tensors, which is always correct.
    """
    if not inputs:
        raise ValueError("tiled_elementwise needs at least one input")
    shapes = {tuple(t.shape) for t in inputs}
    flat_ok = (
        len(shapes) == 1
        and all(t.is_contiguous() for t in inputs)
        and all(t.numel() == inputs[0].numel() for t in inputs)
    )
    if not flat_ok or inputs[0].numel() == 0:
        return fn(inputs)
    n = inputs[0].numel()
    step = max(1, config.block_m)
    outs: list[torch.Tensor] = []
    for i in range(0, n, step):
        j = min(i + step, n)
        chunk = [t.reshape(-1)[i:j] for t in inputs]
        outs.append(fn(chunk).reshape(-1))
    return torch.cat(outs, dim=0).reshape(inputs[0].shape)


def reference_elementwise_shapes(inputs: Sequence[torch.Tensor]) -> tuple[int, ...]:
    return tuple(inputs[0].shape) if inputs else (0,)


def config_element_budget(config: KernelConfig, elem_bytes: int = 4) -> int:
    """Unused helper kept for documentation of the SRAM budget arithmetic."""
    return config.block_m * config.block_n * elem_bytes


def _unused(_: Any) -> None:  # pragma: no cover
    pass
