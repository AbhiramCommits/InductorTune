"""Launcher for the tiled attention Triton kernel (CUDA path only).

Forward-only, fp16/bf16/fp32, with an optional additive mask or causal masking.
Queries and keys may have different lengths, which is what decoding against a
KV cache needs. The kernel source lives in ``_attention_kernel.py``.
"""

from __future__ import annotations

from pathlib import Path

from inductortune.env import TRITON_AVAILABLE
from inductortune.search_space import KernelConfig

__all__ = ["ATTENTION_SOURCE", "attention_source", "run_attention_triton"]

ATTENTION_SOURCE = Path(__file__).with_name("_attention_kernel.py").read_text()


def attention_source(config: KernelConfig) -> str:
    return (
        f"# inductortune attention config: {config.describe()}\n"
        f"# BLOCK_M={config.block_m}, BLOCK_N={config.block_n}, "
        f"num_warps={config.num_warps}, num_stages={config.num_stages}\n" + ATTENTION_SOURCE
    )


def run_attention_triton(
    q, k, v, mask, config: KernelConfig, causal: bool = False, scale: float | None = None
):  # pragma: no cover - CUDA only
    """Launch tiled attention on CUDA for ``(B, H, S, D)`` or ``(BH, S, D)`` operands.

    ``mask`` is boolean (True = attend), additive float, or ``None``, and may be
    anything that broadcasts to ``(B, H, Sq, Sk)``.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("run_attention_triton requires triton")
    import torch
    import triton

    from inductortune.kernels._attention_kernel import inductortune_attention_kernel

    squeeze = q.dim() == 3
    if squeeze:
        q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    b, h, sq, d = q.shape
    sk = k.shape[2]
    scale = float(scale) if scale is not None else 1.0 / (d**0.5)
    if mask is not None:
        if mask.dtype == torch.bool:
            mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill_(~mask, float("-inf"))
        mask_ptr = mask.expand(b, h, sq, sk)
        mask_strides = mask_ptr.stride()
    else:
        mask_ptr, mask_strides = q, (0, 0, 0, 0)  # placeholder pointer, never read
    out = torch.empty((b, h, sq, d), device=q.device, dtype=q.dtype)
    grid = (triton.cdiv(sq, config.block_m), b * h)
    inductortune_attention_kernel[grid](
        q, k, v, mask_ptr, out,
        *q.stride(), *k.stride(), *v.stride(), *out.stride(), *mask_strides,
        h, sq, sk, d, scale,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        HEAD_DIM=max(16, triton.next_power_of_2(d)),
        HAS_MASK=mask is not None,
        CAUSAL=bool(causal),
        # Triton rounds fp32 products to TF32 by default; PyTorch only when asked to.
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return out.squeeze(0) if squeeze else out
