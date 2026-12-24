"""Launcher for the tiled GEMM Triton kernel (CUDA path only).

The kernel is a tiled matmul with ``BLOCK_M/N/K`` and ``GROUP_M``, extended with
a grid-mapping selector:

* ``row_major``  — plain ``pid`` decomposition,
* ``col_major``  — transposed program-id decomposition,
* ``swizzle_grouped`` — group-M ordering that reuses the same B tiles.

A batch is launched as the second grid axis, so ``bmm`` is one kernel launch.
The kernel source lives in ``_gemm_kernel.py``; ``gemm_source(config)`` returns
it as text so a config can be mapped to the kernel it runs.
"""

from __future__ import annotations

from pathlib import Path

from inductortune.env import TRITON_AVAILABLE
from inductortune.search_space import KernelConfig

__all__ = ["GEMM_SOURCE", "gemm_source", "run_gemm_triton", "MATMUL_GRID_FLAG"]

MATMUL_GRID_FLAG = {"row_major": 0, "col_major": 1, "swizzle_grouped": 2}

GEMM_SOURCE = Path(__file__).with_name("_gemm_kernel.py").read_text()


def gemm_source(config: KernelConfig) -> str:
    """Return the Triton source with ``config`` in a header (documentation)."""
    return (
        f"# inductortune GEMM config: {config.describe()}\n"
        f"# BLOCK_M={config.block_m}, BLOCK_N={config.block_n}, BLOCK_K={config.block_k}, "
        f"GROUP_M={config.group_m}, num_warps={config.num_warps}, num_stages={config.num_stages}, "
        f"grid_mapping={config.grid_mapping}\n" + GEMM_SOURCE
    )


def run_gemm_triton(a, b, config: KernelConfig):  # pragma: no cover - CUDA only
    """Launch the tiled GEMM on CUDA for 2-D or 3-D operands."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("run_gemm_triton requires triton")
    import torch
    import triton

    from inductortune.kernels._gemm_kernel import inductortune_gemm_kernel

    squeeze = a.dim() == 2
    if squeeze:
        a, b = a.unsqueeze(0), b.unsqueeze(0)
    batch, m, k = a.shape
    n = b.shape[2]
    c = torch.empty((batch, m, n), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(m, config.block_m) * triton.cdiv(n, config.block_n), batch)
    inductortune_gemm_kernel[grid](
        a, b, c, m, n, k,
        *a.stride(), *b.stride(), *c.stride(),
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        BLOCK_K=config.block_k,
        GROUP_M=config.group_m,
        GRID_MAPPING=MATMUL_GRID_FLAG.get(config.grid_mapping, 0),
        # Triton rounds fp32 products to TF32 by default; PyTorch only when asked to.
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return c.squeeze(0) if squeeze else c
