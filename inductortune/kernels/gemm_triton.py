"""Tiled GEMM Triton kernel (CUDA path only).

The kernel is a standard grouped-ordered matmul with ``BLOCK_M/N/K`` and
``GROUP_M``, extended with an explicit grid-mapping selector:

* ``row_major``  — plain ``pid`` decomposition,
* ``col_major``  — transposed program-id decomposition,
* ``swizzle_grouped`` — group-M L2/scratchpad-friendly ordering.

The source is exposed twice: as real Triton source (compiled and launched here
when CUDA is present) and via ``gemm_source(config)`` so the lowering templates
can report exactly which kernel a config maps to.
"""

from __future__ import annotations

from typing import Any

from inductortune.env import TRITON_AVAILABLE
from inductortune.search_space import KernelConfig

__all__ = ["GEMM_SOURCE", "gemm_source", "run_gemm_triton", "MATMUL_GRID_FLAG"]

MATMUL_GRID_FLAG = {"row_major": 0, "col_major": 1, "swizzle_grouped": 2}

GEMM_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def inductortune_gemm_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr, GRID_MAPPING: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    if GRID_MAPPING == 1:  # col_major
        pid_m = pid % num_pid_m
        pid_n = pid // num_pid_m
    elif GRID_MAPPING == 2:  # swizzle_grouped
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    else:  # row_major
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        offs_k += BLOCK_K
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
'''

_compiled: dict[str, Any] = {}


def _get_kernel():  # pragma: no cover - CUDA only
    if "kernel" not in _compiled:
        namespace: dict[str, Any] = {}
        exec(compile(GEMM_SOURCE, "<inductortune_gemm>", "exec"), namespace)
        # The source already carries the @triton.jit decorator.
        _compiled["kernel"] = namespace["inductortune_gemm_kernel"]
    return _compiled["kernel"]


def gemm_source(config: KernelConfig) -> str:
    """Return the Triton source specialized for ``config`` (documentation)."""
    return (
        f"# inductortune GEMM config: {config.describe()}\n"
        f"# BLOCK_M={config.block_m}, BLOCK_N={config.block_n}, BLOCK_K={config.block_k}, "
        f"GROUP_M={config.group_m}, num_warps={config.num_warps}, num_stages={config.num_stages}, "
        f"grid_mapping={config.grid_mapping}\n" + GEMM_SOURCE
    )


def run_gemm_triton(a, b, config: KernelConfig):  # pragma: no cover - CUDA only
    """Launch the tiled GEMM on CUDA. Only called when Triton is available."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("run_gemm_triton requires triton")
    import triton

    m, k = a.shape
    _, n = b.shape
    c = __import__("torch").empty((m, n), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(m, config.block_m) * triton.cdiv(n, config.block_n),)
    _get_kernel()[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        BLOCK_K=config.block_k,
        GROUP_M=config.group_m,
        GRID_MAPPING=MATMUL_GRID_FLAG.get(config.grid_mapping, 0),
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return c
