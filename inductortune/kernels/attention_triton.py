"""Flash-style tiled attention Triton kernel (CUDA path only).

Forward-only, fp16/bf16/fp32, head dims up to 128, optional additive mask or
causal masking. The online-softmax loop is the standard two-dot flash
attention formulation. ``num_warps``/``num_stages`` come from the tuned config.
"""

from __future__ import annotations

from typing import Any

from inductortune.env import TRITON_AVAILABLE
from inductortune.search_space import KernelConfig

__all__ = ["ATTENTION_SOURCE", "attention_source", "run_attention_triton"]

ATTENTION_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def inductortune_attention_kernel(
    Q, K, V, Mask, Out,
    stride_qz, stride_qh, stride_qm, stride_qd,
    stride_kz, stride_kh, stride_kn, stride_kd,
    stride_vz, stride_vh, stride_vn, stride_vd,
    stride_oz, stride_oh, stride_om, stride_od,
    stride_mz, stride_mh, stride_mm, stride_mn,
    B, H, N_CTX, sm_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr, HAS_MASK: tl.constexpr, CAUSAL: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    qvk_offset = off_z.to(tl.int64) * stride_qz + off_h.to(tl.int64) * stride_qh
    kv_offset_k = off_z.to(tl.int64) * stride_kz + off_h.to(tl.int64) * stride_kh
    kv_offset_v = off_z.to(tl.int64) * stride_vz + off_h.to(tl.int64) * stride_vh
    o_offset = off_z.to(tl.int64) * stride_oz + off_h.to(tl.int64) * stride_oh
    m_offset = off_z.to(tl.int64) * stride_mz + off_h.to(tl.int64) * stride_mh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + qvk_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    if HAS_MASK or not CAUSAL:
        loop_end = N_CTX
    else:
        loop_end = (start_m + 1) * BLOCK_M

    for start_n in range(0, loop_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        n_offs = start_n + offs_n
        k_ptrs = K + kv_offset_k + n_offs[:, None] * stride_kn + offs_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=(n_offs[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if HAS_MASK:
            m_ptrs = Mask + m_offset + offs_m[:, None] * stride_mm + n_offs[None, :] * stride_mn
            mask = tl.load(m_ptrs, mask=(offs_m[:, None] < N_CTX) & (n_offs[None, :] < N_CTX), other=0.0)
            qk += mask
        elif CAUSAL:
            qk = tl.where(n_offs[None, :] <= offs_m[:, None], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v_ptrs = V + kv_offset_v + n_offs[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=(n_offs[:, None] < N_CTX) & (offs_d[None, :] < HEAD_DIM), other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_ptrs = Out + o_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=(offs_m[:, None] < N_CTX))
'''

_compiled: dict[str, Any] = {}


def _get_kernel():  # pragma: no cover - CUDA only
    if "kernel" not in _compiled:
        namespace: dict[str, Any] = {}
        exec(compile(ATTENTION_SOURCE, "<inductortune_attention>", "exec"), namespace)
        # The source already carries the @triton.jit decorator.
        _compiled["kernel"] = namespace["inductortune_attention_kernel"]
    return _compiled["kernel"]


def attention_source(config: KernelConfig) -> str:
    return (
        f"# inductortune attention config: {config.describe()}\n"
        f"# BLOCK_M={config.block_m}, BLOCK_N={config.block_n}, "
        f"num_warps={config.num_warps}, num_stages={config.num_stages}\n" + ATTENTION_SOURCE
    )


def run_attention_triton(q, k, v, mask, config: KernelConfig, causal: bool = False):  # pragma: no cover - CUDA only
    """Launch tiled attention on CUDA. ``mask`` is additive float or ``None``."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("run_attention_triton requires triton")
    import torch
    import triton

    b, h, sq, d = q.shape
    scale = 1.0 / (d**0.5)
    has_mask = mask is not None
    if has_mask:
        if mask.dtype == torch.bool:
            mask = torch.where(mask, 0.0, float("-inf")).to(q.dtype)
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0).expand(b, h, mask.shape[0], mask.shape[1])
        mask = mask.contiguous()
    else:
        mask = q  # dummy pointer, never read
    out = torch.empty((b, h, sq, d), device=q.device, dtype=q.dtype)
    grid = (triton.cdiv(sq, config.block_m), b * h)
    _get_kernel()[grid](
        q,
        k,
        v,
        mask,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        mask.stride(0) if has_mask else 0,
        mask.stride(1) if has_mask else 0,
        mask.stride(2) if has_mask else 0,
        mask.stride(3) if has_mask else 0,
        b,
        h,
        sq,
        scale,
        BLOCK_M=config.block_m,
        BLOCK_N=config.block_n,
        HEAD_DIM=d,
        HAS_MASK=has_mask,
        CAUSAL=bool(causal),
        num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    return out
