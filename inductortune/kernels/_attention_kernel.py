"""Triton source of the tiled attention kernel. Imported only when Triton is available."""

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
    H, Q_LEN, KV_LEN, D, sm_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr, HAS_MASK: tl.constexpr, CAUSAL: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    # HEAD_DIM is D rounded up to a power of two; D is the real head size.
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = (off_hz // H).to(tl.int64)
    off_h = (off_hz % H).to(tl.int64)

    q_offset = off_z * stride_qz + off_h * stride_qh
    k_offset = off_z * stride_kz + off_h * stride_kh
    v_offset = off_z * stride_vz + off_h * stride_vh
    o_offset = off_z * stride_oz + off_h * stride_oh
    m_offset = off_z * stride_mz + off_h * stride_mh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + q_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < Q_LEN) & (offs_d[None, :] < D), other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    if CAUSAL:
        loop_end = tl.minimum((start_m + 1) * BLOCK_M, KV_LEN)
    else:
        loop_end = KV_LEN

    for start_n in range(0, loop_end, BLOCK_N):
        n_offs = start_n + offs_n
        kv_mask = (n_offs[:, None] < KV_LEN) & (offs_d[None, :] < D)
        k_ptrs = K + k_offset + n_offs[:, None] * stride_kn + offs_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
        qk = tl.dot(q, tl.trans(k), allow_tf32=ALLOW_TF32).to(tl.float32) * sm_scale
        if HAS_MASK:
            m_ptrs = Mask + m_offset + offs_m[:, None] * stride_mm + n_offs[None, :] * stride_mn
            mask = tl.load(m_ptrs, mask=(offs_m[:, None] < Q_LEN) & (n_offs[None, :] < KV_LEN), other=0.0)
            qk += mask.to(tl.float32)
        if CAUSAL:
            qk = tl.where(n_offs[None, :] <= offs_m[:, None], qk, float("-inf"))
        # Slots past the last key are padding and must not enter the softmax.
        qk = tl.where(n_offs[None, :] < KV_LEN, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        # While every key so far is masked the maximum is -inf, and -inf - -inf is NaN.
        base = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - base)
        p = tl.exp(qk - base[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v_ptrs = V + v_offset + n_offs[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
        acc += tl.dot(p.to(v.dtype), v, allow_tf32=ALLOW_TF32).to(tl.float32)
        m_i = m_new

    acc = acc / tl.maximum(l_i, 1e-20)[:, None]
    o_ptrs = Out + o_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty),
             mask=(offs_m[:, None] < Q_LEN) & (offs_d[None, :] < D))
