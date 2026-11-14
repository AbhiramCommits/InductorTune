"""Correctness: compiled InductorTune graphs must match eager PyTorch."""

from __future__ import annotations

import pytest
import torch

import inductortune.backend as backend
from inductortune.env import CUDA_TRITON
from inductortune.models import TinyGPT, TinyGPTConfig

ATOL = 1e-4
RTOL = 1e-4


def test_gemm_backend_matches_eager() -> None:
    torch.manual_seed(0)
    a = torch.randn(128, 96)
    b = torch.randn(96, 64)

    def fn(x, y):
        return torch.mm(x, y) + 0.5

    compiled = torch.compile(fn, backend="inductortune", fullgraph=True)
    assert torch.allclose(compiled(a, b), fn(a, b), atol=ATOL, rtol=RTOL)
    info = backend.backend_info() or {}
    assert info.get("match_count", 0) >= 1
    assert not info.get("fallback")


def test_addmm_backend_matches_eager() -> None:
    torch.manual_seed(0)
    bias = torch.randn(32)
    a = torch.randn(16, 48)
    b = torch.randn(48, 32)

    def fn(c, x, y):
        return torch.addmm(c, x, y)

    compiled = torch.compile(fn, backend="inductortune", fullgraph=True)
    assert torch.allclose(compiled(bias, a, b), fn(bias, a, b), atol=ATOL, rtol=RTOL)


def test_attention_manual_pattern_matches_eager() -> None:
    torch.manual_seed(0)
    q = torch.randn(1, 2, 16, 32)
    k = torch.randn(1, 2, 16, 32)
    v = torch.randn(1, 2, 16, 32)
    mask = torch.tril(torch.ones(16, 16, dtype=torch.bool))

    def fn(qq, kk, vv, mm):
        scores = torch.matmul(qq, kk.transpose(-1, -2)) * 0.17677669529663687
        scores = scores.masked_fill(~mm, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, vv)

    compiled = torch.compile(fn, backend="inductortune", fullgraph=True)
    out = compiled(q, k, v, mask)
    ref = fn(q, k, v, mask)
    assert torch.allclose(out, ref, atol=ATOL, rtol=RTOL)
    info = backend.backend_info() or {}
    assert any(m["template"] == "attention" for m in info.get("matches", []))


def test_elementwise_chain_matches_eager() -> None:
    torch.manual_seed(0)
    x = torch.randn(64, 64)

    def fn(t):
        return torch.relu(t) * 2.0 + 1.0

    compiled = torch.compile(fn, backend="inductortune", fullgraph=True)
    assert torch.allclose(compiled(x), fn(x), atol=ATOL, rtol=RTOL)
    info = backend.backend_info() or {}
    assert any(m["template"] == "elementwise" for m in info.get("matches", []))


def test_unmatched_ops_preserve_numerics() -> None:
    torch.manual_seed(0)
    x = torch.randn(32, 32)

    def fn(t):
        return torch.cumsum(t, dim=0) + torch.sin(t)

    compiled = torch.compile(fn, backend="inductortune", fullgraph=False)
    assert torch.allclose(compiled(x), fn(x), atol=ATOL, rtol=RTOL)


def test_tinygpt_forward_matches_eager() -> None:
    torch.manual_seed(0)
    cfg = TinyGPTConfig(n_layer=1, n_head=2, d_model=64, vocab=128, max_pos=32)
    model = TinyGPT(cfg).eval()
    cache = model.make_cache(1)
    tokens = torch.randint(0, cfg.vocab, (1, 8))
    with torch.no_grad():
        ref_logits, ref_cache = model(tokens, cache, 0)
        compiled = torch.compile(model, backend="inductortune", fullgraph=False)
        out_logits, out_cache = compiled(tokens, cache, 0)
    assert torch.allclose(out_logits, ref_logits, atol=ATOL, rtol=RTOL)
    assert torch.allclose(out_cache[0][0], ref_cache[0][0], atol=ATOL, rtol=RTOL)


@pytest.mark.skipif(not CUDA_TRITON, reason="CUDA + Triton only")
def test_gpu_gemm_matches_eager() -> None:  # pragma: no cover - GPU only
    a = torch.randn(256, 256, device="cuda")
    b = torch.randn(256, 256, device="cuda")
    fn = lambda x, y: torch.mm(x, y)  # noqa: E731
    compiled = torch.compile(fn, backend="inductortune", fullgraph=True)
    assert torch.allclose(compiled(a, b), fn(a, b), atol=1e-3, rtol=1e-3)
