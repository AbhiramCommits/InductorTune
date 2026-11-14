"""Small decoder-only transformer used for end-to-end decode measurements.

``TinyGPT`` is a plain PyTorch model (no custom kernels) with:

* learned token + position embeddings,
* 4 pre-norm decoder blocks (8 heads, d_model=256),
* manual tiled-friendly attention (matmul -> scale -> mask -> softmax -> matmul)
  so the FX subgraph matcher in :mod:`inductortune.lowering` has a real
  attention pattern to find,
* a static KV cache: the cache tensors are allocated once at ``max_pos`` and
  updated with ``index_copy`` so every decode step has identical shapes (one
  compiled graph, no per-token recompilation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["TinyGPT", "TinyGPTConfig", "KVCache", "make_decode_step", "make_prefill_step"]


@dataclass
class TinyGPTConfig:
    n_layer: int = 4
    n_head: int = 8
    d_model: int = 256
    vocab: int = 2048
    max_pos: int = 256
    mlp_ratio: float = 4.0
    dtype: torch.dtype = torch.float32

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


KVCache = list[tuple[torch.Tensor, torch.Tensor]]


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TinyGPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(
        self,
        x: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        pos: torch.Tensor,
        max_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, _ = x.shape
        h, d = self.n_head, self.head_dim
        qkv = self.qkv(x)
        q, k, v = qkv.split(x.shape[-1], dim=-1)
        q = q.view(b, s, h, d).transpose(1, 2)
        k = k.view(b, s, h, d).transpose(1, 2)
        v = v.view(b, s, h, d).transpose(1, 2)

        # Static-cache update: every decode step writes S slots at ``pos``.
        cache_k = cache_k.index_copy(2, pos, k)
        cache_v = cache_v.index_copy(2, pos, v)

        scores = torch.matmul(q, cache_k.transpose(-1, -2)) * self.scale
        # Query i (absolute position pos0+i) may attend to keys 0..pos0+i.
        q_pos = pos.unsqueeze(-1)  # (S, 1)
        k_pos = torch.arange(max_pos, device=x.device).unsqueeze(0)  # (1, max_pos)
        allowed = k_pos <= q_pos  # (S, max_pos)
        scores = scores.masked_fill(~allowed, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, cache_v)
        out = out.transpose(1, 2).reshape(b, s, h * d)
        return self.proj(out), cache_k, cache_v


class Block(nn.Module):
    def __init__(self, cfg: TinyGPTConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        hidden = int(cfg.mlp_ratio * cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, hidden)
        self.fc2 = nn.Linear(hidden, cfg.d_model)
        self.max_pos = cfg.max_pos

    def forward(
        self,
        x: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, ck, cv = self.attn(self.norm1(x), cache_k, cache_v, pos, self.max_pos)
        x = x + h
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x, ck, cv


class TinyGPT(nn.Module):
    """A ~4.3M parameter decoder-only transformer with a static KV cache."""

    def __init__(self, cfg: TinyGPTConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TinyGPTConfig()
        c = self.cfg
        self.tok_emb = nn.Embedding(c.vocab, c.d_model)
        self.pos_emb = nn.Embedding(c.max_pos, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.norm_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab, bias=False)
        # Weight tying keeps the parameter count honest for a small LM.
        self.head.weight = self.tok_emb.weight
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def make_cache(self, batch_size: int = 1, device: torch.device | None = None) -> KVCache:
        c = self.cfg
        device = device or next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        return [
            (
                torch.zeros(batch_size, c.n_head, c.max_pos, c.head_dim, device=device, dtype=dtype),
                torch.zeros(batch_size, c.n_head, c.max_pos, c.head_dim, device=device, dtype=dtype),
            )
            for _ in range(c.n_layer)
        ]

    def forward(
        self,
        tokens: torch.Tensor,
        cache: KVCache | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, KVCache]:
        b, s = tokens.shape
        if cache is None:
            cache = self.make_cache(b, tokens.device)
        pos = torch.arange(pos_offset, pos_offset + s, device=tokens.device)
        x = self.tok_emb(tokens) + self.pos_emb(pos).unsqueeze(0)
        new_cache: KVCache = []
        for block, (ck, cv) in zip(self.blocks, cache, strict=True):
            x, nck, ncv = block(x, ck, cv, pos)
            new_cache.append((nck, ncv))
        logits = self.head(self.norm_f(x))
        return logits, new_cache


def make_prefill_step(model: TinyGPT):
    """Return ``f(tokens, cache) -> (logits, cache)`` for teacher-forced prefill."""

    def prefill(tokens: torch.Tensor, cache: KVCache):
        return model(tokens, cache, pos_offset=0)

    return prefill


def make_decode_step(model: TinyGPT):
    """Return ``f(token, cache, pos) -> (logits, cache)`` for one token.

    The position arrives as a Python int for eager execution; use
    :func:`make_decode_step_tensor_pos` when the position must be traced by
    ``torch.compile``.
    """

    def decode(token: torch.Tensor, cache: KVCache, pos: int):
        return model(token, cache, pos_offset=int(pos))

    return decode


def make_decode_step_tensor_pos(model: TinyGPT):
    """Decode step whose position is a traced 0-d tensor (for compilation)."""

    def decode(token: torch.Tensor, cache: KVCache, pos_scalar: torch.Tensor):
        x = model.tok_emb(token) + model.pos_emb(pos_scalar.reshape(1)).unsqueeze(0)
        new_cache: KVCache = []
        for block, (ck, cv) in zip(model.blocks, cache, strict=True):
            x, nck, ncv = block(x, ck, cv, pos_scalar.reshape(1))
            new_cache.append((nck, ncv))
        logits = model.head(model.norm_f(x))
        return logits, new_cache

    return decode
