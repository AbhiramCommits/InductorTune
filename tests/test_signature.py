"""Graph signature stability and sensitivity tests."""

from __future__ import annotations

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from inductortune.signature import graph_signature, shape_key


def _graph(fn, *inputs):
    return make_fx(fn, tracing_mode="real")(*inputs)


def test_signature_is_stable_across_captures() -> None:
    a = torch.randn(32, 32)
    b = torch.randn(32, 32)
    g1 = _graph(lambda x, y: torch.mm(x, y).relu(), a, b)
    g2 = _graph(lambda x, y: torch.mm(x, y).relu(), a, b)
    assert graph_signature(g1, [a, b]) == graph_signature(g2, [a, b])


def test_signature_is_insensitive_to_node_names() -> None:
    a = torch.randn(16, 16)
    b = torch.randn(16, 16)
    gm = _graph(lambda x, y: torch.mm(x, y).relu(), a, b)
    before = graph_signature(gm, [a, b])
    for i, node in enumerate(gm.graph.nodes):
        node.name = f"renamed_{i}"
    gm.recompile()
    after = graph_signature(gm, [a, b])
    assert before == after


def test_signature_and_shape_key_sensitive_to_shape() -> None:
    a = torch.randn(16, 16)
    b = torch.randn(16, 16)
    gm = _graph(lambda x, y: torch.mm(x, y), a, b)
    sig_small = graph_signature(gm, [a, b])
    key_small = shape_key([a, b])
    a2 = torch.randn(32, 16)
    b2 = torch.randn(16, 32)
    gm2 = _graph(lambda x, y: torch.mm(x, y), a2, b2)
    assert graph_signature(gm2, [a2, b2]) != sig_small
    assert shape_key([a2, b2]) != key_small


def test_signature_sensitive_to_layout_tag() -> None:
    a = torch.randn(8, 8)
    b = torch.randn(8, 8)
    gm = _graph(lambda x, y: torch.mm(x, y), a, b)
    assert graph_signature(gm, [a, b], layout_tag="row_major") != graph_signature(
        gm, [a, b], layout_tag="col_major"
    )


def test_signature_sensitive_to_placement() -> None:
    a = torch.randn(8, 8)
    b = torch.randn(8, 8)
    gm = _graph(lambda x, y: torch.mm(x, y), a, b)
    base = graph_signature(gm, [a, b])
    placed = graph_signature(gm, [a, b], placements=["on_chip_sram"])
    assert base != placed
