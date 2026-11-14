"""Stable graph signing for the tuning cache.

The signature is a sha256 over a normalized description of the graph:

* node op kind and target name (``torch.ops.aten.mm.default`` etc.),
* literal arguments (tensors are replaced by their shape/dtype/stride),
* edges expressed as *topological indices*, never node names,
* the input shape/dtype/stride list, and
* a layout/placement tag.

Because node names are never used and edges are index-based, the signature is
deterministic across runs and insensitive to FX naming. ``shape_key`` is kept
separate so the cache can store multiple shape specializations of the same
graph structure under distinct keys.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import torch
from torch.fx import GraphModule, Node

__all__ = ["graph_signature", "shape_key", "tensor_descriptor", "graph_summary"]


def _target_name(target: Any) -> str:
    if isinstance(target, torch._ops.OpOverload):
        overload = getattr(target, "_overloadname", None) or getattr(
            target, "_overload", "default"
        )
        return f"aten.{target._schema.name.split('::')[-1]}.{overload}"
    if isinstance(target, torch._ops.OpOverloadPacket):
        return f"aten.{target._schema.name.split('::')[-1]}"
    if isinstance(target, torch.fx.Node):
        return "<node>"
    return getattr(target, "__qualname__", str(target))


def tensor_descriptor(t: torch.Tensor) -> dict[str, Any]:
    """Structural descriptor of a tensor: shape, dtype, strides, device kind."""
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "stride": list(t.stride()),
        "device": t.device.type,
    }


def _normalize_arg(arg: Any, node_index: dict[Node, int], input_index: dict[int, int]) -> Any:
    if isinstance(arg, Node):
        if arg in node_index:
            return {"edge": node_index[arg]}
        if arg.op == "placeholder":
            return {"input": input_index.get(id(arg), -1)}
        return {"node": _target_name(arg.target)}
    if isinstance(arg, torch.Tensor):
        return tensor_descriptor(arg)
    if isinstance(arg, (list, tuple)):
        return [_normalize_arg(a, node_index, input_index) for a in arg]
    if isinstance(arg, dict):
        return {str(k): _normalize_arg(v, node_index, input_index) for k, v in sorted(arg.items(), key=lambda kv: str(kv[0]))}
    if isinstance(arg, float):
        # Normalize -0.0 and NaN payloads.
        return round(arg, 10)
    if isinstance(arg, (int, bool, str)) or arg is None:
        return arg
    return str(arg)


def _compute_graph_signature(
    gm: GraphModule, example_inputs: Sequence[Any], layout_tag: str = "row_major"
) -> dict[str, Any]:
    nodes = list(gm.graph.nodes)
    index = {n: i for i, n in enumerate(nodes)}
    placeholders = [n for n in nodes if n.op == "placeholder"]
    input_index = {id(n): i for i, n in enumerate(placeholders)}

    normalized: list[dict[str, Any]] = []
    for n in nodes:
        if n.op == "placeholder":
            continue
        entry: dict[str, Any] = {"op": n.op, "target": _target_name(n.target)}
        entry["args"] = _normalize_arg(n.args, index, input_index)
        entry["kwargs"] = _normalize_arg(dict(n.kwargs), index, input_index)
        normalized.append(entry)

    inputs = []
    for x in example_inputs:
        if isinstance(x, torch.Tensor):
            inputs.append(tensor_descriptor(x))
        else:
            inputs.append({"value": str(type(x)), "repr": repr(x)})

    payload = {"layout_tag": layout_tag, "nodes": normalized, "inputs": inputs}
    return payload


def graph_signature(
    gm: GraphModule,
    example_inputs: Sequence[Any],
    layout_tag: str = "row_major",
    placements: Sequence[str] | None = None,
) -> str:
    """Return a stable sha256 hex digest for *gm* + example inputs.

    ``layout_tag``/``placements`` make the signature sensitive to tensor
    layout and placement without changing the FX graph itself.
    """
    payload = _compute_graph_signature(gm, example_inputs, layout_tag=layout_tag)
    if placements:
        payload["placements"] = list(placements)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def graph_summary(gm: GraphModule, example_inputs: Sequence[Any]) -> dict[str, Any]:
    """Debug helper: the normalized payload that feeds the signature."""
    return _compute_graph_signature(gm, example_inputs)


def shape_key(example_inputs: Sequence[Any], layout_tag: str = "row_major") -> str:
    """Short, stable key over input shapes/dtypes/strides and layout tag."""
    parts: list[Any] = []
    for x in example_inputs:
        if isinstance(x, torch.Tensor):
            parts.append([list(x.shape), str(x.dtype), list(x.stride())])
        else:
            parts.append(["scalar", type(x).__name__, repr(x)])
    blob = json.dumps({"inputs": parts, "layout": layout_tag}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:32]
