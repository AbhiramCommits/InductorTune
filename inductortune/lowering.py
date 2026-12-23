"""FX lowering registry and subgraph pattern matchers.

Three kernel template families are supported:

* :class:`GemmTemplate` — ``aten.mm`` / ``aten.addmm`` / ``aten.bmm`` /
  2-D ``aten.matmul``,
* :class:`AttentionTemplate` — ``aten.scaled_dot_product_attention`` and the
  classic ``matmul -> scale -> mask -> softmax -> matmul`` subgraph,
* :class:`ElementwiseTemplate` — maximal chains of pointwise ops.

Each template exposes ``name``, ``problem_size(match)``,
``search_space(spec, problem)``, ``triton_source(config)`` and
``torch_reference(config)`` (used for CPU/eager execution and benchmarking).
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
from torch.fx import GraphModule, Node

from inductortune.accel_spec import AcceleratorSpec
from inductortune.execute import run_attention, run_elementwise, run_gemm
from inductortune.kernels.attention_triton import attention_source
from inductortune.kernels.elementwise_triton import chain_source
from inductortune.kernels.gemm_triton import gemm_source
from inductortune.search_space import (
    KernelConfig,
    attention_space,
    elementwise_space,
    gemm_space,
)

__all__ = [
    "LoweringRegistry",
    "Template",
    "GemmTemplate",
    "AttentionTemplate",
    "ElementwiseTemplate",
    "Match",
    "REGISTRY",
    "match_graph",
    "POINTWISE_TARGETS",
]


def _target_name(target: Any) -> str:
    if isinstance(target, torch._ops.OpOverload):
        overload = getattr(target, "_overloadname", None) or "default"
        return f"aten.{target._schema.name.split('::')[-1]}.{overload}"
    return str(target)


def _meta(node: Node) -> Any:
    tm = node.meta.get("tensor_meta")
    if tm is None:
        tm = node.meta.get("val")
    return tm


def _shape(node: Node) -> tuple[int, ...]:
    tm = _meta(node)
    if tm is None:
        raise ValueError(f"node {node} has no tensor metadata; run ShapeProp first")
    shape = getattr(tm, "shape", None)
    if shape is None and isinstance(tm, torch.Tensor):
        shape = tm.shape
    return tuple(int(x) for x in shape)


def _dtype(node: Node) -> torch.dtype:
    tm = _meta(node)
    dtype = getattr(tm, "dtype", None)
    if dtype is None and isinstance(tm, torch.Tensor):
        dtype = tm.dtype
    return dtype or torch.float32


def _dtype_bytes(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


# --------------------------------------------------------------------------
# Templates
# --------------------------------------------------------------------------


class Template:
    """Base class for a tunable kernel template."""

    name = "template"
    op_kind = "gemm"

    def problem_size(self, match: Match) -> dict[str, Any]:  # pragma: no cover - abstract
        raise NotImplementedError

    def search_space(self, spec: AcceleratorSpec, problem: dict[str, Any]) -> list[KernelConfig]:
        raise NotImplementedError

    def triton_source(self, config: KernelConfig) -> str:  # pragma: no cover - abstract
        return ""

    def torch_reference(self, config: KernelConfig) -> Callable[..., torch.Tensor]:
        raise NotImplementedError

    def make_inputs(
        self, problem: dict[str, Any], device: torch.device
    ) -> tuple[torch.Tensor, ...]:  # pragma: no cover - abstract
        raise NotImplementedError

    def run_reference(
        self, config: KernelConfig, problem: dict[str, Any], tensors: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        return self.torch_reference(config)(*tensors)


class GemmTemplate(Template):
    name = "gemm"
    op_kind = "gemm"

    def problem_size(self, match: Match) -> dict[str, Any]:
        a, b = match.operands[-2], match.operands[-1]
        ashape, bshape = _shape(a), _shape(b)
        batch = int(math.prod(ashape[:-2])) if len(ashape) > 2 else 1
        return {
            "op": "gemm",
            "M": ashape[-2],
            "N": bshape[-1],
            "K": ashape[-1],
            "batch": batch,
            "dtype": str(_dtype(a)),
            "elem_bytes": _dtype_bytes(_dtype(a)),
        }

    def search_space(self, spec: AcceleratorSpec, problem: dict[str, Any]) -> list[KernelConfig]:
        return gemm_space(spec, problem["M"], problem["N"], problem["K"], problem["dtype"])

    def triton_source(self, config: KernelConfig) -> str:
        return gemm_source(config)

    def torch_reference(self, config: KernelConfig) -> Callable[..., torch.Tensor]:
        def run(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return run_gemm(a, b, config)

        return run

    def make_inputs(self, problem: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, ...]:
        m, n, k = problem["M"], problem["N"], problem["K"]
        batch = problem.get("batch", 1)
        dtype = getattr(torch, problem["dtype"].replace("torch.", ""))
        gen = torch.Generator(device=device).manual_seed(0)
        a = (
            torch.randn((batch, m, k), device=device, dtype=dtype, generator=gen)
            if batch > 1
            else torch.randn((m, k), device=device, dtype=dtype, generator=gen)
        )
        b = (
            torch.randn((batch, k, n), device=device, dtype=dtype, generator=gen)
            if batch > 1
            else torch.randn((k, n), device=device, dtype=dtype, generator=gen)
        )
        return a, b


class AttentionTemplate(Template):
    name = "attention"
    op_kind = "attention"

    def problem_size(self, match: Match) -> dict[str, Any]:
        q = match.operands[0]
        shape = _shape(q)
        if len(shape) == 3:
            b, h, s, d = 1, shape[0], shape[1], shape[2]
        elif len(shape) == 4:
            b, h, s, d = shape
        else:
            raise ValueError(f"attention operand must be 3-D or 4-D, got {shape}")
        problem = {
            "op": "attention",
            "B": b,
            "H": h,
            "S": s,
            "D": d,
            "dtype": str(_dtype(q)),
            "elem_bytes": _dtype_bytes(_dtype(q)),
            "causal": bool(match.extra.get("causal", False)),
        }
        # Decoding against a KV cache has far fewer queries than keys.
        kv_len = _shape(match.operands[1])[-2]
        if kv_len != s:
            problem["S_KV"] = kv_len
        return problem

    def search_space(self, spec: AcceleratorSpec, problem: dict[str, Any]) -> list[KernelConfig]:
        return attention_space(spec, problem["B"], problem["H"], problem["S"], problem["D"])

    def triton_source(self, config: KernelConfig) -> str:
        return attention_source(config)

    def torch_reference(self, config: KernelConfig) -> Callable[..., torch.Tensor]:
        scale = self._scale

        def run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None):
            real_mask = None if mask is not None and mask.numel() == 0 else mask
            return run_attention(
                q, k, v, real_mask, config, scale=scale, causal=bool(self._causal)
            )

        return run

    _scale: float | None = None
    _causal: bool = False

    def make_inputs(self, problem: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, ...]:
        b, h, s, d = problem["B"], problem["H"], problem["S"], problem["D"]
        dtype = getattr(torch, problem["dtype"].replace("torch.", ""))
        gen = torch.Generator(device=device).manual_seed(0)
        q = torch.randn((b, h, s, d), device=device, dtype=dtype, generator=gen)
        kv = problem.get("S_KV", s)
        k = torch.randn((b, h, kv, d), device=device, dtype=dtype, generator=gen)
        v = torch.randn((b, h, kv, d), device=device, dtype=dtype, generator=gen)
        return q, k, v


class ElementwiseTemplate(Template):
    name = "elementwise"
    op_kind = "elementwise"

    def problem_size(self, match: Match) -> dict[str, Any]:
        out_shape = _shape(match.output_node)
        numel = int(math.prod(out_shape))
        input_shapes = [_shape(n) for n in match.extra.get("tensor_inputs", [])]
        return {
            "op": "elementwise",
            "numel": numel,
            "shape": list(out_shape),
            "input_shapes": [list(s) for s in input_shapes],
            "n_inputs": max(1, len(input_shapes)),
            "n_ops": max(1, len(match.nodes)),
            "dtype": str(_dtype(match.output_node)),
            "elem_bytes": _dtype_bytes(_dtype(match.output_node)),
        }

    def search_space(self, spec: AcceleratorSpec, problem: dict[str, Any]) -> list[KernelConfig]:
        return elementwise_space(spec, problem["numel"], problem["dtype"])

    def triton_source(self, config: KernelConfig) -> str:
        header = f"# inductortune elementwise config: CHUNK={config.block_m}, num_warps={config.num_warps}\n"
        source = getattr(self._chain, "triton_source", None)
        return header + (source or "# no Triton kernel for this chain; it runs as PyTorch ops\n")

    def torch_reference(self, config: KernelConfig) -> Callable[..., torch.Tensor]:
        chain = self._chain
        if chain is None:  # pragma: no cover - defensive
            raise RuntimeError("elementwise template was not bound to a chain")

        def run(*tensors: torch.Tensor) -> torch.Tensor:
            return run_elementwise(chain, list(tensors), config)

        return run

    _chain: Callable[[Sequence[torch.Tensor]], torch.Tensor] | None = None

    def make_inputs(self, problem: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, ...]:
        dtype = getattr(torch, problem["dtype"].replace("torch.", ""))
        shapes = [tuple(s) for s in problem.get("input_shapes") or [problem["shape"]]]
        gen = torch.Generator(device=device).manual_seed(0)
        return tuple(torch.randn(s, device=device, dtype=dtype, generator=gen) for s in shapes)

    def run_reference(
        self, config: KernelConfig, problem: dict[str, Any], tensors: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        return self.torch_reference(config)(*tensors)


class LoweringRegistry:
    """Maps aten targets to tunable templates."""

    def __init__(self) -> None:
        self._by_target: dict[str, Template] = {}

    def register(self, targets: Sequence[str], template: Template) -> None:
        for target in targets:
            self._by_target[target] = template

    def lookup(self, target: Any) -> Template | None:
        return self._by_target.get(_target_name(target))

    def targets(self) -> dict[str, str]:
        return {k: v.name for k, v in self._by_target.items()}

    def __contains__(self, target: Any) -> bool:
        return _target_name(target) in self._by_target


REGISTRY = LoweringRegistry()
_GEMM = GemmTemplate()
_ATTN = AttentionTemplate()
_ELEMENTWISE = ElementwiseTemplate()

GEMM_TARGETS = (
    "aten.mm.default",
    "aten.addmm.default",
    "aten.bmm.default",
    "aten.matmul.default",
)
REGISTRY.register(GEMM_TARGETS, _GEMM)
REGISTRY.register(("aten.scaled_dot_product_attention.default",), _ATTN)

POINTWISE_TARGETS = frozenset(
    {
        "aten.add.Tensor",
        "aten.add.Scalar",
        "aten.mul.Tensor",
        "aten.mul.Scalar",
        "aten.sub.Tensor",
        "aten.sub.Scalar",
        "aten.div.Tensor",
        "aten.div.Scalar",
        "aten.gelu.default",
        "aten.gelu_backward.default",
        "aten.relu.default",
        "aten.sigmoid.default",
        "aten.tanh.default",
        "aten.neg.default",
        "aten.exp.default",
        "aten.rsqrt.default",
        "aten.pow.Tensor_Scalar",
        "aten.clamp.default",
        "aten.silu.default",
    }
)
REGISTRY.register(tuple(POINTWISE_TARGETS), _ELEMENTWISE)


@dataclass
class Match:
    """One matched subgraph."""

    template: Template
    output_node: Node
    operands: list[Node]
    nodes: list[Node] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def problem_size(self) -> dict[str, Any]:
        return self.template.problem_size(self)

    def describe(self) -> str:
        p = self.problem_size()
        if p["op"] == "gemm":
            shape = f"{p['M']}x{p['N']}x{p['K']}" + (
                f" batch={p['batch']}" if p.get("batch", 1) > 1 else ""
            )
        elif p["op"] == "attention":
            shape = f"B{p['B']}H{p['H']}S{p['S']}D{p['D']}"
        else:
            shape = f"numel={p['numel']} n_ops={p['n_ops']}"
        return f"{self.template.name}[{shape}] <- {_target_name(self.output_node.target)}"


# --------------------------------------------------------------------------
# Matchers
# --------------------------------------------------------------------------


def _args_and_kwargs(node: Node) -> tuple[list[Any], dict[str, Any]]:
    return list(node.args), dict(node.kwargs)


#: Backend-specific SDPA ops that ``make_fx`` leaves behind, with the positions of
#: ``attn_mask`` (None if keyword-only) and ``is_causal``. Each returns a tuple
#: whose first element is the attention output.
_SDPA_BACKENDS: dict[str, tuple[int | None, int]] = {
    "aten._scaled_dot_product_flash_attention_for_cpu.default": (None, 4),
    "aten._scaled_dot_product_flash_attention.default": (None, 4),
    "aten._scaled_dot_product_efficient_attention.default": (3, 6),
}


def _match_sdpa_backend(node: Node) -> Match | None:
    """Match a decomposed SDPA call whose only used output is the attention result."""
    args, kwargs = _args_and_kwargs(node)
    q, k, v = args[0], args[1], args[2]
    # The op returns a tuple; tracing leaves unused getitems for the other entries.
    if any(u.target is not operator.getitem for u in node.users):
        return None
    used = [u for u in node.users if u.users]
    if len(used) != 1 or used[0].args[1] != 0:
        return None
    if not all(isinstance(t, Node) for t in (q, k, v)):
        return None
    mask_pos, causal_pos = _SDPA_BACKENDS[_target_name(node.target)]
    mask = kwargs.get("attn_mask")
    if mask_pos is not None and len(args) > mask_pos:
        mask = args[mask_pos]
    dropout_pos = 3 if mask_pos is None else 5
    dropout = kwargs.get("dropout_p", args[dropout_pos] if len(args) > dropout_pos else 0.0)
    if dropout:
        return None
    causal = bool(kwargs.get("is_causal", args[causal_pos] if len(args) > causal_pos else False))
    scale = kwargs.get("scale")
    template = AttentionTemplate()
    template._scale = scale
    template._causal = causal
    return Match(
        template=template,
        output_node=used[0],
        operands=[q, k, v],
        nodes=[node, *node.users],
        extra={"mask": mask if isinstance(mask, Node) else None, "causal": causal, "scale": scale},
    )


def _match_sdpa(node: Node) -> Match | None:
    args, kwargs = _args_and_kwargs(node)
    if len(args) < 3:
        return None
    q, k, v = args[0], args[1], args[2]
    if not all(isinstance(t, Node) for t in (q, k, v)):
        return None
    mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
    is_causal = bool(kwargs.get("is_causal", args[5] if len(args) > 5 else False))
    scale = kwargs.get("scale", args[6] if len(args) > 6 else None)
    if kwargs.get("dropout_p", args[4] if len(args) > 4 else 0.0):
        return None
    template = AttentionTemplate()
    template._scale = scale
    template._causal = is_causal
    return Match(
        template=template,
        output_node=node,
        operands=[q, k, v],
        nodes=[node],
        extra={
            "mask": mask if isinstance(mask, Node) else None,
            "causal": is_causal,
            "scale": scale,
        },
    )


def _is_transpose(node: Node) -> bool:
    name = _target_name(node.target)
    return name in ("aten.transpose.int", "aten.t.default", "aten.permute.default")


def _unwrap_scalar(node: Node) -> float | None:
    for arg in node.args[1:]:
        if isinstance(arg, (int, float)):
            return float(arg)
        if isinstance(arg, Node) and arg.op == "get_attr":
            continue
    return None


MATMUL_TARGETS = ("aten.matmul.default", "aten.bmm.default", "aten.mm.default")
SHAPE_TARGETS = frozenset(
    {
        "aten.view.default",
        "aten._unsafe_view.default",
        "aten.reshape.default",
        "aten.expand.default",
        "aten.alias.default",
        "aten.clone.default",
        "aten.contiguous.default",
        "aten.transpose.int",
        "aten.permute.default",
    }
)


def _is_transpose_swap(node: Node) -> bool:
    name = _target_name(node.target)
    if name == "aten.transpose.int":
        dims = node.args[1:]
        return len(dims) == 2 and set(dims) == {-1, -2}
    if name == "aten.permute.default":
        dims = list(node.args[1]) if len(node.args) > 1 else []
        return len(dims) >= 2 and dims[-2:] == [-1, -2]
    return False


def _unwrap_transposed_key(node: Node) -> Node | None:
    """Follow shape ops from a QK operand back through the last-two-dim transpose."""
    cur = node
    guard = 0
    while guard < 12:
        guard += 1
        if _is_transpose_swap(cur):
            parent = cur.args[0]
            return parent if isinstance(parent, Node) else None
        if _target_name(cur.target) not in SHAPE_TARGETS:
            return None
        parent = cur.args[0]
        if not isinstance(parent, Node):
            return None
        cur = parent
    return None


def _forward_to_matmul(softmax: Node) -> tuple[Node, set[Node]] | None:
    """Follow shape ops after softmax until the single PV matmul."""
    collected: set[Node] = {softmax}
    frontier = [softmax]
    pv_nodes: list[Node] = []
    while frontier:
        cur = frontier.pop()
        for user in cur.users:
            if user in collected:
                continue
            name = _target_name(user.target)
            if name in MATMUL_TARGETS:
                first = user.args[0] if user.args else None
                if first is cur or first in collected:
                    pv_nodes.append(user)
                    collected.add(user)
                else:
                    return None
            elif name in SHAPE_TARGETS:
                collected.add(user)
                frontier.append(user)
            else:
                return None
    if len(pv_nodes) != 1:
        return None
    return pv_nodes[0], collected


def _match_manual_attention(node: Node) -> Match | None:
    """Match ``matmul(q, k^T) -> scale/mask -> softmax -> matmul(., v)``.

    Shape-only ops (views, expands, aliases) are allowed anywhere in the chain;
    the K operand is traced back through its last-two-dim transpose so the
    template always receives the un-transposed key.
    """
    softmax_targets = ("aten.softmax.int", "aten._softmax.default", "aten.softmax.default")
    if _target_name(node.target) not in softmax_targets:
        return None
    softmax = node
    forward = _forward_to_matmul(softmax)
    if forward is None:
        return None
    pv, forward_nodes = forward
    pv_args = list(pv.args)
    if len(pv_args) < 2 or not isinstance(pv_args[1], Node):
        return None
    v = pv_args[1]

    # Walk backwards through scale / mask / shape ops to the QK matmul.
    scale = 1.0
    mask: Node | None = None
    invert_mask = False
    cur = softmax.args[0]
    scores = cur
    if not isinstance(cur, Node):
        return None
    backward_nodes: list[Node] = []
    guard = 0
    while guard < 12:
        guard += 1
        name = _target_name(cur.target)
        if name in MATMUL_TARGETS:
            break
        if name in ("aten.mul.Tensor", "aten.mul.Scalar"):
            factor = _unwrap_scalar(cur)
            scale *= factor if factor is not None else 1.0
            backward_nodes.append(cur)
            cur = cur.args[0]
        elif name in ("aten.div.Tensor", "aten.div.Scalar"):
            factor = _unwrap_scalar(cur)
            scale /= factor if factor not in (None, 0) else 1.0
            backward_nodes.append(cur)
            cur = cur.args[0]
        elif name == "aten.masked_fill.Scalar":
            fill = cur.args[2] if len(cur.args) > 2 else cur.kwargs.get("value", 0.0)
            if not (isinstance(fill, (int, float)) and fill <= -1e30):
                return None
            cond = cur.args[1]
            if not isinstance(cond, Node):
                return None
            mask = cond
            invert_mask = True
            backward_nodes.append(cur)
            cur = cur.args[0]
        elif name == "aten.add.Tensor":
            other = cur.args[1]
            if not isinstance(other, Node):
                return None
            mask = other
            invert_mask = False
            backward_nodes.append(cur)
            cur = cur.args[0]
        elif name in SHAPE_TARGETS:
            backward_nodes.append(cur)
            cur = cur.args[0]
        else:
            return None
        if not isinstance(cur, Node):
            return None
    if _target_name(cur.target) not in MATMUL_TARGETS:
        return None
    qk = cur
    qk_args = list(qk.args)
    if len(qk_args) < 2 or not isinstance(qk_args[0], Node) or not isinstance(qk_args[1], Node):
        return None
    q = qk_args[0]
    k = _unwrap_transposed_key(qk_args[1])
    if k is None:
        return None
    try:
        if len(_shape(q)) not in (3, 4) or len(_shape(k)) not in (3, 4):
            return None
    except Exception:
        return None

    chain_nodes = [qk, *backward_nodes, *sorted(forward_nodes - {softmax}, key=lambda n: len(n.users))]
    allowed_users = set(chain_nodes) | {softmax, pv}
    for n in [*backward_nodes, qk]:
        for user in n.users:
            if user not in allowed_users:
                return None
    for n in forward_nodes - {pv}:
        for user in n.users:
            if user not in forward_nodes:
                return None

    template = AttentionTemplate()
    template._scale = scale
    template._causal = False
    return Match(
        template=template,
        output_node=pv,
        operands=[q, k, v],
        nodes=list(dict.fromkeys([*backward_nodes, qk, *sorted(forward_nodes)])),
        extra={
            "mask": mask,
            "invert_mask": invert_mask,
            "causal": False,
            "scale": scale,
            "manual": True,
            "scores_shape": list(_shape(scores)),
            "output_shape": list(_shape(pv)),
        },
    )


def _match_gemm(node: Node) -> Match | None:
    name = _target_name(node.target)
    args = list(node.args)
    if name == "aten.mm.default":
        if len(args) < 2:
            return None
        a, b = args[0], args[1]
        return Match(_GEMM, node, [a, b], [node], {"variant": "mm", "bias": None})
    if name == "aten.addmm.default":
        if len(args) < 3:
            return None
        bias, a, b = args[0], args[1], args[2]
        beta = float(node.kwargs.get("beta", args[3] if len(args) > 3 else 1.0))
        alpha = float(node.kwargs.get("alpha", args[4] if len(args) > 4 else 1.0))
        return Match(
            _GEMM, node, [bias, a, b], [node], {"variant": "addmm", "beta": beta, "alpha": alpha}
        )
    if name == "aten.bmm.default":
        if len(args) < 2:
            return None
        a, b = args[0], args[1]
        return Match(_GEMM, node, [a, b], [node], {"variant": "bmm", "bias": None})
    if name == "aten.matmul.default" and len(args) >= 2:
        try:
            if len(_shape(args[0])) != 2 or len(_shape(args[1])) != 2:
                return None
        except Exception:
            return None
        a, b = args[0], args[1]
        return Match(_GEMM, node, [a, b], [node], {"variant": "mm", "bias": None})
    return None


def _tensor_inputs(node: Node) -> list[Node]:
    out: list[Node] = []

    def visit(value: Any) -> None:
        if isinstance(value, Node):
            out.append(value)
        elif isinstance(value, (list, tuple)):
            for v in value:
                visit(v)

    visit(node.args)
    visit(node.kwargs)
    return out


def _match_elementwise_chain(node: Node) -> Match | None:
    """Build the maximal pointwise chain starting at ``node``."""
    if _target_name(node.target) not in POINTWISE_TARGETS:
        return None
    chain: list[Node] = []
    cur: Node | None = node
    while cur is not None and _target_name(cur.target) in POINTWISE_TARGETS:
        chain.append(cur)
        users = list(cur.users)
        if len(users) != 1:
            cur = None
            break
        nxt = users[0]
        if _target_name(nxt.target) not in POINTWISE_TARGETS:
            break
        # The next node must take this node as its first tensor operand.
        tinputs = _tensor_inputs(nxt)
        if not tinputs or tinputs[0] is not cur:
            break
        cur = nxt
    output = chain[-1]
    if output is node and len(chain) == 1:
        # A lone pointwise node is still a legal chain; keep it only when its
        # parent is not pointwise (avoid matching the tail of a longer chain).
        parents = [n for n in _tensor_inputs(node) if _target_name(n.target) in POINTWISE_TARGETS]
        if parents:
            return None
    external: list[Node] = []
    for n in chain:
        for inp in _tensor_inputs(n):
            if inp not in chain and inp not in external:
                external.append(inp)
    if not external or len(chain) > 32:
        return None
    # Intermediate nodes must not be used outside the chain.
    for n in chain[:-1]:
        for user in n.users:
            if user not in chain:
                return None
    if output.meta.get("tensor_meta") is None and output.meta.get("val") is None:
        return None
    return Match(
        template=ElementwiseTemplate(),
        output_node=output,
        operands=external,
        nodes=chain,
        extra={"tensor_inputs": external, "chain_nodes": chain},
    )


def match_graph(gm: GraphModule, example_inputs: Sequence[Any] | None = None) -> list[Match]:
    """Find every tunable subgraph in ``gm``.

    Attention is matched first (it owns a five-node chain), then GEMM, then
    maximal elementwise chains over the remaining nodes.
    """
    del example_inputs
    claimed: set[Node] = set()
    matches: list[Match] = []

    nodes = list(gm.graph.nodes)
    for node in nodes:
        if node.op != "call_function" or node in claimed:
            continue
        match: Match | None = None
        if _target_name(node.target) == "aten.scaled_dot_product_attention.default":
            match = _match_sdpa(node)
        elif _target_name(node.target) in _SDPA_BACKENDS:
            match = _match_sdpa_backend(node)
        elif _target_name(node.target) in (
            "aten.softmax.int",
            "aten._softmax.default",
            "aten.softmax.default",
        ):
            match = _match_manual_attention(node)
        if match is not None:
            if any(n in claimed for n in match.nodes):
                continue
            if not all(isinstance(n, Node) for n in match.operands):
                continue
            claimed.update(match.nodes)
            matches.append(match)

    for node in nodes:
        if node.op != "call_function" or node in claimed:
            continue
        match = _match_gemm(node)
        if match is None:
            continue
        claimed.add(node)
        matches.append(match)

    for node in nodes:
        if node.op != "call_function" or node in claimed:
            continue
        match = _match_elementwise_chain(node)
        if match is None:
            continue
        if any(n in claimed for n in match.nodes):
            continue
        claimed.update(match.nodes)
        matches.append(match)

    return matches


def bind_chain(submodule: GraphModule) -> Callable[[Sequence[torch.Tensor]], torch.Tensor]:
    """Wrap a pointwise graph as a callable that also carries its Triton source."""

    def chain_fn(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
        return submodule(*tensors)

    chain_fn.triton_source = chain_source(submodule)  # type: ignore[attr-defined]
    return chain_fn


def chain_from_function(fn: Callable[..., torch.Tensor], *example: torch.Tensor):
    """Build a chain from a Python function, as the matcher would from its graph."""
    from torch.fx.experimental.proxy_tensor import make_fx

    return bind_chain(make_fx(fn)(*example))


def build_chain_module(gm: GraphModule, match: Match) -> Callable[[Sequence[torch.Tensor]], torch.Tensor]:
    """Compile a pointwise chain into a standalone callable over its inputs."""
    from torch.fx import Graph

    chain = match.extra["chain_nodes"]
    external = match.extra["tensor_inputs"]
    new_graph = Graph()
    env: dict[Node, Node] = {}
    for i, inp in enumerate(external):
        ph = new_graph.placeholder(f"in_{i}")
        ph.meta = dict(inp.meta)
        env[inp] = ph
    for n in chain:
        args = _replace_nodes(n.args, env)
        kwargs = _replace_nodes(n.kwargs, env)
        new_node = new_graph.call_function(n.target, args, kwargs)
        new_node.meta = dict(n.meta)
        env[n] = new_node
    new_graph.output(env[match.output_node])
    submodule = GraphModule(gm, new_graph)
    submodule.eval()
    for p in submodule.parameters():
        p.requires_grad_(False)
    return bind_chain(submodule)


def _replace_nodes(value: Any, env: dict[Node, Node]) -> Any:
    if isinstance(value, Node):
        return env[value]
    if isinstance(value, (list, tuple)):
        return type(value)(_replace_nodes(v, env) for v in value)
    if isinstance(value, dict):
        return {k: _replace_nodes(v, env) for k, v in value.items()}
    return value
