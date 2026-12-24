"""Integration with Inductor's autotuning decision path and Triton autotune.

Two mechanisms:

``install_inductor_hooks``
    Wraps ``torch._inductor.select_algorithm.autotune_select_algorithm`` (the
    function every GEMM choice list flows through). Before Inductor benchmarks
    anything, the wrapper parses candidate tile configs, applies the scratchpad
    legality rules, ranks the survivors with InductorTune's cost model and
    truncates the list to the top-K. The original function is then called with
    the reduced list. Installation is version-guarded: if the installed torch
    does not expose the expected internals, a documented no-op shim is used and
    a warning is logged instead of crashing.

``PlacementAwareAutotuner``
    A drop-in wrapper over ``triton.autotune`` that applies the same
    prune -> rank -> top-K procedure to a user config list, benchmarks only the
    survivors and writes the winner to the persistent cache.
"""

from __future__ import annotations

import functools
import logging
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

from inductortune import __version__
from inductortune.accel_spec import SPECS, AcceleratorSpec
from inductortune.cache import TuningCache
from inductortune.cost_model import simulate
from inductortune.env import EXEC_TARGET, TRITON_AVAILABLE
from inductortune.harness import benchmark_topk
from inductortune.legality import PruneReport, prune
from inductortune.search_space import KernelConfig

__all__ = [
    "HookStats",
    "install_inductor_hooks",
    "uninstall_inductor_hooks",
    "hooks_installed",
    "PlacementAwareAutotuner",
    "parse_choice_config",
]

log = logging.getLogger("inductortune.hooks")

_BLOCK_RE = re.compile(r"BLOCK_([MNK])\s*[=:]\s*(\d+)")
_WARP_RE = re.compile(r"num_warps\s*[=:]\s*(\d+)")
_STAGE_RE = re.compile(r"num_stages\s*[=:]\s*(\d+)")


@dataclass
class HookStats:
    installed: bool = False
    version_guard: str = "ok"
    prune_events: int = 0
    choices_seen: int = 0
    choices_kept: int = 0
    choices_skipped: int = 0
    unparsed_choice_lists: int = 0
    problems_seen: list[dict[str, Any]] = field(default_factory=list)
    install_count: int = 0
    uninstall_count: int = 0
    warnings: list[str] = field(default_factory=list)
    total_inductor_tuning_s: float = 0.0

    def reset(self) -> None:
        self.__init__()  # type: ignore[misc]

    def to_dict(self) -> dict[str, Any]:
        return {
            "installed": self.installed,
            "version_guard": self.version_guard,
            "prune_events": self.prune_events,
            "choices_seen": self.choices_seen,
            "choices_kept": self.choices_kept,
            "choices_skipped": self.choices_skipped,
            "unparsed_choice_lists": self.unparsed_choice_lists,
            "problems_seen": self.problems_seen,
            "install_count": self.install_count,
            "uninstall_count": self.uninstall_count,
            "warnings": self.warnings,
            "total_inductor_tuning_s": round(self.total_inductor_tuning_s, 6),
        }


STATS = HookStats()
_ORIGINAL: dict[str, Callable[..., Any]] = {}
_PATCHED_MODULES: list[Any] = []
_SPEC: AcceleratorSpec = SPECS["cnm_v1"]
_TOP_K = 8


def hooks_installed() -> bool:
    return bool(_PATCHED_MODULES)


def parse_choice_config(choice: Any) -> KernelConfig | None:
    """Best-effort extraction of tile parameters from an Inductor ChoiceCaller."""
    config = getattr(choice, "config", None)
    kwargs: dict[str, Any] = {}
    if config is not None:
        kwargs = dict(getattr(config, "kwargs", {}) or {})
    name = getattr(choice, "name", "")
    if isinstance(name, str):
        for key, value in _BLOCK_RE.findall(name):
            kwargs.setdefault(f"BLOCK_{key}", int(value))
    if not {"BLOCK_M", "BLOCK_N", "BLOCK_K"} <= set(kwargs):
        return None
    warps = kwargs.get("num_warps") or getattr(config, "num_warps", None)
    stages = kwargs.get("num_stages") or getattr(config, "num_stages", None)
    if warps is None and isinstance(name, str):
        m = _WARP_RE.search(name)
        warps = int(m.group(1)) if m else None
    if stages is None and isinstance(name, str):
        m = _STAGE_RE.search(name)
        stages = int(m.group(1)) if m else None
    return KernelConfig(
        block_m=int(kwargs["BLOCK_M"]),
        block_n=int(kwargs["BLOCK_N"]),
        block_k=int(kwargs["BLOCK_K"]),
        group_m=int(kwargs.get("GROUP_M", 8)),
        num_warps=int(warps or 4),
        num_stages=int(stages or 2),
        grid_mapping=str(kwargs.get("GRID_MAPPING", "swizzle_grouped")),
        load_style=(
            kwargs.get("LOAD_STYLE")
            if kwargs.get("LOAD_STYLE") in ("dma_bulk", "dma_double_buffered", "streaming")
            else "dma_bulk"
        ),
    )


def _problem_from_inductor(input_nodes: Sequence[Any], layout: Any) -> dict[str, Any] | None:
    try:
        dtype = str(layout.dtype).replace("torch.", "")
        size = list(layout.size)
        if len(size) < 2 or len(input_nodes) < 2:
            return None
        m, n = int(size[0]), int(size[1])
        k = int(input_nodes[1].get_size()[0])
        if k <= 0 or m <= 0 or n <= 0:
            return None
        return {
            "op": "gemm",
            "M": m,
            "N": n,
            "K": k,
            "batch": 1,
            "dtype": f"torch.{dtype}",
            "elem_bytes": 4 if "32" in dtype else 2,
        }
    except Exception:
        return None


def _filter_choices(
    choices: list[Any], problem: dict[str, Any], top_k: int
) -> tuple[list[Any], PruneReport | None]:
    parsed: list[tuple[Any, KernelConfig]] = []
    for choice in choices:
        cfg = parse_choice_config(choice)
        if cfg is None:
            return choices, None
        parsed.append((choice, cfg))
    configs = [cfg for _, cfg in parsed]
    survivors, report = prune(configs, _SPEC, problem)
    if not survivors:
        return choices, report
    survivor_keys = {c.key for c in survivors}
    ranked_cfgs = sorted(
        survivors, key=lambda c: simulate(c, problem, _SPEC).total_ns
    )[: max(1, top_k)]
    keep_keys = {c.key for c in ranked_cfgs}
    kept = [choice for choice, cfg in parsed if cfg.key in keep_keys and cfg.key in survivor_keys]
    if not kept:  # never remove the only legal choice
        kept = [choices[0]]
    return kept, report


def _wrap_selector_call(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapper(
        self: Any,
        name: str,
        choices: list[Any],
        input_nodes: Any,
        layout: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if not isinstance(choices, list) or not choices:
            return original(self, name, choices, input_nodes, layout, *args, **kwargs)
        STATS.choices_seen += len(choices)
        problem = _problem_from_inductor(input_nodes or [], layout)
        start = time.perf_counter()
        if problem is not None and len(choices) > 1:
            kept, report = _filter_choices(choices, problem, _TOP_K)
            if report is None:
                STATS.unparsed_choice_lists += 1
                STATS.choices_kept += len(choices)
            else:
                STATS.choices_kept += len(kept)
                if len(kept) < len(choices):
                    STATS.prune_events += 1
                    STATS.choices_skipped += len(choices) - len(kept)
                    STATS.problems_seen.append(problem)
                    if len(STATS.problems_seen) > 32:
                        STATS.problems_seen = STATS.problems_seen[-32:]
                choices = kept
        else:
            STATS.choices_kept += len(choices)
        result = original(self, name, choices, input_nodes, layout, *args, **kwargs)
        STATS.total_inductor_tuning_s += time.perf_counter() - start
        return result

    return wrapper


def install_inductor_hooks(
    spec: AcceleratorSpec | None = None, cache: TuningCache | None = None, top_k: int = 8
) -> None:
    """Install the choice-ranking hook (idempotent)."""
    global _SPEC, _TOP_K
    del cache  # reserved for per-choice cache writes
    if hooks_installed():
        return
    spec = spec or SPECS["cnm_v1"]
    _SPEC = spec
    _TOP_K = max(1, int(top_k))
    try:
        import inspect

        import torch._inductor.select_algorithm as sa

        selector_cls = getattr(sa, "AlgorithmSelectorCache", None)
        if selector_cls is None or "__call__" not in vars(selector_cls):
            raise RuntimeError("torch._inductor.select_algorithm.AlgorithmSelectorCache missing")
        params = inspect.signature(selector_cls.__call__).parameters
        if not {"name", "choices", "input_nodes", "layout"} <= set(params):
            raise RuntimeError(
                "AlgorithmSelectorCache.__call__ signature differs from the supported torch version"
            )
        original_call = selector_cls.__call__
        selector_cls.__call__ = _wrap_selector_call(original_call)
        _ORIGINAL["selector_cls"] = original_call
        _PATCHED_MODULES.append(selector_cls)
        # Keep a reference to the documented entry point for the version guard.
        _ORIGINAL["entrypoint"] = getattr(sa, "autotune_select_algorithm", None)
        STATS.installed = True
        STATS.version_guard = "ok"
        STATS.install_count += 1
    except Exception as exc:  # pragma: no cover - depends on torch internals
        STATS.version_guard = f"fallback shim: {type(exc).__name__}: {exc}"
        STATS.warnings.append(
            "Inductor autotune hook unavailable; using documented no-op shim "
            f"({type(exc).__name__}: {exc})"
        )
        STATS.installed = False
        log.warning("InductorTune: %s", STATS.warnings[-1])


def uninstall_inductor_hooks() -> None:
    """Restore every patched function (idempotent)."""
    if not _PATCHED_MODULES:
        return
    for item in _PATCHED_MODULES:
        original = _ORIGINAL.get("selector_cls")
        if original is not None and isinstance(item, type):
            try:
                item.__call__ = original
            except Exception:  # pragma: no cover
                pass
    _PATCHED_MODULES.clear()
    _ORIGINAL.clear()
    STATS.installed = False
    STATS.uninstall_count += 1


@contextmanager
def _hook_context(
    spec: AcceleratorSpec | None = None, cache: TuningCache | None = None, top_k: int = 8
) -> Iterator[HookStats]:
    install_inductor_hooks(spec=spec, cache=cache, top_k=top_k)
    try:
        yield STATS
    finally:
        uninstall_inductor_hooks()


# Re-export the context manager under the documented public name.
install_hooks_context = _hook_context


class PlacementAwareAutotuner:
    """Prune -> rank -> benchmark top-K wrapper around a config list."""

    def __init__(
        self,
        configs: Sequence[KernelConfig],
        problem: dict[str, Any],
        *,
        spec: AcceleratorSpec | None = None,
        top_k: int = 8,
        warmup: int = 1,
        iters: int = 3,
        cache: TuningCache | None = None,
        placements: Any = None,
        key: str = "",
    ) -> None:
        self.configs = list(configs)
        self.problem = dict(problem)
        self.spec = spec or SPECS["cnm_v1"]
        self.top_k = max(1, int(top_k))
        self.warmup = warmup
        self.iters = iters
        self.cache = cache
        self.placements = placements
        self.key = key
        self.report: PruneReport | None = None
        self.ranked: list[KernelConfig] = []
        self.skipped = 0
        self.best_config: KernelConfig | None = None
        self.result = None

    def filter_and_rank(self, configs: Sequence[KernelConfig] | None = None) -> list[KernelConfig]:
        """Apply legality pruning and cost-model ordering."""
        space = list(configs if configs is not None else self.configs)
        survivors, report = prune(space, self.spec, self.problem)
        self.ranked = sorted(
            survivors, key=lambda c: simulate(c, self.problem, self.spec, placements=self.placements).total_ns
        )
        self.report = report
        self.skipped = report.eliminated
        return self.ranked

    def tune(self, runner: Callable[[KernelConfig], Callable[[], Any]], baseline: Callable[[], Any], baseline_name: str = "baseline"):
        ranked = self.filter_and_rank()
        if not ranked:
            raise RuntimeError("no legal configs after pruning")
        result = benchmark_topk(
            ranked,
            problem=self.problem,
            spec=self.spec,
            runner=runner,
            baseline=baseline,
            baseline_name=baseline_name,
            top_k=self.top_k,
            warmup=self.warmup,
            iters=self.iters,
            placements=self.placements,
        )
        result.candidates = self.report.total if self.report else len(self.configs)
        result.legal = self.report.legal if self.report else len(ranked)
        result.prune_report = self.report or result.prune_report
        result.extra["skipped_by_pruning"] = self.skipped
        self.result = result
        self.best_config = result.best_config
        if self.cache is not None and self.key:
            self.cache.put(
                self.key,
                str(self.problem.get("shape_key", "")),
                self.problem.get("dtype", "float32"),
                str(self.placements) if self.placements else "row_major",
                self.spec.name,
                EXEC_TARGET,
                __version__,
                payload=result.to_dict(),
                tuning_time_s=result.tuning_time_s,
            )
        return result

    def triton_configs(self) -> list[Any]:
        """Convert the legal, ranked configs into ``triton.Config`` objects."""
        if not TRITON_AVAILABLE:  # pragma: no cover - CUDA only
            return []
        import triton

        return [
            triton.Config(
                {
                    "BLOCK_M": c.block_m,
                    "BLOCK_N": c.block_n,
                    "BLOCK_K": c.block_k,
                    "GROUP_M": c.group_m,
                },
                num_warps=c.num_warps,
                num_stages=c.num_stages,
            )
            for c in self.filter_and_rank()
        ]

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Decorator form: use as ``triton.autotune`` on the CUDA path."""
        ranked = self.filter_and_rank()
        # ``triton.autotune`` only takes kernels made with ``triton.jit``.
        if TRITON_AVAILABLE and hasattr(fn, "arg_names"):  # pragma: no cover - CUDA only
            import triton

            cfgs = self.triton_configs()
            if not cfgs:
                return fn
            return triton.autotune(configs=cfgs, key=[self.key or "M"])(fn)
        wrapped = fn
        wrapped.inductortune_autotuner = self  # type: ignore[attr-defined]
        wrapped.inductortune_ranked_configs = ranked  # type: ignore[attr-defined]
        wrapped.inductortune_skipped = self.skipped  # type: ignore[attr-defined]
        return wrapped
