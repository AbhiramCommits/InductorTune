"""Persistent tuning cache tests: hit/miss, invalidation, export, stats."""

from __future__ import annotations

import json

from inductortune.cache import TuningCache

ARGS = dict(
    graph_signature="sig-a",
    shape_key="shape-a",
    dtype="torch.float32",
    layout="row_major",
    spec_name="cnm_v1",
    exec_backend="sim",
    version="0.1.0",
)
PAYLOAD = {"best_config": {"block_m": 64, "block_n": 64, "block_k": 64}, "measured_ns": 123.0}


def _put(cache: TuningCache, **overrides):
    args = dict(ARGS)
    args.update(overrides)
    return cache.put(**args, payload=PAYLOAD, tuning_time_s=1.25)


def test_cache_miss_then_hit(tmp_cache) -> None:
    assert tmp_cache.get(**ARGS) is None
    entry = _put(tmp_cache)
    got = tmp_cache.get(**ARGS)
    assert got is not None
    assert got.key == entry.key
    assert got.payload["measured_ns"] == 123.0
    assert got.tuning_time_s == 1.25
    assert len(tmp_cache) == 1


def test_cache_invalidates_on_shape(tmp_cache) -> None:
    _put(tmp_cache)
    assert tmp_cache.get(**{**ARGS, "shape_key": "other"}) is None


def test_cache_invalidates_on_layout(tmp_cache) -> None:
    _put(tmp_cache)
    assert tmp_cache.get(**{**ARGS, "layout": "col_major"}) is None


def test_cache_invalidates_on_spec_and_backend(tmp_cache) -> None:
    _put(tmp_cache)
    assert tmp_cache.get(**{**ARGS, "spec_name": "other_spec"}) is None
    assert tmp_cache.get(**{**ARGS, "exec_backend": "cuda_triton"}) is None
    assert tmp_cache.get(**{**ARGS, "version": "9.9.9"}) is None


def test_cache_export_json_roundtrip(tmp_cache, tmp_path) -> None:
    _put(tmp_cache)
    out = tmp_cache.export_json(tmp_path / "cache.json")
    data = json.loads(out.read_text())
    assert len(data) == 1
    assert data[0]["payload"]["measured_ns"] == 123.0
    assert data[0]["graph_signature"] == "sig-a"


def test_cache_stats_and_clear(tmp_cache) -> None:
    _put(tmp_cache)
    _put(tmp_cache, shape_key="shape-b")
    stats = tmp_cache.stats()
    assert stats["entries"] == 2
    assert stats["total_tuning_seconds"] == 2.5
    assert tmp_cache.clear() == 2
    assert tmp_cache.stats()["entries"] == 0


def test_cache_in_memory_mode() -> None:
    cache = TuningCache(":memory:")
    assert cache.get(**ARGS) is None
    cache.put(**ARGS, payload=PAYLOAD, tuning_time_s=0.5)
    assert cache.get(**ARGS) is not None
