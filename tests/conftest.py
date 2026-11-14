"""Shared pytest configuration.

Keeps the suite fast: the compile backend selects the cost-model-best legal
config without benchmarking, and tests use temporary caches. The benchmark
paths themselves are exercised explicitly by the tuner/harness tests.
"""

from __future__ import annotations

import os

import pytest
import torch

os.environ.setdefault("INDUCTORTUNE_FORCE_PYTHON_SIM", "0")


@pytest.fixture(scope="session", autouse=True)
def fast_backend() -> None:
    import inductortune.backend as backend

    backend.configure_backend(top_k=1, warmup=0, iters=1, enabled=False, use_cache=False)
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def device() -> torch.device:
    return torch.device("cpu")


@pytest.fixture(scope="session")
def spec():
    from inductortune.accel_spec import SPECS

    return SPECS["cnm_v1"]


@pytest.fixture
def tmp_cache(tmp_path):
    from inductortune.cache import TuningCache

    cache = TuningCache(tmp_path / "tuning.db")
    yield cache
    cache.close()
