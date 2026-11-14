"""Accelerator spec and environment-detection tests."""

from __future__ import annotations

import json

import torch

from inductortune import EXEC_BACKEND, SPECS, AcceleratorSpec
from inductortune.accel_spec import load_spec
from inductortune.env import capabilities, capability_banner


def test_default_spec_values() -> None:
    spec = SPECS["cnm_v1"]
    assert spec.num_cores == 16
    assert spec.sram_bytes_per_core == 256 * 1024
    assert spec.dma_bandwidth_gbps == 512
    assert spec.hbm_bandwidth_gbps == 1024
    assert spec.peak_flops_tflops == 64
    assert spec.dma_latency_ns == 600
    assert spec.launch_overhead_ns == 2500
    assert spec.vector_width == 64
    assert spec.min_dma_burst_bytes == 512
    assert spec.num_sram_banks == 8


def test_spec_json_roundtrip(tmp_path) -> None:
    spec = AcceleratorSpec(name="test", num_cores=4, dma_bandwidth_gbps=123.5)
    path = spec.save(tmp_path / "spec.json")
    loaded = AcceleratorSpec.from_json(path)
    assert loaded == spec


def test_spec_yaml_roundtrip(tmp_path) -> None:
    path = tmp_path / "spec.yaml"
    path.write_text("name: yamlspec\nnum_cores: 8\nsram_bytes_per_core: 131072\npriority: 3\n")
    loaded = AcceleratorSpec.from_yaml(path)
    assert loaded.name == "yamlspec"
    assert loaded.num_cores == 8
    assert loaded.extra["priority"] == 3


def test_spec_file_on_disk_is_valid() -> None:
    spec = load_spec("cnm_v1")
    data = json.loads((tmp_path_spec_path()).read_text())
    assert data["name"] == "cnm_v1"
    assert spec.sram_bytes_per_core == data["sram_bytes_per_core"]


def tmp_path_spec_path():
    from inductortune.accel_spec import DEFAULT_SPEC_FILE

    assert DEFAULT_SPEC_FILE.exists()
    return DEFAULT_SPEC_FILE


def test_exec_backend_matches_capabilities() -> None:
    expected = "cuda_triton" if torch.cuda.is_available() else "sim"
    if expected == "cuda_triton":
        from inductortune.env import TRITON_AVAILABLE

        expected = "cuda_triton" if TRITON_AVAILABLE else "sim"
    assert EXEC_BACKEND == expected
    caps = capabilities()
    assert caps.exec_backend == EXEC_BACKEND
    assert caps.torch_version


def test_capability_banner_mentions_backend() -> None:
    banner = capability_banner()
    assert "exec_backend=" in banner
    assert EXEC_BACKEND in banner
    assert "torch" in banner
    assert "device=" in banner
