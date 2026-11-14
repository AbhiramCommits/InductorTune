"""CLI smoke tests for every subcommand (fast flags, stubbed heavy work)."""

from __future__ import annotations

import json
from pathlib import Path

from inductortune import cli


def test_cli_env(capsys) -> None:
    assert cli.main(["env"]) == 0
    out = capsys.readouterr().out
    assert "exec_backend=" in out
    assert "triton" in out
    assert "device=" in out


def test_cli_tune_dry_run(capsys, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path)
    assert cli.main(["tune", "--op", "gemm", "--shape", "128x128x128", "--dry-run", "--smoke", "--no-cache"]) == 0
    out = capsys.readouterr().out
    assert "pruning funnel" in out
    assert "candidates ->" in out
    assert "top configs ranked by predicted ns" in out
    path = Path(cli.RUNS_DIR) / "tune_last.json"
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["candidates"] > data["legal"] > 0


def test_cli_tune_uses_cache(tmp_path, monkeypatch, capsys) -> None:
    db = tmp_path / "tune.db"
    monkeypatch.setenv("INDUCTORTUNE_CACHE", str(db))
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path)
    args = ["tune", "--op", "gemm", "--shape", "64x64x64", "--topk", "1", "--smoke"]
    assert cli.main(args) == 0
    first = capsys.readouterr().out
    assert "cache: MISS" in first
    assert cli.main(args) == 0
    second = capsys.readouterr().out
    assert "cache: HIT" in second


def test_cli_cache_subcommand(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("INDUCTORTUNE_CACHE", str(tmp_path / "cli.db"))
    assert cli.main(["cache", "--export", str(tmp_path / "export.json")]) == 0
    out = capsys.readouterr().out
    assert "entries" in out
    assert (tmp_path / "export.json").exists()


def test_cli_calibrate_smoke(monkeypatch, capsys, tmp_path) -> None:
    from inductortune import calibration

    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(
        calibration,
        "calibrate_host",
        lambda smoke=False, save=True: {
            "exec_backend": "sim",
            "theta": {"compute_eff": 1.0, "dma_eff": 1.0, "latency_scale": 1.0, "launch_scale": 1.0},
            "mape_pct": 1.0,
            "samples": [],
        },
    )
    assert cli.main(["calibrate", "--smoke"]) == 0
    out = capsys.readouterr().out
    assert "mape_pct" in out


def test_cli_e2e_smoke_stubbed(monkeypatch, capsys) -> None:
    from inductortune import e2e

    monkeypatch.setattr(e2e, "run_e2e", lambda smoke=False, steps=None: {"ok": True})
    assert cli.main(["e2e", "--smoke"]) == 0
    assert '"ok": true' in capsys.readouterr().out


def test_cli_report_stubbed(monkeypatch, capsys, tmp_path) -> None:
    from inductortune import report

    target = tmp_path / "RESULTS.md"
    target.write_text("# stub\n")
    monkeypatch.setattr(report, "render_report", lambda placement_only=False: target)
    assert cli.main(["report"]) == 0
    assert "wrote" in capsys.readouterr().out


def test_cli_report_placement_matrix(tmp_path, monkeypatch) -> None:
    from inductortune import report

    monkeypatch.setattr(report, "RUNS_DIR", tmp_path)
    (tmp_path / "placement_costs.json").write_text(
        json.dumps(
            {
                "matrix": {
                    "gemm_64x64x64": {
                        "hbm/row_major": {"measured_ns": 100.0, "predicted_ns": 90.0, "config": "x"}
                    }
                },
                "best_by_op": {"gemm_64x64x64": {"placement": "hbm/row_major", "measured_ns": 100.0, "config": "x"}},
            }
        )
    )
    assert cli.main(["report", "--placement"]) == 0
    assert "gemm_64x64x64" in (tmp_path / "placement_matrix.txt").read_text()


def test_cli_bench_smoke(capsys) -> None:
    assert cli.main(["bench", "--smoke", "--fast"]) == 0
    out = capsys.readouterr().out
    assert "graph signature:" in out
    assert "matched/lowered subgraphs:" in out
