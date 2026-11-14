"""Run the test suite and ruff, then write runs/test_summary.json.

The README's "tests and CI" line is generated from this real artifact.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def main() -> int:
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    output = proc.stdout + proc.stderr
    last = [line for line in output.strip().splitlines() if "passed" in line or "failed" in line]
    summary = last[-1] if last else ""
    passed = int(re.search(r"(\d+) passed", summary).group(1)) if re.search(r"(\d+) passed", summary) else 0
    failed = int(re.search(r"(\d+) failed", summary).group(1)) if re.search(r"(\d+) failed", summary) else 0
    skipped = int(re.search(r"(\d+) skipped", summary).group(1)) if re.search(r"(\d+) skipped", summary) else 0
    duration = (
        float(re.search(r"in ([\d.]+)s", summary).group(1))
        if re.search(r"in ([\d.]+)s", summary)
        else time.time() - t0
    )
    ruff = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "."],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    payload = {
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "duration_s": duration,
        "ruff": "clean" if ruff.returncode == 0 else "failed",
        "pytest_exit_code": proc.returncode,
        "summary_line": summary,
        "ci_workflow": ".github/workflows/ci.yml",
        "ci_status": "workflow committed; not executed on GitHub from this host",
        "timestamp_unix": time.time(),
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "test_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0 if proc.returncode == 0 and ruff.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
