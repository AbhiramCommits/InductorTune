"""Embed `runs/RESULTS.md` into the README's Results section.

Guarantees the README and the generated report cannot drift apart.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
RESULTS = ROOT / "runs" / "RESULTS.md"
START = "<!-- RESULTS-START -->"
END = "<!-- RESULTS-END -->"


def main() -> int:
    if not RESULTS.exists():
        print("runs/RESULTS.md not found; run `python -m inductortune.cli report` first")
        return 1
    body = RESULTS.read_text()
    if body.startswith("# "):
        body = body.split("\n", 1)[1]
    text = README.read_text()
    if START not in text or END not in text:
        print("README markers missing")
        return 1
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    README.write_text(before + START + "\n" + body.strip() + "\n" + END + after)
    print(f"embedded {RESULTS} into {README} ({len(body)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
