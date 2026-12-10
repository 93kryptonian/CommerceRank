"""Fail on NEW mypy errors only (operating agreement: "mypy on src: no new errors"; pre-existing ones are accepted).

    uv run python scripts/check_mypy_baseline.py                 # compare `mypy src` with configs/mypy_baseline.txt
    uv run python scripts/check_mypy_baseline.py --update        # rewrite the baseline (only after fixing errors)

An error is identified by file, error code and message, without the line number, so unrelated edits that shift lines do not
count as new errors. Errors that disappear are reported so the baseline can shrink; they never fail the check.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "mypy_baseline.txt"
LINE = re.compile(r"^(?P<file>[^:]+\.py):\d+(?::\d+)?: error: (?P<msg>.*?)(?:\s+\[(?P<code>[\w-]+)\])?$")


def current() -> Counter[str]:
    out = subprocess.run([sys.executable, "-m", "mypy", "src", "--no-error-summary", "--no-pretty"],
                         capture_output=True, text=True, cwd=ROOT).stdout  # fmt: skip
    keys = [
        f"{m['file']} [{m['code'] or '-'}] {m['msg']}" for line in out.splitlines() if (m := LINE.match(line.strip()))
    ]
    return Counter(keys)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    a = ap.parse_args(argv)
    now = current()
    if a.update:
        BASELINE.write_text("# mypy errors accepted as pre-existing (file [code] message); regenerate with --update\n"
                            + "".join(f"{k}\n" for k in sorted(now.elements())))  # fmt: skip
        print(f"baseline written: {sum(now.values())} errors")
        return 0
    base = Counter(line for line in BASELINE.read_text().splitlines() if line and not line.startswith("#"))
    new, fixed = now - base, base - now
    for k in sorted(new.elements()):
        print("NEW", k)
    print(
        f"mypy: {sum(now.values())} errors, baseline {sum(base.values())}, new {sum(new.values())}, fixed {sum(fixed.values())}"
    )
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
