"""The test-week script must refuse to read the test fold without confirmation and refuse a second evaluation."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "score_test_week.py"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=ROOT)


def test_refuses_without_explicit_confirmation():
    r = run()
    assert r.returncode != 0 and "confirm-final-evaluation" in (r.stderr + r.stdout)


def test_refuses_to_run_twice_once_the_report_exists():
    assert (ROOT / "reports" / "test_week_evaluation.json").exists()
    r = run("--confirm-final-evaluation")
    assert r.returncode != 0 and "evaluated once" in (r.stderr + r.stdout)
