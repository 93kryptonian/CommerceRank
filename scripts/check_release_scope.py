"""Release-scope and secret check for what git would publish. Standard library only; needs no dataset, so it runs in CI.

    uv run python scripts/check_release_scope.py              # tracked files (git ls-files) + staged files
    uv run python scripts/check_release_scope.py --history    # also every blob reachable from the given refs (default: HEAD)

Fails (exit 1) when a published path is excluded by the operating agreement (datasets, private stores, model binaries,
experiment artifacts, internal_docs/, the Phase 0 audit drafts, reports/demo_v2.md, .env files) or when a file contains
something that looks like a credential (private keys, cloud/GitHub/Slack/Render tokens, a filled-in COMMERCERANK_*_KEY,
generic secret assignments). Prints paths and rule names only, never the matched value.

This is a pattern check, not proof of absence. The data-dependent identifier scan (real customer ids, postal codes, legacy
pseudonyms) is scripts/scan_identifiers.py, which needs the private dataset and therefore runs locally, not in CI.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PATHS = [
    (re.compile(r"^internal_docs/"), "owner's private material"),
    (re.compile(r"^data/"), "dataset"),
    (re.compile(r"^artifacts/"), "private store, model binary or experiment artifact"),
    (re.compile(r"^mlruns/|^mlflow\.db$"), "tracking store"),
    (re.compile(r"^docs/portfolio_upgrade/0[1-7]_"), "Phase 0 audit drafts 01-07 (kept untracked)"),
    (re.compile(r"^reports/demo_v2\.md$"), "demo output from real-customer pools (D-C)"),
    (re.compile(r"(^|/)\.env($|\.)"), "environment file with secrets"),
    (re.compile(r"(^|/)demo_mapping\.json$|demo_private/"), "real-customer demo mapping"),
    (re.compile(r"\.(pem|key|p12|pfx|joblib|pkl|pickle|lgb|onnx|pt|ckpt)$"), "key file or model binary"),
    (re.compile(r"\.parquet$"), "row-level data file"),
]
# parquet is allowed only for the synthetic-persona demo store and small synthetic test fixtures
ALLOWED_PARQUET = re.compile(r"^(deploy_demo/store/|tests/fixtures/)")

SECRET_PATTERNS = [
    ("private key", re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY")),
    ("AWS access key id", re.compile(rb"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])")),
    ("GitHub token", re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}")),
    ("Slack token", re.compile(rb"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("Render API key", re.compile(rb"\brnd_[A-Za-z0-9]{20,}")),
    ("Google API key", re.compile(rb"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("filled COMMERCERANK key", re.compile(rb"^[ \t]*(?:export[ \t]+)?COMMERCERANK_(?:API|ID)_KEY[ \t]*=[ \t]*['\"]?[^\s'\"$]{8,}", re.M)),
    ("secret assignment", re.compile(
        rb"(?i)\b(?:api[_-]?key|secret|token|passw(?:or)?d)\b[\"']?\s*[:=]\s*[\"'][A-Za-z0-9+/=_\-]{24,}[\"']")),
]  # fmt: skip


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=ROOT).stdout


def path_problems(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        for rx, why in FORBIDDEN_PATHS:
            if p.endswith("/.gitkeep"):  # empty placeholders that keep data/ and artifacts/ in the layout
                break
            if rx.search(p) and not (p.endswith(".parquet") and ALLOWED_PARQUET.match(p)):
                out.append(f"path {p}: {why}")
                break
    return out


def content_problems(name: str, data: bytes) -> list[str]:
    if b"\0" in data[:8000]:  # binary: only the private-key header is meaningful
        return [f"{name}: private key"] if SECRET_PATTERNS[0][1].search(data) else []
    return [f"{name}: {rule}" for rule, rx in SECRET_PATTERNS if rx.search(data)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--history", nargs="*", metavar="REF", help="also scan every blob reachable from these refs (default HEAD)"
    )
    a = ap.parse_args(argv)
    tracked = [p for p in git("ls-files", "-z").split("\0") if p]
    staged = [p for p in git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split("\0") if p]
    paths = sorted(set(tracked) | set(staged))
    problems = path_problems(paths)
    for p in paths:
        f = ROOT / p
        if f.is_file():
            problems += content_problems(p, f.read_bytes())
    n_blobs = 0
    if a.history is not None:
        refs = a.history or ["HEAD"]
        seen: set[str] = set()
        for line in git("rev-list", "--objects", *refs).splitlines():
            sha, _, name = line.partition(" ")
            if not name or sha in seen:
                continue
            seen.add(sha)
            if git("cat-file", "-t", sha).strip() != "blob":
                continue
            n_blobs += 1
            data = subprocess.run(["git", "cat-file", "blob", sha], capture_output=True, check=True, cwd=ROOT).stdout
            problems += [f"history {sha[:10]} {x}" for x in path_problems([name]) + content_problems(name, data)]
    for p in sorted(set(problems)):
        print("FAIL", p)
    scope = f"{len(paths)} published paths" + (f", {n_blobs} history blobs" if a.history is not None else "")
    print(f"release scope and secret check: {scope}: {'OK' if not problems else f'{len(set(problems))} problem(s)'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
