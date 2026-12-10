"""Validate render.yaml: the project's own deployment rules, and optionally Render's published JSON schema.

    uv run python scripts/validate_render_blueprint.py                      # project rules only (offline)
    uv run python scripts/validate_render_blueprint.py --fetch-schema       # + https://render.com/schema/render.yaml.json
    uv run python scripts/validate_render_blueprint.py --schema path.json   # + a local copy of that schema

Project rules (Free-tier public demo, owner decision 2026-12-04): exactly two Free web services (the API and the UI) in the same
explicit region and nothing else (no paid plan, private or background service, cron job, disk, database, key-value store or env group);
the API is public by necessity (Free services cannot receive private traffic), so it must run in demo mode with a Render-generated API
key (never a typed or committed value), `/health` as its only unauthenticated route, and only the allow-listed environment variables;
the UI copies the key from the API service (`fromService envVarKey`, never in a browser-visible way) and reaches the API through an
https URL it is given (never an internal `host`/`hostport`); only the synthetic demo bundle enters the images (Dockerfile COPY
allow-list, `.dockerignore`, demo store metadata); deploys are manual. Exit code 0 when every rule (and the schema, if requested)
passes. No network call unless --fetch-schema.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_URL = "https://render.com/schema/render.yaml.json"
SECRET_KEYS = {"COMMERCERANK_API_KEY", "COMMERCERANK_ID_KEY"}
API_ENV = {"COMMERCERANK_MODE", "PORT", "COMMERCERANK_API_KEY"}
UI_ENV = {"PORT", "COMMERCERANK_API_URL", "COMMERCERANK_API_TIMEOUT", "COMMERCERANK_API_KEY"}
DOCKERFILES = {"commercerank-api": "docker/api.Dockerfile", "commercerank-ui": "docker/ui.Dockerfile"}
# the only build-context paths each image may copy (besides --from=builder stages); everything else is refused
COPY_ALLOWED = {
    "commercerank-api": {"pyproject.toml", "uv.lock", "README.md", "src", "configs", "deploy_demo/store"},
    "commercerank-ui": {
        "pyproject.toml", "uv.lock", "README.md", "app/streamlit_app.py", "app/ui_demo.py", "app/ui_client.py",
        "app/ui_cards.py", "app/assets", "deploy_demo/analytics",
    },
}  # fmt: skip
DOCKERIGNORE_REQUIRED = ("artifacts", "data", "reports", "internal_docs", ".env")


def env_map(service: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {e["key"]: e for e in service.get("envVars", []) if "key" in e}


def image_problems(name: str, root: Path) -> list[str]:
    """Only allow-listed paths are copied into the image, and the demo store is the synthetic-persona one."""
    errors: list[str] = []
    text = (root / DOCKERFILES[name]).read_text()
    for line in text.splitlines():
        m = re.match(r"\s*COPY\s+(?!--from=)(?:--\S+\s+)*(.+)", line)
        if not m:
            continue
        parts = m.group(1).split()
        sources = [p.strip("./").rstrip("/") or "." for p in parts[:-1]]
        for src in sources:
            if src not in COPY_ALLOWED[name]:
                errors.append(
                    f"{name}: image copies {src!r}, which is not in the allow-list (only the synthetic demo bundle may enter)"
                )
    if name == "commercerank-ui" and "app/assets" not in {
        s.strip("./").rstrip("/")
        for ln in text.splitlines()
        for s in ln.split()[1:-1]
        if ln.lstrip().startswith("COPY")
    }:
        errors.append(
            "commercerank-ui: the image must copy app/assets (the persona image is served from the container, not from the internet)"
        )
    if name == "commercerank-api":
        meta_path = root / "deploy_demo" / "store" / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        if not (
            meta.get("key_scheme") == "demo-opaque"
            and meta.get("recommendation_kind") == "illustrative"
            and meta.get("synthetic_personas") is True
        ):
            errors.append(
                "deploy_demo/store must be the synthetic-persona store (demo-opaque, illustrative, synthetic_personas)"
            )
        if not all(str(i).startswith("demo-") for i in meta.get("demo_ids", ["?"])):
            errors.append("deploy_demo/store lists an identity that is not an opaque demo id")
    return errors


def project_rules(bp: dict[str, Any], root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    if set(bp) != {"services"}:
        errors.append(
            f"only 'services' is allowed at the top level (no env groups, databases or key-value stores): {sorted(bp)}"
        )
    services = {s.get("name"): s for s in bp.get("services", [])}
    if set(services) != set(DOCKERFILES) or len(bp.get("services", [])) != 2:
        return errors + [f"expected exactly commercerank-api and commercerank-ui, got {sorted(map(str, services))}"]
    api, ui = services["commercerank-api"], services["commercerank-ui"]
    regions = {s.get("region") for s in (api, ui)}
    if len(regions) != 1 or None in regions:
        errors.append("both services must be in the same explicit region")
    for name, s in services.items():
        if s.get("type") != "web":
            errors.append(
                f"{name}: only Free web services are allowed (type: web), no private, worker or cron services"
            )
        if s.get("plan") != "free":
            errors.append(f"{name}: plan must be free (no paid compute)")
        if s.get("runtime") != "docker" or s.get("dockerfilePath") != f"./{DOCKERFILES[name]}":
            errors.append(f"{name}: runtime docker with dockerfilePath ./{DOCKERFILES[name]}")
        elif not (root / DOCKERFILES[name]).is_file():
            errors.append(f"{name}: {DOCKERFILES[name]} does not exist")
        else:
            errors += image_problems(name, root)
        if s.get("autoDeployTrigger") != "off":
            errors.append(f"{name}: deploys must be manual (autoDeployTrigger: off)")
        if not s.get("healthCheckPath"):
            errors.append(f"{name}: needs a healthCheckPath")
        for forbidden in (
            "disk",
            "numInstances",
            "scaling",
            "preDeployCommand",
            "dockerCommand",
            "buildCommand",
            "startCommand",
        ):
            if forbidden in s:
                errors.append(
                    f"{name}: '{forbidden}' is not allowed (no disk or scaling; the image defines its own start command)"
                )
        for key, ev in env_map(s).items():
            if key == "COMMERCERANK_ID_KEY":
                errors.append(f"{name}: the HMAC key (full mode) must never be deployed with the public demo")
            if key in SECRET_KEYS and "value" in ev:
                errors.append(f"{name}: {key} must never be a literal value in the Blueprint")
    # API: public by necessity, so demo mode + generated key + minimal surface
    aenv = env_map(api)
    if set(aenv) - API_ENV or API_ENV - set(aenv):
        errors.append(f"commercerank-api: environment must be exactly {sorted(API_ENV)}, got {sorted(aenv)}")
    if aenv.get("COMMERCERANK_MODE", {}).get("value") != "demo":
        errors.append("commercerank-api: the public API must run in demo mode (COMMERCERANK_MODE=demo)")
    key = aenv.get("COMMERCERANK_API_KEY", {})
    if key.get("generateValue") is not True or set(key) - {"key", "generateValue"}:
        errors.append(
            "commercerank-api: COMMERCERANK_API_KEY must be a Render-generated value (generateValue: true) and nothing else"
        )
    if api.get("healthCheckPath") != "/health":
        errors.append("commercerank-api: healthCheckPath must be /health (the only unauthenticated route)")
    # UI: key copied from the API service, API reached through its public https URL
    uenv = env_map(ui)
    if set(uenv) - UI_ENV or {"PORT", "COMMERCERANK_API_URL", "COMMERCERANK_API_KEY"} - set(uenv):
        errors.append(
            f"commercerank-ui: environment must be within {sorted(UI_ENV)} and include PORT, API URL and API key, got {sorted(uenv)}"
        )
    ukey = uenv.get("COMMERCERANK_API_KEY", {}).get("fromService", {})
    if not (
        ukey.get("type") == "web"
        and ukey.get("name") == "commercerank-api"
        and ukey.get("envVarKey") == "COMMERCERANK_API_KEY"
    ):
        errors.append(
            "commercerank-ui: COMMERCERANK_API_KEY must be copied from the API service (fromService web envVarKey)"
        )
    url = uenv.get("COMMERCERANK_API_URL", {})
    if "fromService" in url:
        errors.append(
            "commercerank-ui: COMMERCERANK_API_URL must be the API's public https URL, not an internal host/hostport (Free services cannot receive private traffic)"
        )
    elif "value" in url:
        if not re.fullmatch(r"https://[a-z0-9.-]+", str(url["value"])):
            errors.append("commercerank-ui: COMMERCERANK_API_URL must be an https URL")
    elif url.get("sync") is not False:
        errors.append("commercerank-ui: COMMERCERANK_API_URL needs a value or sync: false (entered at creation)")
    if ui.get("healthCheckPath") != "/_stcore/health":
        errors.append("commercerank-ui: healthCheckPath must be /_stcore/health")
    ignore = (root / ".dockerignore").read_text() if (root / ".dockerignore").is_file() else ""
    missing = [p for p in DOCKERIGNORE_REQUIRED if not re.search(rf"(?m)^/?{re.escape(p)}", ignore)]
    if missing:
        errors.append(f".dockerignore must exclude {missing} from the build context")
    return errors


def schema_errors(bp: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    import jsonschema  # available through the app dependency group (streamlit -> altair)

    validator = jsonschema.validators.validator_for(schema)(schema)
    return [
        f"schema: {'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in validator.iter_errors(bp)
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blueprint", type=Path, default=ROOT / "render.yaml")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--schema", type=Path)
    g.add_argument("--fetch-schema", action="store_true")
    a = ap.parse_args(argv)
    bp = yaml.safe_load(a.blueprint.read_text())
    errors = project_rules(bp)
    checked = "project rules"
    if a.schema or a.fetch_schema:
        raw = a.schema.read_text() if a.schema else urllib.request.urlopen(SCHEMA_URL, timeout=20).read().decode()
        errors += schema_errors(bp, json.loads(raw))
        checked += " + Render schema"
    for e in errors:
        print("FAIL", e)
    print(f"{a.blueprint.name}: {checked}: {'OK' if not errors else f'{len(errors)} problem(s)'}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
