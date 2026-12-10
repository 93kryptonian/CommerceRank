#!/usr/bin/env bash
# Batch 3 container smoke test (P0-7, journey J1-J9): builds nothing unless asked, runs the compose journey, the error path,
# the leak scans, the memory check and the full-mode HMAC check; writes a summary to $SMOKE_JSON
# (default reports/batch3/container_smoke.json; pass a new name to keep an earlier run).
#
#   COMMERCERANK_API_KEY=... COMMERCERANK_ID_KEY=... scripts/container_smoke_test.sh [--build]
#
# Needs Docker, the demo bundle (deploy_demo/, tracked) and, for the full-mode check, artifacts/serving_hmac_none
# built with the same COMMERCERANK_ID_KEY.
# SMOKE_CI=1 (GitHub Actions): skips the J7 identifier scans and the full-mode check, which need the private dataset as
# reference; secret and release-scope checks run separately in CI (scripts/check_release_scope.py). Secrets are read from the environment and never printed. Nothing is pushed or
# deployed. Exit code 0 only if every check passed.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${COMMERCERANK_API_KEY:?set COMMERCERANK_API_KEY}"
export GIT_SHA="${GIT_SHA:-$(git rev-parse --short=12 HEAD)}"
export API_PORT="${API_PORT:-18000}" UI_PORT="${UI_PORT:-8501}"   # host ports (127.0.0.1 only); 8000 is often taken
OUT=reports/batch3; mkdir -p "$OUT"; TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
RESULTS="$TMP/results.jsonl"; : > "$RESULTS"
record() { python3 -c 'import json,sys; print(json.dumps({"check": sys.argv[1], "passed": sys.argv[2] == "1", "detail": sys.argv[3] if len(sys.argv) > 3 else ""}))' "$@" >> "$RESULTS"; }
wait_healthy() {  # service timeout_s
  local cid; cid="$(docker compose ps -q "$1")"
  for _ in $(seq 1 "$2"); do
    [[ "$(docker inspect -f '{{.State.Health.Status}}' "$cid" 2>/dev/null)" == "healthy" ]] && return 0; sleep 1
  done; return 1
}
in_ui() { docker compose exec -T ui python -c "$1"; }

[[ "${1:-}" == "--build" ]] && docker compose build
docker compose down --remove-orphans >/dev/null 2>&1 || true
docker compose up -d
# J1: both services healthy; only the UI port published
wait_healthy api 90 && wait_healthy ui 120 && record J1_both_healthy 1 || record J1_both_healthy 0
api_ports="$(docker port "$(docker compose ps -q api)" || true)"
[[ -z "$api_ports" ]] && record J1_api_not_published 1 || record J1_api_not_published 0 "api publishes ports"
curl -sf "http://127.0.0.1:$UI_PORT/_stcore/health" | grep -q ok && record E2_ui_health 1 || record E2_ui_health 0
# E8/J7: API behaviour seen from the UI container over the internal network
API_CHECK='
import json, os, urllib.request, urllib.error
u, k = os.environ["COMMERCERANK_API_URL"], os.environ["COMMERCERANK_API_KEY"]
def get(p, key=True):
    try:
        r = urllib.request.urlopen(urllib.request.Request(u + p, headers={"X-API-Key": k} if key else {}), timeout=5); return r.status, r.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
s, b = get("/ready"); ready = s == 200 and json.loads(b)["manifest_verified"] is True
s, b = get("/recommendations/demo-01"); rec = s == 200 and len(json.loads(b)["recommendations"]) == 12
same404 = len({get(p)[1] for p in ("/recommendations/demo-99", "/recommendations/" + "a" * 64, "/recommendations/x")}) == 1 and get("/recommendations/x")[0] == 404
nokey = get("/recommendations/demo-01", key=False)[0] == 401
hidden = all(get(p)[0] == 404 for p in ("/docs", "/openapi.json", "/metrics", "/alerts"))
print(json.dumps({"ready": ready, "recommendation": rec, "uniform_404": same404, "key_required": nokey, "docs_metrics_hidden": hidden}))
'
api_json="$(in_ui "$API_CHECK")"
for k in ready recommendation uniform_404 key_required docs_metrics_hidden; do
  v="$(python3 -c 'import json,sys; print(1 if json.loads(sys.argv[1])[sys.argv[2]] else 0)' "$api_json" "$k")"; record "E8_J7_api_$k" "$v"
done
# J2/J3/J5/A5: the journey through the real UI code, inside the UI container
if j="$(docker compose exec -T ui python - journey < scripts/container_journey.py)"; then record J2_J3_J5_journey 1 "$j"; else record J2_J3_J5_journey 0 "$j"; fi
# Free-tier public deployment checks (run in CI too, no dataset needed): the API key never reaches the browser, the images carry only
# the synthetic demo bundle, and the API binds $PORT as Render requires.
curl -sf "http://127.0.0.1:$UI_PORT/" > "$TMP/ui_page.html"
{ curl -sf "http://127.0.0.1:$UI_PORT/_stcore/health"; curl -sf "http://127.0.0.1:$UI_PORT/_stcore/host-config"; } >> "$TMP/ui_page.html" 2>/dev/null || true
if python3 -c 'import os,sys; sys.exit(1 if os.environ["COMMERCERANK_API_KEY"] in open(sys.argv[1], errors="replace").read() else 0)' "$TMP/ui_page.html"; then
  record FREE_api_key_not_in_browser_output 1; else record FREE_api_key_not_in_browser_output 0 "the API key appears in the UI page"; fi
if docker compose exec -T api sh -c 'test ! -e /app/artifacts && test ! -e /app/data && test ! -e /app/reports && test ! -e /app/internal_docs && test -s /app/demo_store/meta.json' \
   && docker compose exec -T ui sh -c 'test ! -e /app/demo_store && test ! -e /app/artifacts && test ! -e /app/data && test -s /app/analytics/index.json && test -s /app/app/assets/personas/everyday-womenswear.jpg'; then
  record FREE_images_hold_only_the_demo_bundle 1; else record FREE_images_hold_only_the_demo_bundle 0 "an image holds a path it should not"; fi
pcid="$(docker run -d --rm -e PORT=10000 -e COMMERCERANK_API_KEY="$COMMERCERANK_API_KEY" "commercerank-api:$GIT_SHA")"
for _ in $(seq 1 40); do docker exec "$pcid" python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:10000/health', timeout=2).status == 200 else 1)" 2>/dev/null && break; sleep 1; done
if docker exec "$pcid" python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:10000/health', timeout=2).status == 200 else 1)" 2>/dev/null; then
  record FREE_api_binds_PORT 1; else record FREE_api_binds_PORT 0 "API did not answer on \$PORT"; fi
docker stop "$pcid" >/dev/null 2>&1 || true
# J9: memory of each container under the journey
mem="$(docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' $(docker compose ps -q) | tr '\n' ';')"
python3 - "$mem" >> "$RESULTS" <<'PY'
import json, re, sys
units = {"B": 1 / 2**20, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024}
for part in filter(None, sys.argv[1].split(";")):
    name, used = part.split()[0], part.split()[1]
    m = re.match(r"([\d.]+)(\w+)", used); mib = float(m.group(1)) * units[m.group(2)]
    print(json.dumps({"check": f"J9_memory_under_400MiB:{name.split('-')[-2]}", "passed": mib < 400, "detail": f"{mib:.0f} MiB"}))
PY
# J6/E7: backend failure gives a plain message; recovery after restart
docker compose stop api >/dev/null
if j="$(docker compose exec -T ui python - api_down < scripts/container_journey.py)"; then record J6_api_down_message 1 "$j"; else record J6_api_down_message 0 "$j"; fi
docker compose start api >/dev/null
wait_healthy api 90 && j="$(docker compose exec -T ui python - journey < scripts/container_journey.py)" && record J6_recovery_after_restart 1 || record J6_recovery_after_restart 0
if [[ "${SMOKE_CI:-0}" != 1 ]]; then
# J7: leak scans (logs, served HTML, image filesystems, image config, build context); counts only
SCAN="uv run python scripts/scan_identifiers.py --secret-env COMMERCERANK_API_KEY --secret-env COMMERCERANK_ID_KEY"
scan() {  # check-name, scanner args...
  local name="$1"; shift
  if s="$($SCAN "$@" 2>/dev/null)"; then record "$name" 1 "$(echo "$s" | python3 -c 'import json,sys; d=json.load(sys.stdin); print({k: d[k]["total"] for k in ("raw_id","legacy_8hex_text","legacy_8hex_third_party_or_binary","secret")}, d["files_scanned"], "files")')"
  else record "$name" 0 "$(echo "$s" | python3 -c 'import json,sys; d=json.load(sys.stdin); print({k: d[k] for k in ("raw_id","legacy_8hex_text","secret")})')"; fi
}
docker compose logs --no-color api ui > "$TMP/logs.txt" 2>&1
scan J7_scan_container_logs "$TMP/logs.txt" --label logs
curl -sf "http://127.0.0.1:$UI_PORT/" > "$TMP/ui.html"; scan J7_scan_ui_html "$TMP/ui.html" --label html
for svc in api ui; do
  docker export "$(docker compose ps -q "$svc")" > "$TMP/$svc.fs.tar"
  docker image inspect "commercerank-$svc:$GIT_SHA" > "$TMP/$svc.config.json"
  scan "J7_scan_image_fs:$svc" --tar "$TMP/$svc.fs.tar" --label "$svc-fs"
  scan "J7_scan_image_config:$svc" "$TMP/$svc.config.json" --label "$svc-config"
  rm -f "$TMP/$svc.fs.tar"
done
printf 'FROM scratch\nCOPY . /ctx\n' | docker build -q -f - --output "type=tar,dest=$TMP/context.tar" . >/dev/null 2>&1 \
  && scan J7_scan_build_context --tar "$TMP/context.tar" --label build-context || record J7_scan_build_context 0 "context export failed"
fi
docker compose down >/dev/null
# P0-7/P0-8: full mode on the HMAC store (developer check); needs COMMERCERANK_ID_KEY and the store
if [[ "${SMOKE_CI:-0}" == 1 ]]; then
  :  # CI: no private store, no HMAC key
elif [[ -n "${COMMERCERANK_ID_KEY:-}" && -s artifacts/serving_hmac_none/meta.json ]]; then
  docker compose -f docker-compose.full.yml up -d >/dev/null
  cid="$(docker compose -f docker-compose.full.yml ps -q api-full)"
  for _ in $(seq 1 90); do [[ "$(docker inspect -f '{{.State.Health.Status}}' "$cid")" == "healthy" ]] && break; sleep 1; done
  if f="$(uv run python - <<'PY'
import json, os, subprocess, time, urllib.request
import polars as pl
from commercerank.config import get_settings
from commercerank.serving.identity import IdentityKey
k, ident, s = os.environ["COMMERCERANK_API_KEY"], IdentityKey.from_env(), get_settings()
ids = pl.read_parquet(s.processed_customers, columns=["customer_idx", "customer_id"]).filter(pl.col("customer_idx") % 2 == 1)["customer_id"].to_list()
keys = set(pl.read_parquet("artifacts/serving_hmac_none/pool.parquet", columns=["customer_key"])["customer_key"].unique().to_list())
cid = next(c for c in ids[1000:] if ident.store_key(c) in keys)  # one real reporting customer, kept in memory only
get = lambda p: json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{os.environ['API_PORT']}" + p, headers={"X-API-Key": k}), timeout=5).read())
ready, body = get("/ready"), get("/recommendations/" + cid)
time.sleep(1)
log = subprocess.run(["docker", "compose", "-f", "docker-compose.full.yml", "logs", "--no-color"], capture_output=True, text=True).stdout
out = {"ready": ready["status"] == "ready" and ready["key_scheme"] == "hmac-sha256", "personalized": body["personalized"] and len(body["recommendations"]) == 12,
       "ref_is_keyed": body["customer_ref"] == ident.log_ref(cid), "id_not_echoed": cid not in json.dumps(body),
       "log_has_keyed_ref_only": ident.log_ref(cid) in log and cid not in log and ident.store_key(cid) not in log}
print(json.dumps(out)); raise SystemExit(0 if all(out.values()) else 1)
PY
)"; then record P0_7_P0_8_full_mode_hmac_store 1 "$f"; else record P0_7_P0_8_full_mode_hmac_store 0 "$f"; fi
  docker compose -f docker-compose.full.yml logs --no-color > "$TMP/full.log" 2>&1
  scan J7_scan_full_mode_logs "$TMP/full.log" --label full-logs
  docker compose -f docker-compose.full.yml down >/dev/null
else
  record P0_7_P0_8_full_mode_hmac_store 0 "skipped: COMMERCERANK_ID_KEY or artifacts/serving_hmac_none missing"
fi
python3 - "$RESULTS" "${SMOKE_JSON:-$OUT/container_smoke.json}" "$GIT_SHA" <<'PY'
import json, os, subprocess, sys, time
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
doc = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_sha_of_head": sys.argv[3], "ci_mode": os.environ.get("SMOKE_CI") == "1",
       "working_tree": "clean" if not subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip() else "tracked files modified",
       "passed": all(r["passed"] for r in rows), "checks": rows}
open(sys.argv[2], "w").write(json.dumps(doc, indent=2) + "\n")
for r in rows: print(("PASS " if r["passed"] else "FAIL ") + r["check"])
print("ALL PASSED" if doc["passed"] else "SOME CHECKS FAILED", "->", sys.argv[2])
sys.exit(0 if doc["passed"] else 1)
PY
