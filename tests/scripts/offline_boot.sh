#!/bin/sh
# A read-only root fences the baked venv. Only runtime data and scratch may change.
set -eu
image=${1:?image required}
for uds in '' /tmp/therapy.sock; do
    id=$(docker run -d --network none --read-only --tmpfs /tmp:exec --tmpfs /data \
        --cpus 2 --memory 3g --memory-swap 3g \
        -e THERAPY_DATA_DIR=/data -e HOME=/tmp -e THERAPY_TEST_MODE=1 \
        -e THERAPY_ENVIRONMENT=test -e THERAPY_VOICE_WORKERS=1 -e THERAPY_OTEL_ENABLED=0 \
        -e THERAPY_STALL_DUMP=0 -e THERAPY_UDS="$uds" -e WATCHDOG_GRACE=10 -e WATCHDOG_INTERVAL=2 \
        "$image")
    trap 'docker logs "$id"; docker rm -f "$id" >/dev/null' EXIT
    docker exec -i "$id" /app/.venv/bin/python - <<'PY'
import os
import time
from pathlib import Path

import httpx
from scripts.watchdog import DEFAULT_URL, probe

uds = os.environ["THERAPY_UDS"] or None
with httpx.Client(transport=httpx.HTTPTransport(uds=uds), base_url="http://127.0.0.1:8000", timeout=35) as client:
    for _ in range(60):
        try:
            if client.get("/health").status_code == 200:
                break
        except httpx.ConnectError:
            pass
        time.sleep(1)
    else:
        raise SystemExit("Offline boot failed")
    assert probe(DEFAULT_URL, timeout=2)
    token, = Path("/tmp").glob("therapy-drain-*.token")
    client.headers["Authorization"] = "Bearer " + token.read_text()
    assert client.get("/_deploy/drain").json()["inflight_http"] == 0
    assert client.post("/_deploy/drain").json()["draining"]
    assert client.post("/api/offer").status_code == 503
    assert client.get("/health").status_code == 200
    assert not client.delete("/_deploy/drain").json()["draining"]
PY
    docker stop -t 20 "$id" >/dev/null
    code=$(docker inspect -f '{{.State.ExitCode}}' "$id")
    echo "${uds:-TCP} exit $code"
    # Uvicorn re-raises SIGTERM after lifespan teardown.
    case "$code" in 0|143) ;; *) exit 1 ;; esac
    logs=$(docker logs "$id" 2>&1)
    test "$(printf '%s' "$logs" | grep -c '"event.name": "watchdog.child.start"')" = 1
    printf '%s' "$logs" | grep -q '"event.name": "app.stopped"'
    printf '%s' "$logs" | grep '"event.name": "watchdog.child.stop"' | grep -q '"outcome": "success"'
    docker rm "$id" >/dev/null
    trap - EXIT
done
