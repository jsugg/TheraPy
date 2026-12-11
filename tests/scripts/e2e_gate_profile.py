"""What `:8000` runs while the e2e lane owns the container (spec C2 §8 H2).

The shard runner asks `:8000` for `/health` and nothing else, so it needs no
models, at most one worker and no stall dumper, and it must not open the
owner's `/data`; what it does not hold is memory the shard's own production
stack can use. The runner applies this to the `therapy` service and puts the
shipped profile back when it exits.

One definition for both sides of the container boundary: every isolated e2e
server is a `docker compose exec` child, which starts from the container's
environment, so `tests/utils/isolated_server.py` unsets each of these keys that
a launch does not set itself. Stdlib-only, because the runner imports it as a
script, outside the `tests` package.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

GATE_RUNTIME_ENV: Final[Mapping[str, str]] = {
    "THERAPY_TEST_MODE": "1",
    # Test mode anywhere else is logged as a misconfiguration.
    "THERAPY_ENVIRONMENT": "test",
    "THERAPY_DATA_DIR": "/tmp/therapy-e2e-gate-8000",
    # Weights stay in the model-cache volume, as for every isolated server.
    "THERAPY_EMBEDDINGS_CACHE_DIR": "/root/.cache/therapy/embeddings",
    # Test mode runs the worker pool too (C2 S6); one worker is enough here.
    "THERAPY_VOICE_WORKERS": "1",
    # Its watchdog would wait on an inference loop test mode never starts.
    "THERAPY_STALL_DUMP": "0",
}
