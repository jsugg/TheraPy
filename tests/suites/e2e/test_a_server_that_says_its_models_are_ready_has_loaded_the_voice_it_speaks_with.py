"""Readiness must cover every model a first turn needs, including the voice.

`/ready` reports `models: ready` off `_model_warmth`, which `_prewarm_models()`
sets after warming the reply model, speech recognition and recall — and nothing
else. The voice is never warmed. So the server announces that its models are
ready while Kokoro's ONNX session is still unloaded, and the next connection
pays for it on the critical path.

That is not a cosmetic inaccuracy. `onnxruntime`'s `InferenceSession.__init__`
is a multi-second C++ call that does not release the GIL, so while it runs the
event loop cannot execute a single callback — and the connection being
established at that moment stalls mid-handshake. Measured idle, over six
instrumented runs: 3450 / 3472 / 4788 / 4901 / 4945 / 5883 ms between
`ice_connected` and a connected peer, on a server with no load on it at all. In
the longest of them the browser gave up and declared `iceConnectionState`
`disconnected` before reconnecting, which is the "connecting…" flap the owner
sees.

`_prewarm_models` already knows the shape of this bug. Its own docstring says
speech was warmed at startup because its "cold load stalls the connection
itself". The voice loads the same way and was left out.

This asserts the contract rather than a duration: a server that says its models
are ready has loaded the voice too. It carries no millisecond budget, so it does
not pre-empt the segment budgets that are still being measured — it fails today
because readiness is untrue, and passes once the voice is warmed at startup like
its three siblings.
"""

from __future__ import annotations

import json
import urllib.request
from functools import partial

import pytest

from tests.utils.gate_marker import print_gate_assertion

pytestmark = pytest.mark.e2e


# One marker per binding assert, printed ahead of it: no `finally` to print from.
_print_gate_assertion = partial(
    print_gate_assertion,
    "AC-16",
    "models-ready-covers-the-voice",
    start="GET /ready on the warmed real-voice server",
    end="that /ready response is read",
)


def test_a_server_that_reports_ready_models_has_warmed_the_voice(
    real_voice_server: str,
) -> None:
    with urllib.request.urlopen(f"{real_voice_server}/ready", timeout=30) as response:
        payload = json.loads(response.read())

    checks = payload.get("checks", payload)

    assert checks.get("models") == "ready", (
        "the server does not claim its models are ready, so there is nothing to "
        f"hold it to yet — /ready said {json.dumps(payload)}"
    )

    # The claim above is the one under test. If "models: ready" is going to be
    # true, the voice has to be part of what it covers: it is loaded on the
    # connection path, it holds the GIL while it loads, and it is the only one of
    # the four that startup never touches.
    _print_gate_assertion(
        {"voice_ready_when_models_ready": checks.get("tts") == "ready"},
        measured={"models": checks.get("models"), "tts": checks.get("tts")},
        witness={"server": real_voice_server},
    )
    assert checks.get("tts") == "ready", (
        "the server reports models: ready while the voice is still unloaded, so "
        "the next connection loads Kokoro's ONNX session on the critical path and "
        "stalls the event loop mid-handshake — readiness covers the reply model, "
        f"speech and recall, but not the voice. /ready said {json.dumps(payload)}"
    )
