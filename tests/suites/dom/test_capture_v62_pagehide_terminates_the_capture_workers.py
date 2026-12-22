"""AC-10: the capture workers are released on pagehide. With no turn held every worker is
terminated at the event; a held turn's worker lives until the turn is saved, by its stored
checkpoint or by the draft the worker hands back, then is terminated too. The event is dispatched
so the page's realm stays observable."""

from __future__ import annotations

import json
from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import RAMP_MICROPHONE

pytestmark = pytest.mark.dom

_WORKERS = """() => window.__captureLedger.workers.map((w) => ({
  terminated: w.terminated, draft: w.effects.some((e) => e.type === 'draft')}))"""


@pytest.mark.parametrize("held", [False, True], ids=["idle", "held"])
def test_pagehide_terminates_every_capture_worker(app: AppHarness, held: bool) -> None:
    app.page.add_init_script(RAMP_MICROPHONE)
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    kind = app.page.evaluate("() => captureGraph.kind")
    if held:
        app.page.evaluate("() => { void window.__rampMic.play(32_000, 0); }")
        app.page.evaluate(
            """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
        )
        app.page.wait_for_function(
            "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
            timeout=8_000,
        )
        app.page.wait_for_timeout(500)
    app.page.evaluate("() => window.dispatchEvent(new Event('pagehide'))")
    if held:
        app.page.wait_for_function(
            """() => window.__captureLedger.workers.some((w) => w.effects.some((e) => e.type === 'draft')
                || w.commands.some((c) => (c.type ?? c.cmd) === 'checkpoint-ack'))""",
            timeout=5_000,
        )
    try:
        app.page.wait_for_function(
            "() => window.__captureLedger.workers.every((w) => w.terminated)", timeout=2_000
        )
    except Exception:  # noqa: BLE001, S110
        pass
    workers = cast("list[dict[str, object]]", app.page.evaluate(_WORKERS))
    evidence = {"kind": kind, "held": held, "workers": workers}
    print(f"PAGEHIDE_WORKERS {json.dumps(evidence)}", flush=True)
    assert workers, ("no capture worker was observed", evidence)
    assert all(w["terminated"] for w in workers), ("a capture worker outlived pagehide", evidence)
