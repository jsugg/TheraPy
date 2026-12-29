"""AC-10, lifecycle partials: a hold the page unloads during leaves a durable record of what was
said, with a resend path, that survives a reload. Read from this origin's capture database after
the navigation away has destroyed the page."""

from __future__ import annotations

import json
from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import RAMP_MICROPHONE

pytestmark = pytest.mark.dom

_DURABLE = """async (turnId) => {
  const database = await new Promise((resolve) => {
    const request = indexedDB.open("therapy-voice-capture-v62");
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => resolve(null);
  });
  if (!database) return {records: [], checkpoints: []};
  const read = (name) => new Promise((resolve) => {
    if (!database.objectStoreNames.contains(name)) return resolve([]);
    const request = database.transaction([name], "readonly").objectStore(name).getAll();
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => resolve([]);
  });
  const [records, checkpoints] = await Promise.all(["records", "checkpoints"].map(read));
  database.close();
  return {
    records: records.filter((r) => (r.ids ?? [r.id]).includes(turnId))
      .map((r) => ({type: r.effect.type, samples: r.effect.pcm?.length ?? 0, session: Boolean(r.session)})),
    checkpoints: checkpoints.filter((c) => c.id === turnId)
      .map((c) => ({safe: Boolean(c.safe), session: Boolean(c.session), released: c.releaseUs !== null})),
  };
}"""


@pytest.mark.parametrize("hold_ms", [300, 2_500])
def test_a_hold_the_page_unloads_during_leaves_a_durable_draft(app: AppHarness, hold_ms: int) -> None:
    app.page.add_init_script(RAMP_MICROPHONE)
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    app.page.evaluate("() => { void window.__rampMic.play(64_000, 0); }")
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    turn_id = cast("str", app.page.evaluate("() => nativeGesture ?? externalNativeId"))
    kind = app.page.evaluate("() => captureGraph.kind")
    app.page.wait_for_timeout(hold_ms)
    origin = app.page.evaluate("() => location.origin")
    app.page.goto(f"{origin}/manifest.webmanifest")
    found = cast("dict[str, list[dict[str, object]]]", app.page.evaluate(_DURABLE, turn_id))
    evidence = {"kind": kind, "hold_ms": hold_ms, **found}
    print(f"UNLOAD_MID_HOLD {json.dumps(evidence)}", flush=True)
    drafts = [r for r in found["records"] if r["type"] == "draft" and r["samples"] and r["session"]]
    safe = [c for c in found["checkpoints"] if c["safe"] and c["session"] and not c["released"]]
    assert drafts or safe, ("nothing durable with a resend path for the held turn", evidence)


def _clock_gate_script(order: str) -> str:
    return f"""(() => {{
  const order = {json.dumps(order)};
  const nativePost = Worker.prototype.postMessage;
  let heldClock = null;
  let released = false;
  const trace = {{ order, held: false, acks: [], clocksForwarded: 0 }};
  window.__clockGateTrace = trace;
  Worker.prototype.postMessage = function(message, transfer) {{
    if (message && message.type === "native-relay-clock" && !released) {{
      heldClock = {{ worker: this, message, transfer }};
      trace.held = true;
      return;
    }}
    if (message && message.type === "checkpoint-ack") {{
      trace.acks.push({{ id: message.id, rev: message.checkpointRevision, committed: Boolean(message.committed) }});
      if (!released && heldClock) {{
        released = true;
        const pending = heldClock;
        heldClock = null;
        if (order === "before-ack") {{
          trace.clocksForwarded += 1;
          nativePost.call(pending.worker, pending.message, pending.transfer);
          return nativePost.call(this, message, transfer);
        }}
        const res = nativePost.call(this, message, transfer);
        trace.clocksForwarded += 1;
        nativePost.call(pending.worker, pending.message, pending.transfer);
        return res;
      }}
    }}
    return nativePost.call(this, message, transfer);
  }};
}})();"""


@pytest.mark.parametrize("order", ["after-ack", "before-ack"])
def test_a_hold_whose_relay_clock_proves_around_first_checkpoint_ack_survives_short_unload(
    app: AppHarness, order: str
) -> None:
    """Withholding native-relay-clock until first checkpoint-ack must refresh to a safe checkpoint
    well before the 2000ms periodic interval, so a 300ms unload leaves a safe durable checkpoint.
    """
    app.page.add_init_script(RAMP_MICROPHONE)
    app.page.add_init_script(_clock_gate_script(order))
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.ledger && captureSource !== null", timeout=8_000
    )
    kind = cast("str", app.page.evaluate("() => captureGraph.kind"))
    if kind != "mstp":
        pytest.skip(f"native-relay-clock checkpoint refresh applies to mstp (got {kind})")
    app.page.evaluate("() => { void window.__rampMic.play(64_000, 0); }")
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-start", {detail: {mode: "hold"}}))"""
    )
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    turn_id = cast("str", app.page.evaluate("() => nativeGesture ?? externalNativeId"))
    # Wait for revision 2 ack when the first checkpoint ran before clock proof (still << 2000ms).
    app.page.wait_for_function(
        """() => {
            const t = window.__clockGateTrace;
            return t && (!t.held ? t.acks.length >= 1 : t.acks.length >= 2);
        }""",
        timeout=1_500,
    )
    trace = cast("dict[str, object]", app.page.evaluate("() => window.__clockGateTrace"))
    print(f"CLOCK_GATE_TRACE {json.dumps(trace)}", flush=True)
    origin = app.page.evaluate("() => location.origin")
    app.page.goto(f"{origin}/manifest.webmanifest")
    found = cast("dict[str, list[dict[str, object]]]", app.page.evaluate(_DURABLE, turn_id))
    safe = [c for c in found["checkpoints"] if c["safe"] and c["session"] and not c["released"]]
    assert safe, ("short unload lost safe checkpoint under relay-clock race", trace, found)
