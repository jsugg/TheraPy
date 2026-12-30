"""AC-10, lifecycle partials: a hold the page unloads during leaves a durable record of what was
said, with a resend path, that survives a reload. Read from this origin's capture database after
the navigation away has destroyed the page."""

from __future__ import annotations

import json
from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import FRAME_SAMPLES, RAMP_MICROPHONE, ramp_span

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
  const nativeAddListener = Worker.prototype.addEventListener;
  const observedWorkers = new WeakSet();
  let heldClock = null;
  let heldAck = null;
  let deferredAck = null;
  let activeTurnId = null;
  let released = false;
  const trace = {{
    order,
    heldClock: false,
    heldAck: false,
    acks: [],
    checkpoints: [],
    clockWaits: [],
    faults: [],
    postOrder: [],
    clocksForwarded: 0,
    rejectedClocks: 0,
  }};
  window.__clockGateTrace = trace;
  const observeWorker = (worker) => {{
    if (observedWorkers.has(worker)) return;
    observedWorkers.add(worker);
    nativeAddListener.call(worker, "message", (event) => {{
      const effect = event.data?.effect;
      if (!effect) return;
      if (effect.type === "diagnostic" && effect.name === "capture.native_clock_wait") {{
        trace.clockWaits.push({{ source: effect.source, outcome: effect.outcome, durationMs: effect.durationMs }});
      }} else if (effect.type === "fault") {{
        trace.faults.push({{ source: effect.source ?? null, reason: effect.reason }});
      }} else if (effect.type === "checkpoint") {{
        trace.checkpoints.push({{
          id: effect.id, rev: effect.revision, session: effect.session, safe: Boolean(effect.safe),
          samples: effect.safe ? effect.safe.end - effect.safe.first : 0,
        }});
      }}
    }});
  }};
  const flushPair = () => {{
    if (released || !heldClock || !heldAck) return;
    released = true;
    const clock = heldClock;
    const ack = heldAck;
    heldClock = null;
    heldAck = null;
    if (order === "before-ack") {{
      deferredAck = ack;
      clock.release();
      return;
    }}
    trace.postOrder.push("checkpoint-ack:1");
    nativePost.call(ack.worker, ack.message, ack.transfer);
    clock.release();
  }};
  let clockNamespace;
  Object.defineProperty(globalThis, "NativeCaptureClock", {{
    configurable: true,
    get: () => clockNamespace,
    set(value) {{
      clockNamespace = value;
      if (!value?.Provider?.prototype?.measure) return;
      const origMeasure = value.Provider.prototype.measure;
      value.Provider.prototype.measure = async function(...args) {{
        const bounds = await Reflect.apply(origMeasure, this, args);
        if (released) return bounds;
        trace.heldClock = true;
        await new Promise((resolve) => {{
          heldClock = {{ release: resolve }};
          flushPair();
        }});
        return bounds;
      }};
    }},
  }});
  Worker.prototype.postMessage = function(message, transfer) {{
    observeWorker(this);
    if (message && message.type === "arm" && typeof message.id === "string") {{
      activeTurnId = message.id;
    }}
    if (message && message.type === "native-relay-clock") {{
      if (message.rejected || !Number.isFinite(message.lowerUs) || !Number.isFinite(message.upperUs)) {{
        trace.rejectedClocks += 1;
      }} else {{
        trace.clocksForwarded += 1;
        trace.postOrder.push("native-relay-clock");
      }}
      const res = nativePost.call(this, message, transfer);
      if (deferredAck) {{
        const ack = deferredAck;
        deferredAck = null;
        trace.postOrder.push("checkpoint-ack:1");
        nativePost.call(ack.worker, ack.message, ack.transfer);
      }}
      return res;
    }}
    if (message && message.type === "checkpoint-ack") {{
      trace.acks.push({{ id: message.id, rev: message.checkpointRevision, committed: Boolean(message.committed) }});
      if (!released && message.id === activeTurnId && message.checkpointRevision === 1) {{
        heldAck = {{ worker: this, message, transfer }};
        trace.heldAck = true;
        flushPair();
        return;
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
    well before the 2000ms periodic interval, so a short unload leaves a safe durable checkpoint.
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
    # Require the gated clock accepted by the worker, the intended ordering, and committed
    # revision 2 for this exact turn within the short-unload window (< 2000ms).
    app.page.wait_for_function(
        """(tid) => {
            const t = window.__clockGateTrace;
            if (!t || !t.heldClock || t.clocksForwarded < 1) return false;
            if (!t.clockWaits.some((w) => w.outcome === "accepted")) return false;
            const committed = t.acks.filter((a) => a.id === tid && a.committed);
            return committed.some((a) => a.rev === 1) && committed.some((a) => a.rev >= 2);
        }""",
        arg=turn_id,
        timeout=1_500,
    )
    trace = cast("dict[str, object]", app.page.evaluate("() => window.__clockGateTrace"))
    assert trace["heldClock"] is True, trace
    assert trace["heldAck"] is True, trace
    assert trace["clocksForwarded"] == 1, trace
    assert trace["rejectedClocks"] == 0, trace
    assert trace["faults"] == [], trace
    expected_order = (
        ["native-relay-clock", "checkpoint-ack:1"]
        if order == "before-ack"
        else ["checkpoint-ack:1", "native-relay-clock"]
    )
    assert trace["postOrder"] == expected_order, trace
    clock_waits = cast("list[dict[str, object]]", trace["clockWaits"])
    assert [w["outcome"] for w in clock_waits] == ["accepted"], trace
    checkpoints = [
        c for c in cast("list[dict[str, object]]", trace["checkpoints"]) if c["id"] == turn_id
    ]
    assert len(checkpoints) >= 2, trace
    assert checkpoints[0]["safe"] is False, trace
    assert checkpoints[1]["safe"] is True, trace
    origin = app.page.evaluate("() => location.origin")
    app.page.goto(f"{origin}/manifest.webmanifest")
    found = cast("dict[str, list[dict[str, object]]]", app.page.evaluate(_DURABLE, turn_id))
    safe = [c for c in found["checkpoints"] if c["safe"] and c["session"] and not c["released"]]
    assert safe, ("short unload lost safe checkpoint under relay-clock race", trace, found)

    restored = app.page.evaluate("""async id => {
      const {RecoveryStore} = await import('/capture-v62/recovery-store.js');
      const store = new RecoveryStore();
      try {
        await store.ready;
        const draft = await store.recoverCheckpoint(id, {strict: true});
        return {session: draft?.session, granted: draft?.granted, pcm: Array.from(draft?.pcm ?? [])};
      } finally {
        store.close();
      }
    }""", turn_id)
    assert restored["session"] == checkpoints[1]["session"]
    assert restored["granted"] is True
    assert len(restored["pcm"]) == checkpoints[1]["samples"]
    first, last, intact = ramp_span(restored["pcm"])
    assert intact, ("damaged recovered audio", first, last)
    assert last - first + 1 >= FRAME_SAMPLES, ("too little recovered audio", first, last)
