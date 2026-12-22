"""The microphone reaches the capture graph in the same turn it arrives.

Chromium discards what a `MediaStreamAudioSourceNode` is handed before its first
render pull, so every millisecond between the stream arriving and the capture
source being attached is speech that never reaches the turn. On a press at the
very start of a conversation the capture graph is already live by the time the
microphone answers; the only thing between the two is the app's own work. Two
pieces of that work were measured on the real page: an `await` on a graph that
was already active, which let the attach land behind whatever else the main
thread had queued, and the level meter's fresh `AudioContext` being built first.

These cases observe the AudioWorklet graph's own wiring, so the module pins that
producer; the track-processor producer's same-task attach and press are covered
by `test_mstp_capture_backend.py`.
"""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness

pytestmark = pytest.mark.dom


@pytest.fixture(autouse=True)
def worklet_capture(app: AppHarness) -> None:
    """Reopen on the AudioWorklet producer, whose wiring this module observes."""
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.reopen()


_SOURCE_LEDGER = """(() => {
  window.__mediaStreamSources = [];
  const original = AudioContext.prototype.createMediaStreamSource;
  AudioContext.prototype.createMediaStreamSource = function (stream) {
    let capture = false;
    try { capture = this === captureContext; } catch {}
    window.__mediaStreamSources.push({
      capture, rate: this.sampleRate,
      at: performance.now(),
    });
    return original.call(this, stream);
  };
  // Connections, not assignments, are what let the capture sink pull.
  window.__connections = [];
  const connect = AudioNode.prototype.connect;
  AudioNode.prototype.connect = function (target, ...rest) {
    let toCaptureNode = false;
    let fromCaptureNode = false;
    try {
      toCaptureNode = target === captureNode && captureNode !== null;
      fromCaptureNode = this === captureNode && captureNode !== null;
    } catch {
      // app.js has not declared its capture bindings yet
    }
    window.__connections.push({
      fromStreamSource: this instanceof MediaStreamAudioSourceNode,
      toCaptureNode,
      fromCaptureNode,
      toDestination: target instanceof AudioDestinationNode,
      rate: this.context.sampleRate,
    });
    return connect.call(this, target, ...rest);
  };
})();"""

_SETUP_WITNESS = """() => {
  window.__setupCalls = [];
  const original = window.setupAudioCapture;
  window.setupAudioCapture = function (stream) {
    const record = {
      graphActiveAtEntry: captureContext !== null && captureNode !== null,
      captureRate: captureContext?.sampleRate ?? null,
      nodePullingAtEntry: captureNodeConnected,
      connectionsAtEntry: window.__connections.length,
      connectionsOnReturn: null,
      sourcesOnReturn: null,
    };
    window.__setupCalls.push(record);
    const result = original.call(this, stream);
    record.connectionsOnReturn = window.__connections.slice(record.connectionsAtEntry);
    record.sourcesOnReturn = window.__mediaStreamSources.length;
    return result;
  };
}"""


def test_an_active_graph_takes_the_microphone_before_anything_else_runs(
    app: AppHarness,
) -> None:
    """Attach is synchronous on a live graph, and precedes the level meter."""
    app.page.add_init_script(_SOURCE_LEDGER)
    app.reopen()
    app.page.wait_for_function("() => captureStandbyGraph !== null", timeout=5000)
    app.page.evaluate(_SETUP_WITNESS)

    app.start_conversation()
    app.page.wait_for_function(
        "() => window.__setupCalls.length > 0"
        " && window.__setupCalls[0].connectionsOnReturn !== null"
        " && captureSource !== null",
        timeout=5000,
    )
    calls = cast(
        "list[dict[str, object]]", app.page.evaluate("() => window.__setupCalls")
    )
    sources = cast(
        "list[dict[str, object]]",
        app.page.evaluate("() => window.__mediaStreamSources"),
    )
    capture_rates = [source["rate"] for source in sources]
    first_capture = next(
        (i for i, s in enumerate(sources) if s["capture"]), None
    )
    first_meter = next(
        (i for i, s in enumerate(sources) if not s["capture"]), None
    )
    within_setup = (
        cast("list[dict[str, object]]", calls[0]["connectionsOnReturn"])
        if calls
        else []
    )
    expected_rate = calls[0]["captureRate"] if calls else None
    source_to_capture = [
        c
        for c in within_setup
        if c["fromStreamSource"] and c["toCaptureNode"] and c["rate"] == expected_rate
    ]
    capture_pulls = bool(calls and calls[0]["nodePullingAtEntry"] is True) or any(
        c["fromCaptureNode"] and c["toDestination"] for c in within_setup
    )
    evidence = {
        "setup_calls": calls,
        "source_to_capture_node_within_setup": len(source_to_capture),
        "capture_node_pulls_by_return": capture_pulls,
        "source_rates_in_order": capture_rates,
        "first_capture_index": first_capture,
        "first_meter_index": first_meter,
        "reddening": (
            "no source->captureNode connect inside setupAudioCapture, "
            "captureNode not pulling by return, or meter index < capture index"
        ),
    }
    print(f"AC1_ATTACH_ORDER {evidence}", flush=True)

    # Witness: the call under test happened, on a graph that was already live.
    assert len(calls) == 1, evidence
    assert calls[0]["graphActiveAtEntry"] is True, evidence
    assert first_capture is not None, evidence
    # The two app-owned delays, each its own assertion.
    assert len(source_to_capture) == 1, (
        "the microphone was not connected to the capture node before "
        f"setupAudioCapture returned on an already-active graph: {evidence}"
    )
    assert capture_pulls is True, (
        f"the capture node was not pulling when setupAudioCapture returned: {evidence}"
    )
    assert capture_rates == [expected_rate], (
        "the stream must feed exactly one source, the capture graph's; the meter "
        f"reads that graph rather than opening a context of its own: {evidence}"
    )


@pytest.mark.parametrize("rate", [44_100, 48_000])
def test_an_active_device_rate_graph_takes_the_microphone_synchronously(
    app: AppHarness, rate: int,
) -> None:
    app.page.add_init_script("""(() => {
      const Platform = AudioContext;
      window.AudioContext = class extends Platform {
        constructor(options) { super({sampleRate: DEVICE_RATE, ...options}); }
      };
    })();""".replace("DEVICE_RATE", str(rate)))
    test_an_active_graph_takes_the_microphone_before_anything_else_runs(app)
    assert app.page.evaluate("() => window.__setupCalls[0].captureRate") == rate


_PORT_LEDGER = """(() => {
  window.__workletCommands = [];
  const post = MessagePort.prototype.postMessage;
  MessagePort.prototype.postMessage = function (message, ...rest) {
    if (message === "start" || message === "stop") {
      window.__workletCommands.push(message);
    } else if (message?.flush === true) {
      window.__workletCommands.push("flush");
    }
    return post.call(this, message, ...rest);
  };
})();"""


def test_a_press_on_a_live_graph_starts_recording_before_anything_else_runs(
    app: AppHarness,
) -> None:
    """The worklet records from the press itself, not from a later policy settle.

    Sender routing decides whether the track may be enabled; it has no say over
    whether the local worklet keeps what the track delivers. Waiting for it put
    the recording start 26-213 ms behind the press on the real page.
    """
    app.page.add_init_script(_PORT_LEDGER)
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureNode !== null && captureSource !== null"
        " && captureStreamMode === 'idle' && voiceCaptureWasLive",
        timeout=8000,
    )
    observed = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => {
              const mode = () => nativeGesture === null ? 'idle' : 'armed';
              const before = window.__workletCommands.length;
              const modeBefore = mode();
              document.dispatchEvent(new CustomEvent("therapy:voice-arm"));
              return {
                modeBefore,
                startsInPressTurn: window.__workletCommands
                  .slice(before)
                  .filter((command) => command === "flush").length,
                modeOnReturn: mode(),
              };
            }"""
        ),
    )
    # Positive witness: the arm does reach pre-roll at all.
    app.page.wait_for_function(
        "() => nativeGesture !== null",
        timeout=3000,
    )
    evidence = {
        **observed,
        "reddening": "startsInPressTurn=0 (start deferred past the press turn)",
    }
    print(f"AC1_PRESS_START {evidence}", flush=True)

    assert observed["modeBefore"] == "idle", evidence
    assert observed["startsInPressTurn"] == 1, (
        f"the press did not start the worklet recording in its own turn: {evidence}"
    )


_CONTEXT_LEDGER = """(() => {
  window.__audioContextsCreated = 0;
  const Native = window.AudioContext;
  window.AudioContext = class extends Native {
    constructor(...args) {
      super(...args);
      window.__audioContextsCreated += 1;
    }
  };
})();"""


def test_no_audio_context_is_opened_while_a_press_is_being_captured(
    app: AppHarness,
) -> None:
    """Opening an AudioContext as the owner starts speaking glitches every sink.

    Measured 2026-10-10: deferring the two contexts the app opened at the press
    (the next conversation's standby graph and the level meter's own context)
    took the renderer-wide capture glitch from 7/16 runs to 0/10. The meter now
    reads the capture graph, and the standby is built once capture is quiet.
    """
    app.page.add_init_script(_CONTEXT_LEDGER)
    app.reopen()
    app.page.wait_for_function("() => captureStandbyGraph !== null", timeout=5000)
    before = app.page.evaluate("() => window.__audioContextsCreated")

    app.page.evaluate(
        """() => {
          startConversation().catch(observeConnectionRejection);
          document.dispatchEvent(new CustomEvent("therapy:voice-arm"));
        }"""
    )
    app.page.wait_for_function(
        "() => captureSource !== null"
        " && nativeGesture !== null",
        timeout=8000,
    )
    during = app.page.evaluate("() => window.__audioContextsCreated") - before

    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-disarm"))"""
    )
    # Positive witness: the next conversation's graph is prepared.
    app.page.wait_for_function(
        "() => captureStandbyGraph !== null && captureStreamMode === 'idle'",
        timeout=8000,
    )
    after = app.page.evaluate("() => window.__audioContextsCreated") - before
    print(f"AC1_PRESS_CONTEXTS during={during} after={after}", flush=True)

    assert during == 0, f"{during} AudioContext(s) opened while the press was captured"
    # Prepared at page load, so nothing is opened for it after the press either.
    assert after == 0, f"{after} AudioContext(s) opened for the next conversation after the press"


def test_a_released_conversation_does_not_rebuild_its_standby_graph(
    app: AppHarness,
) -> None:
    """Releasing capture on a lifecycle end must not be undone by a late timer."""
    app.page.add_init_script(_CONTEXT_LEDGER)
    app.reopen()
    app.page.wait_for_function("() => captureStandbyGraph !== null", timeout=5000)
    app.page.evaluate(
        """() => {
          startConversation().catch(observeConnectionRejection);
          window.__afterRelease = window.__audioContextsCreated;
          disconnectConversation(true, { conversationEnded: true, releaseStandby: true });
          window.__released = true;
        }"""
    )
    # Two macrotasks: the deferred preparation's own, then this observation's.
    app.page.evaluate(
        "() => new Promise((resolve) => setTimeout(() => setTimeout(resolve, 0), 0))"
    )
    state = app.page.evaluate(
        """() => ({
          released: window.__released === true,
          standby: captureStandbyGraph !== null,
          promise: captureGraphPromise !== null,
          opened: window.__audioContextsCreated - window.__afterRelease,
        })"""
    )
    print(f"AC10_RELEASED_STANDBY {state}", flush=True)
    assert state["released"] is True, state
    assert state["standby"] is False, f"a released conversation kept a standby: {state}"
    assert state["promise"] is False, (
        f"a released conversation started rebuilding its standby graph: {state}"
    )
    assert state["opened"] == 0, f"an AudioContext was opened after release: {state}"
