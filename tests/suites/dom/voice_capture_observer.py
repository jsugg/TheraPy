"""Observe live capture through complete worker checkpoint transfers."""

from __future__ import annotations

from typing import cast

from tests.suites.dom.harness import AppHarness

_INSTALL_OBSERVER = """() => {
  if (!captureGraph?.ledger) return;
  const worker = captureGraph.worker;
  if (window.__ledgerCaptureProgress?.worker === worker) return;
  const samples = new Map();
  const nonzero = new Set();
  const armedSamples = new Map();
  const starts = new Map();
  const transfers = new Map();
  const progress = window.__ledgerCaptureProgress = {
    worker, samples, nonzero, armedSamples, settled: new Set(), framesAfterDone: 0,
  };
  worker.addEventListener('message', ({data}) => {
    if (data.type === 'effect-start' && data.effect.type === 'checkpoint') {
      transfers.set(data.id, {effect:data.effect, count:0, nonzero:false});
    } else if (data.type === 'pcm' && transfers.has(data.id)) {
      const transfer = transfers.get(data.id);
      if (data.part !== 0 || data.offset !== transfer.count) {
        throw Error('Out-of-order checkpoint packet');
      }
      transfer.count += data.pcm.length;
      transfer.nonzero ||= data.pcm.some(value => value !== 0);
      if (progress.settled.size) progress.framesAfterDone++;
    } else if (data.type === 'effect-end' && transfers.has(data.id)) {
      const {effect, count, nonzero: hasSignal} = transfers.get(data.id);
      transfers.delete(data.id);
      if (count !== effect.raw.pcm.length) throw Error('Incomplete checkpoint packet');
      if (count) {
        armedSamples.set(effect.id, (armedSamples.get(effect.id) ?? 0) + count);
      }
      if (count && effect.granted) {
        if (!starts.has(effect.id)) starts.set(effect.id, effect.raw.first);
        samples.set(effect.id, effect.raw.end - starts.get(effect.id));
        if (hasSignal) nonzero.add(effect.id);
      }
    } else if (data.type === 'effect'
        && ['sealed', 'discarded', 'not-recorded', 'refused'].includes(data.effect.type)) {
      progress.settled.add(data.effect.id);
    }
  });
}"""

_CURRENT_TURN = """() => {
  if (captureGraph?.ledger) {
    const id = nativeGesture;
    return {turnId:id, samples:window.__ledgerCaptureProgress?.samples.get(id) ?? 0};
  }
  return {turnId:audioTurnId,
    samples:capturedChunks.reduce((total, chunk) => total + chunk.length, 0)};
}"""


def observe_native_capture(app: AppHarness) -> None:
    """Attach the read-only witness before the first checkpoint can arrive."""
    app.page.evaluate(_INSTALL_OBSERVER)


def capture_progress(app: AppHarness) -> tuple[str, int]:
    snapshot = cast("dict[str, object]", app.page.evaluate(_CURRENT_TURN))
    turn_id = snapshot["turnId"]
    samples = snapshot["samples"]
    assert isinstance(turn_id, str), snapshot
    assert turn_id, snapshot
    assert isinstance(samples, int), snapshot
    assert not isinstance(samples, bool), snapshot
    return turn_id, samples


def wait_for_capture_progress(
    app: AppHarness, *, turn_id: str | None = None, more_than: int = 0,
    nonzero: bool = False,
) -> tuple[str, int]:
    """Require the same admitted turn and growth of actual retained PCM."""
    if turn_id is None:
        # The press is armed asynchronously: wait for its turn before reading it.
        app.page.wait_for_function(
            "() => captureGraph?.ledger ? typeof nativeGesture === 'string' : typeof audioTurnId === 'string'",
            timeout=3000,
        )
        turn_id, _ = capture_progress(app)
    app.page.wait_for_function(
        """({turnId, samples, nonzero}) => {
          if (captureGraph?.ledger) {
            const progress = window.__ledgerCaptureProgress;
            return nativeGesture === turnId && nativeRows.get(turnId)?.policyAdmitted
              && progress?.samples.get(turnId) > samples
              && (!nonzero || progress.nonzero.has(turnId));
          }
          const retained = capturedChunks.reduce((total, chunk) => total + chunk.length, 0);
          return audioTurnId === turnId && captureActive === true
            && captureStreamMode === 'turn' && retained > samples
            && (!nonzero || capturedChunks.some(chunk => chunk.some(value => value !== 0)));
        }""",
        arg={"turnId": turn_id, "samples": more_than, "nonzero": nonzero},
        timeout=5000,
    )
    return capture_progress(app)


def wait_until_heard(app: AppHarness) -> None:
    """Until the open turn holds a sound.

    Chromium's fake microphone is silent for its first half second, and a hold of nothing but
    silence is not kept.
    """
    app.page.wait_for_function(
        """() => captureGraph?.ledger
          ? nativeRows.get(nativeGesture ?? externalNativeId)?.sounded === true
          : capturedChunks.some((chunk) => chunk.some(Boolean))""",
        timeout=5000,
    )


def watch_source_anchor(app: AppHarness) -> None:
    """Record the frame each capture source starts at. Call before the microphone is attached."""
    app.page.evaluate("""() => {
      const post = Worker.prototype.postMessage;
      Worker.prototype.postMessage = function (message, ...rest) {
        if (message?.type === 'attach') window.__sourceFrameAnchor = message.frameAnchor;
        return post.call(this, message, ...rest);
      };
    }""")


def report_hands_free_onset(app: AppHarness) -> None:
    """Report the detector's onset 100 ms back, for audio the worker has certainly read.

    An edge is a sample index of its source: what the graph has rendered since the anchor.
    """
    app.page.evaluate("""() => {
      const {renderContext} = captureGraph.ledger;
      const rendered = Math.floor(renderContext.currentTime * renderContext.sampleRate);
      captureGraph.worker.dispatchEvent(new MessageEvent('message', {data: {type: 'effect', effect: {
        type: 'detector', edge: 'onset', source: captureGraph.source.id, nativeUs: null,
        sample: rendered - window.__sourceFrameAnchor - 1600,
      }}}));
    }""")
