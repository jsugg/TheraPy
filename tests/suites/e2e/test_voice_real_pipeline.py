"""Speech goes in and an answer comes back — with nothing standing in.

Every other browser lane runs the server in test mode, where the voice
detector, the recogniser, the model and the voice are all stand-ins that drop
the audio they are given. Those lanes prove the message reaches the server and
is confirmed. They cannot prove it was *heard*, because in them nothing is
listening: a build that transcribed every sentence to silence would leave them
green.

That is the gap the owner keeps falling into. So this file runs the real thing
end to end — a real microphone playing a real sentence, real Whisper, the real
model, real Kokoro — and asserts the one thing all of it exists to do: I say
something and the companion answers.

It is slow, and that is not a defect to be optimised away. Everything here is
local, so it needs no keys and no network; what it needs is the seconds those
models take, which is exactly the cost the owner pays every time they press the
button.
"""

from __future__ import annotations

import base64
import json
import re
import time
import wave
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import Protocol, cast

import pytest
from playwright.sync_api import Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.spoken import SPOKEN_SENTENCE
from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
)
from tests.utils.gate_marker import GateMarker
from therapy.voice import unheard

pytestmark = pytest.mark.e2e

# Every budget below is a number of seconds the owner would actually sit
# through, times enough headroom that a loaded machine does not fail the lane on
# its own. They are not the machine's convenience: the old numbers were 60 s to
# connect, 90 s to be heard and 180 s to be answered, which is nobody's patience
# — an app that took three minutes to reply would have passed this lane every
# time while being unusable, and for a while it did.
#
# Loading the recogniser and the voice is seconds of real work, and this lane is
# the only one that pays it. Measured here: healthy in ~10 s from a cold start.
CONNECT_BUDGET_MS = 30_000
# How long a press may wait for the looping recording to reach a boundary.
#
# The button used to be held for a constant 6.5 s, on the argument that a hold of
# one whole period plus one whole rendition must contain a complete speech run at
# every phase of the loop. As a statement about the *audio* that is true, and it
# is not the thing that matters: the capture also carries a partial rendition at
# each end, and the detector is free to segment on the partial one. It did —
# "I had a long day and I would like to talk about it." came back as
# "i have it, thinking about it.", once in six runs. A constant hold was also a
# sleep standing in for synchronisation, which this campaign does not allow.
#
# So the press is aligned instead: held until the microphone stream itself has
# been seen to go through speech and back to silence. The bound below is what a
# broken microphone costs before it is declared broken, not a latency claim —
# the recording is 3.4 s and `loop_aligned_speaking_page` appends 3 s of silence,
# so a complete pass is bounded by 6.4 s of audio at any phase, and anything
# approaching this ceiling means no speech-level frames are arriving at all.
ALIGNMENT_CEILING_MS = 30_000
# Loudness either side of the band that says which of the two a frame is. Peaks
# between them leave the state alone, so a fade neither starts nor ends a run.
# 655 is ~2% of full scale and 65 is ~0.2%: speech in this recording peaks two
# orders of magnitude above its own silence, and the gap between the thresholds
# is what keeps a boundary from chattering.
_SPEECH_PEAK = 655
_QUIET_PEAK = 65
# The fixture's own format, and the divisor that turns bytes on the wire into
# seconds of speech: 16 kHz, mono, 16-bit.
_PCM_BYTES_PER_SECOND = 16_000 * 2
# Where a failing turn's outgoing audio is left for someone to listen to. Under
# the scratch root the rest of this lane already uses, which is ignored by git
# and survives the run, because the whole point is to still be there afterwards.
_SENT_AUDIO_ROOT = Path(__file__).resolve().parents[3] / ".e2e-tmp" / "sent-audio"
# How much silence must be seen AFTER the sentence before the button goes up.
#
# Releasing on the first quiet frame is what a naive port of the flap lane's
# alignment does, and it hands the server a recording that stops dead on the
# last syllable. The flap lane cannot notice — it asserts that a turn arrives,
# not what it says — but this lane can, and the first aligned run measured a
# turn the recogniser received as 40000 samples, 2.5 s, against 2.6 s of speech
# in the fixture: the tail was cut off inside the sentence.
#
# 0.7 s because it clears the hangover a voice detector needs to call a segment
# finished, and stays under the 0.8 s of silence the recording itself carries —
# so the tail comes from the sentence's own gap and never depends on the extra
# silence `loop_aligned_speaking_page` appends for the leading side.
TRAILING_SILENCE_SAMPLES = int(0.7 * 16_000)
# Two ids, because the calibration hold has to be cancellable independently of
# the hold that actually says something. A `pointercancel` names its pointer.
_CALIBRATION_POINTER_ID = 101
_SPEAKING_POINTER_ID = 1
# My words on screen — a diagnostic timing budget, not AC-3's zero-loss verdict.
# Retained native decodes span 4.6-126.8 s, so the outcome wait must be separate.
HEARD_BUDGET_MS = 20_000
# Infrastructure ceiling for tests whose claim is the final outcome, not latency.
# Exceeding it is a hole to diagnose; it never reclassifies timeout as message loss.
TURN_SETTLE_TIMEOUT_MS = 180_000
# An answer, in words, on screen. Measured at ~41 s on this machine with a 3B
# model generating on CPU beside everything else in the container. That is still
# too slow to be pleasant and is being worked on; this is set to catch it
# getting *worse*, and is lowered as the real number comes down.
ANSWER_BUDGET_MS = 75_000
# The answer, out loud, after it is already on screen. The voice streams as the
# words are written rather than after them, so by the time the bubble is there
# the first audio is normally already on the wire; this is the margin for a
# machine that is busy, not the time speaking is expected to take.
SPOKEN_REPLY_BUDGET_MS = 30_000
# AC-4 is explicit: each final voice message gets working playback no more than
# two seconds after that message appears. This is a product limit, not a test
# infrastructure timeout, so the probe below measures from the DOM insertion.
PLAYBACK_CONTROL_BUDGET_MS = 2_000
PLAYBACK_START_BUDGET_MS = 5_000

# Two phrases from the middle of the sentence, either of which is enough to
# show the words arrived. Whisper's punctuation and capitalisation move around
# between versions; what it says does not.
SPOKEN_PHRASES = ("long day", "talk about it")


#: Where a message bubble came from, recorded as it is born.
#:
#: A turn was filed by the server with thirteen correct words and rendered on
#: screen with six wrong ones, and nothing in this lane could say which of the
#: two the client was ever handed. Inference had already been wrong three times
#: by then, so this stops inferring: it records every bubble the moment it
#: enters the document, every message that arrived on the data channel, and
#: every HTTP response the page read — each stamped, so the bubble can be lined
#: up against whatever arrived immediately before it.
#:
#: Bodies are kept whole rather than sampled. A transcript that disagrees with
#: the server's own log is exactly the case where a truncated body would cut
#: off the part worth reading.
_BUBBLE_ORIGIN_PROBE = """
(() => {
  window.__bubbles = [];
  window.__http = [];

  const describe = (node) => ({
    at: Math.round(performance.now()),
    className: node.className,
    text: (node.textContent || '').trim(),
    transcript: node.dataset ? node.dataset.transcript : undefined,
    audioUrl: node.dataset ? node.dataset.audioUrl : undefined,
  });

  // Wrapped before the observer is attached, and the observer attached in its
  // own guard. An init script runs at document start, where
  // `document.documentElement` is still null -- observing it threw, and the
  // throw took the rest of this script with it, so the probe reported an empty
  // record of a page that had plainly rendered a bubble. Neither half may be
  // able to silence the other again.
  const nativeFetch = window.fetch.bind(window);
  window.fetch = async (...args) => {
    const response = await nativeFetch(...args);
    try {
      const url = typeof args[0] === 'string' ? args[0] : args[0].url;
      const body = await response.clone().text();
      window.__http.push({
        at: Math.round(performance.now()),
        url,
        status: response.status,
        // Collapsed to one line. A failure message is read with `grep -o`,
        // which stops at the first newline -- a pretty-printed body truncated
        // the whole record after it, and the missing half read as "no
        // response ever carried this", which is the same mistake this probe
        // was written to stop making.
        body: body.replace(/\\s+/g, ' '),
      });
    } catch (e) {}
    return response;
  };

  new MutationObserver((records) => {
    for (const record of records) {
      for (const node of record.addedNodes) {
        if (node.nodeType !== 1) continue;
        if (node.classList && node.classList.contains('msg')) {
          window.__bubbles.push(describe(node));
        }
      }
      // The bubble is born saying "sending…" and is rewritten when the words
      // land, so its birth never carries them. That rewrite is the whole
      // question here, and watching only `characterData` missed it: setting
      // `textContent` drops the old text node and adds a new one, which is a
      // childList change on the bubble, not an edit to a text node. Both
      // shapes are recorded, from the owning bubble outward, so the edit is
      // caught however the app happens to perform it.
      const target = record.type === 'characterData'
        ? record.target.parentElement
        : record.target;
      const owner = target && target.nodeType === 1
        ? target.closest('.msg')
        : null;
      if (owner) {
        const seen = describe(owner);
        seen.className += ' (edited)';
        window.__bubbles.push(seen);
      }
    }
  }).observe(document, {
    childList: true,
    subtree: true,
    characterData: true,
  });

  // Set last, so it means "everything above ran". A probe that reports an
  // empty page and a probe that never installed produce the same evidence
  // otherwise, and this lane spent a run reading the second as the first.
  window.__probeInstalled = true;
})();
"""


_PLAYBACK_PROBE = """
(() => {
  window.__ac4PlaybackWindows = [];
  window.__ac4MediaPlays = [];

  const inspect = (message) => {
    if (!(message instanceof HTMLElement) || !message.classList.contains('msg')) return;
    const role = message.classList.contains('user')
      ? 'user'
      : message.classList.contains('assistant') ? 'assistant' : null;
    if (!role || message.matches(
      '[data-voice-pending], [data-awaiting-echo], [data-voice-unheard], [data-voice-unsent]'
    )) return;
    const words = (message.dataset.transcript || message.textContent || '').trim();
    if (!words) return;
    if (!message.__ac4PlaybackWindow) {
      message.__ac4PlaybackWindow = {
        role,
        appearedAt: performance.now(),
        controlAt: null,
      };
      window.__ac4PlaybackWindows.push(message.__ac4PlaybackWindow);
    }
    if (message.querySelector('.play-button')
        && message.__ac4PlaybackWindow.controlAt === null) {
      message.__ac4PlaybackWindow.controlAt = performance.now();
    }
  };

  new MutationObserver((records) => {
    for (const record of records) {
      for (const node of record.addedNodes) {
        if (!(node instanceof HTMLElement)) continue;
        inspect(node);
        for (const message of node.querySelectorAll?.('.msg') || []) inspect(message);
      }
      const owner = record.target instanceof HTMLElement
        ? record.target.closest('.msg')
        : record.target.parentElement?.closest('.msg');
      if (owner) inspect(owner);
    }
  }).observe(document, {childList: true, subtree: true, attributes: true});

  const nativePlay = HTMLMediaElement.prototype.play;
  HTMLMediaElement.prototype.play = function (...args) {
    const witness = {
      media: this,
      src: this.currentSrc || this.src || '',
      hidden: this.hidden,
      resolved: false,
      rejected: null,
    };
    window.__ac4MediaPlays.push(witness);
    const result = nativePlay.apply(this, args);
    Promise.resolve(result).then(
      () => { witness.resolved = true; },
      (error) => { witness.rejected = String(error); },
    );
    return result;
  };
})();
"""


class _PointerDispatcher(Protocol):
    def dispatch_event(
        self,
        event_type: str,
        event_init: dict[str, object],
        *,
        timeout: float | None = None,
    ) -> None: ...


#: Where the fake microphone is in its loop, and whether the halo is held.
#:
#: Both halves are read from the app's own instruments and neither stands in for
#: anything: the worklet subclass wraps the capture node the app builds and
#: forwards every frame untouched, and the two document events are the ones the
#: app already dispatches when a hold begins and ends (on capture-v62, which
#: dispatches neither, the batches and gestures its capture worker receives:
#: `V62_CAPTURE_PROBE`). This lane exists because
#: stand-ins hid a broken app, so it does not get to introduce one.
#:
#: The filter on `'mic-capture'` matters — the page builds other worklet nodes,
#: and a probe that watched all of them would report the *reply* being played as
#: speech on the microphone and align every press to the companion's voice.
_MIC_LOOP_PROBE = (
    f"""
(() => {{
  window.__micLoop = {{
    monitoring: false,
    state: 'unknown',
    samples: 0,
    peak: 0,
    speechTransitions: 0,
    quietTransitions: 0,
    quietSamples: 0,
    pcmSamples: 0,
    // Why the graph is silent, for the case where it is. `monitoring` says the
    // capture node was built; none of the counters above can distinguish a
    // context that never started from a track that delivered nothing, and on
    // 2026-09-02 a gate red turned on exactly that distinction.
    audio: {{
      contexts: [],
      tracks: [],
      errors: [],
      contextAtCapture: null,
      firstFrameMs: null,
    }},
  }};
  window.__voice = [];

  const note = (entry) => {{
    // Bounded: a stuck graph can fire statechange in a loop, and an unbounded
    // probe would then be the thing that breaks the page it is watching.
    if (window.__micLoop.audio.errors.length < 40) {{
      window.__micLoop.audio.errors.push(entry);
    }}
  }};

  const NativeAudioContext = window.AudioContext;
  if (NativeAudioContext) {{
    window.AudioContext = class extends NativeAudioContext {{
      constructor(...args) {{
        super(...args);
        const record = {{
          sampleRate: this.sampleRate,
          initialState: this.state,
          states: [[this.state, performance.now()]],
        }};
        window.__micLoop.audio.contexts.push(record);
        this.addEventListener('statechange', () => {{
          if (record.states.length < 40) {{
            record.states.push([this.state, performance.now()]);
          }}
        }});
        // Chromium reports a dead audio device here. It is the event behind the
        // console line "The AudioContext encountered an error from the audio
        // device or the WebAudio renderer", which is otherwise unreadable from
        // the page and left the 2026-09-02 red with no cause of its own.
        this.addEventListener('error', (event) => {{
          note(['context-error', String((event && event.type) || 'error'),
                this.state, performance.now()]);
        }});
      }}
    }};
  }}

  const media = navigator.mediaDevices;
  if (media && media.getUserMedia) {{
    const nativeGetUserMedia = media.getUserMedia.bind(media);
    media.getUserMedia = (...args) => nativeGetUserMedia(...args).then(
      (stream) => {{
        for (const track of stream.getAudioTracks()) {{
          const record = {{
            label: track.label,
            readyState: track.readyState,
            muted: track.muted,
            events: [],
          }};
          window.__micLoop.audio.tracks.push(record);
          // A fake device that stops delivering shows up here and nowhere else:
          // the track stays in the stream, so only its own events say it died.
          for (const name of ['mute', 'unmute', 'ended']) {{
            track.addEventListener(name, () => {{
              record.readyState = track.readyState;
              record.muted = track.muted;
              if (record.events.length < 40) {{
                record.events.push([name, performance.now()]);
              }}
            }});
          }}
        }}
        return stream;
      }},
      (error) => {{
        note(['getUserMedia-rejected', String(error && error.name),
              String(error && error.message), performance.now()]);
        throw error;
      }},
    );
  }}

  const observePcm = (pcm, length = pcm.length) => {{
    if (window.__micLoop.audio.firstFrameMs === null) {{
      window.__micLoop.audio.firstFrameMs = performance.now();
    }}
    let peak = 0;
    for (const sample of pcm) peak = Math.max(peak, Math.abs(sample));
    const next = peak >= {_SPEECH_PEAK}
      ? 'speech'
      : peak <= {_QUIET_PEAK} ? 'quiet' : window.__micLoop.state;
    window.__micLoop.samples += 1;
    window.__micLoop.pcmSamples += length;
    window.__micLoop.peak = peak;
    // Silence is counted in samples rather than batches so the threshold can
    // be stated in seconds: capture is PCM at the capture rate, so a batch's
    // length is its own duration.
    if (peak >= {_SPEECH_PEAK}) window.__micLoop.quietSamples = 0;
    else if (peak <= {_QUIET_PEAK}) {{
      window.__micLoop.quietSamples += length;
    }}
    if (next === 'unknown' || next === window.__micLoop.state) return;
    window.__micLoop.state = next;
    if (next === 'speech') window.__micLoop.speechTransitions += 1;
    if (next === 'quiet') window.__micLoop.quietTransitions += 1;
  }};
  const NativeAudioWorkletNode = window.AudioWorkletNode;
  window.AudioWorkletNode = class extends NativeAudioWorkletNode {{
    constructor(...args) {{
      super(...args);
      if (args[1] !== 'mic-capture') return;
      window.__micLoop.monitoring = true;
      const context = args[0];
      window.__micLoop.audio.contextAtCapture = {{
        producer: 'worklet',
        state: context && context.state,
        sampleRate: context && context.sampleRate,
        at: performance.now(),
      }};
      this.port.addEventListener('message', (event) => {{
        if (event.data instanceof Int16Array) observePcm(event.data);
      }});
      this.port.start();
    }}
  }};
  // The track-processor producer: the same batches, from its worker. It has no
  // AudioContext, so the diagnostic names the producer instead.
  window.Worker = new Proxy(window.Worker, {{
    construct(target, args) {{
      const worker = Reflect.construct(target, args, target);
      const url = String(args[0] ?? '');
      // v62's worker posts no live PCM, only finished turns: its live PCM comes below.
      if (!url.includes('mic-capture-worker.js') || url.includes('/capture-v62/')) return worker;
      window.__micLoop.monitoring = true;
      window.__micLoop.audio.contextAtCapture = {{
        producer: 'mstp',
        state: null,
        sampleRate: null,
        at: performance.now(),
      }};
      worker.addEventListener('message', (event) => {{
        if (event.data?.pcm instanceof Int16Array) observePcm(event.data.pcm);
      }});
      return worker;
    }},
  }});

  // capture-v62: the batches its worker reads (either producer), counted at the
  // 16 kHz capture rate the counts above are stated in, and its gestures.
  window.__v62CaptureObservePcm = true;

  (window.__v62CaptureListeners ||= []).push((record) => {{
    if (record.kind === 'pcm') {{
      if (!window.__micLoop.monitoring) {{
        window.__micLoop.monitoring = true;
        window.__micLoop.audio.contextAtCapture = {{
          producer: 'v62', state: null, sampleRate: record.rate, at: record.at,
        }};
      }}
      if (record.rate !== 16000) throw new Error('speech probe requires normalized 16 kHz PCM');
      observePcm(record.pcm);
    }} else if (record.kind === 'start') {{
      window.__voice.push(['start', record.mode, record.at]);
    }} else if (record.kind === 'end') {{
      window.__voice.push(['end', record.cancelled, record.at]);
    }}
  }});

  document.addEventListener('therapy:voice-start', (event) => {{
    window.__voice.push([
      'start',
      event.detail && event.detail.mode,
      performance.now(),
    ]);
  }});
  document.addEventListener('therapy:voice-end', (event) => {{
    window.__voice.push([
      'end',
      event.detail && event.detail.cancelled,
      performance.now(),
    ]);
  }});
}})();
"""
    + V62_CAPTURE_PROBE
)


def _watch_the_wire(page: Page) -> None:
    """Keep every confirmation the server sends, so a failure can say what it said.

    Nothing here asserts on these — the assertions all read the screen, which
    is where the owner is. They exist because a failure in this lane used to be
    a bare "timed out after 75 seconds", which does not distinguish an app that
    is slow from one that refused the recording outright, and telling those two
    apart was costing an hour and a rerun every time.

    It also records how much audio each turn actually put on the wire. Without
    that, a transcript this lane disagrees with has two indistinguishable
    explanations — the recogniser mishearing a whole sentence, and a whole
    sentence never having been sent — and the first run to disagree spent its
    evidence arguing about which. `pcm_bytes` per turn settles it from the
    client's own side of the wire: the fixture is 16 kHz mono 16-bit, so bytes
    divide by 32000 to give the seconds of speech the server was handed.

    The chunks themselves are kept, not just their size. Counting bytes proved
    that a whole sentence was sent and still left a wrong transcript with no
    explanation, because a count cannot tell a clean sentence from the same
    number of bytes of something else — and the recogniser reading it was
    measured correct at every boundary of the clean fixture, which leaves the
    content as the only place the difference can be. On a failure these are
    written out as a WAV, so the question stops being answered by inference.
    """
    page.add_init_script(
        """
        window.__received = [];
        window.__captured = {};
        const create = RTCPeerConnection.prototype.createDataChannel;
        RTCPeerConnection.prototype.createDataChannel = function (...args) {
          const channel = create.apply(this, args);
          const nativeSend = channel.send.bind(channel);
          channel.send = (data) => {
            try {
              const message = JSON.parse(data);
              if (message?.type === 'audio_turn') {
                const turn = window.__captured[message.turn_id] ||= {
                  chunks: 0,
                  pcm_bytes: 0,
                  phases: [],
                  pcm: [],
                };
                turn.phases.push(message.phase);
                if (message.phase === 'chunk') {
                  turn.chunks += 1;
                  turn.pcm_bytes += atob(message.pcm).length;
                  turn.pcm.push(message.pcm);
                }
              }
            } catch (e) {}
            return nativeSend(data);
          };
          channel.addEventListener('message', (event) => {
            try { window.__received.push(JSON.parse(event.data)); } catch (e) {}
          });
          return channel;
        };
        """
    )
    page.add_init_script(_MIC_LOOP_PROBE)
    page.add_init_script(_BUBBLE_ORIGIN_PROBE)
    page.add_init_script(_PLAYBACK_PROBE)


def _keep_the_recording(turn_id: str, chunks: object) -> Path | None:
    """Write one turn's outgoing audio to a WAV, and say where it went.

    Named for the turn so a run that sent several does not overwrite itself,
    and stamped so consecutive runs of the same failure can be compared rather
    than replaced. Returns None when there is nothing to write, which is its
    own useful answer.
    """
    if not isinstance(chunks, list):
        return None
    encoded = [
        chunk for chunk in cast("list[object]", chunks) if isinstance(chunk, str)
    ]
    if not encoded:
        return None
    _SENT_AUDIO_ROOT.mkdir(parents=True, exist_ok=True)
    destination = _SENT_AUDIO_ROOT / f"{time.strftime('%H%M%S')}-{turn_id[:8]}.wav"
    with wave.open(str(destination), "wb") as sink:
        sink.setnchannels(1)
        sink.setsampwidth(2)
        sink.setframerate(16_000)
        sink.writeframes(b"".join(base64.b64decode(chunk) for chunk in encoded))
    return destination


def _what_i_actually_sent(page: Page) -> str:
    """How much audio each turn put on the wire, in seconds of 16 kHz mono PCM."""
    turns = cast(
        "Mapping[str, Mapping[str, object]]",
        page.evaluate("() => window.__captured || {}"),
    )
    if not turns:
        return "no audio turn was ever sent"
    described: list[str] = []
    for turn_id, turn in turns.items():
        pcm_bytes = turn.get("pcm_bytes")
        seconds = pcm_bytes / _PCM_BYTES_PER_SECOND if isinstance(pcm_bytes, int) else 0
        kept = _keep_the_recording(turn_id, turn.get("pcm"))
        described.append(
            f"{turn_id[:8]}: {turn.get('chunks')} chunks, {pcm_bytes} bytes "
            f"({seconds:.2f}s), phases {turn.get('phases')}"
            + (f", kept at {kept}" if kept is not None else "")
        )
    return "; ".join(described)


def _what_the_server_said(page: Page) -> str:
    """Everything the server said about my recordings, in the order it said it."""
    verdicts = cast(
        "list[Mapping[str, object]]",
        page.evaluate(
            """() => (window.__received || []).filter(
                (m) => m && (m.type === 'audio_turn_ack'
                          || m.type === 'audio_turn_received'))"""
        ),
    )
    if not verdicts:
        return "nothing at all"
    spoken: list[str] = []
    for verdict in verdicts:
        detail = " ".join(
            str(verdict.get(field))
            for field in ("status", "reason")
            if verdict.get(field)
        )
        spoken.append(f"{verdict.get('type')} {detail}".strip())
    return ", then ".join(spoken)


def _words_the_server_sent(page: Page) -> str:
    """Every word the server put on the wire, whatever message carried it.

    `_what_the_server_said` reports only the acks, which answer whether a
    recording was accepted and say nothing about what it was understood to be.
    That was enough while the recogniser was the suspect. It stopped being
    enough the moment the server's own log showed it filing a thirteen-word
    transcript for the same turn the screen was showing six words of: the two
    disagree, and the message that carried the six is the only thing that can
    say which side of the wire lost them.
    """
    carried = cast(
        "list[Mapping[str, object]]",
        page.evaluate(
            """() => (window.__received || [])
                .map((m) => {
                  if (!m) return null;
                  // The words are nested. A `user-transcription` carries them
                  // under `data`, which is why looking only at the top level
                  // reported an empty channel that had just carried them.
                  const words = m.text ?? m.transcript
                    ?? (m.data && (m.data.text ?? m.data.transcript));
                  return typeof words === 'string'
                    ? {type: m.type, text: words} : null;
                })
                .filter(Boolean)"""
        ),
    )
    if not carried:
        return "no message carried any words"
    return ", then ".join(
        f"{message.get('type')} {message.get('text') or message.get('transcript')!r}"
        for message in carried
    )


def _how_the_bubble_got_there(page: Page) -> str:
    """Every bubble, every message and every response, in the order they landed.

    Written for one question this lane could not answer: the server filed
    thirteen correct words for a turn whose bubble showed six wrong ones, and
    no message on the data channel carried any words at all. Something put
    those six words on screen. This is the record of everything that could
    have, timestamped so the bubble can be read against what arrived just
    before it.
    """
    story = cast(
        "Mapping[str, list[Mapping[str, object]]]",
        page.evaluate(
            """() => ({
              bubbles: window.__bubbles || [],
              // Whole, not summarised. The words ride nested inside `data` on
              // a `user-transcription`, and a restored conversation carries
              // them again in `session.turns` -- a probe that reported only
              // the top-level keys said "no message carried any words" about a
              // channel that had just carried them twice. `metrics` is the one
              // exclusion: it is high-volume telemetry and never a source of
              // anything on screen.
              messages: (window.__received || [])
                .filter((m) => m && m.type !== 'metrics')
                .map((m) => ({type: m.type, body: JSON.stringify(m)})),
              http: (window.__http || []).filter(
                (r) => !/\\.(js|css|png|svg|woff2?|ico)(\\?|$)/.test(r.url)),
            })"""
        ),
    )
    parts: list[str] = []
    if not page.evaluate("() => window.__probeInstalled === true"):
        parts.append(
            "THE PROBE NEVER INSTALLED — everything below is absence of "
            "evidence, not evidence of absence"
        )
    bubbles = story.get("bubbles") or []
    parts.append(
        "bubbles: "
        + (
            "; ".join(
                f"[{bubble.get('at')}ms {bubble.get('className')}] "
                f"text={bubble.get('text')!r} "
                f"transcript={bubble.get('transcript')!r} "
                f"audio={bubble.get('audioUrl')!r}"
                for bubble in bubbles
            )
            if bubbles
            else "none ever appeared"
        )
    )
    messages = story.get("messages") or []
    parts.append(
        "channel messages: "
        + (
            "; ".join(str(message.get("body")) for message in messages)
            if messages
            else "none"
        )
    )
    responses = story.get("http") or []
    parts.append(
        "responses: "
        + (
            "; ".join(
                f"[{response.get('at')}ms {response.get('status')}] "
                f"{response.get('url')} -> {response.get('body')}"
                for response in responses
            )
            if responses
            else "none"
        )
    )
    return " | ".join(parts)


def _start_new_conversation(page: Page, server: str) -> None:
    """Open the app and start a conversation, through the controls the owner uses.

    "New conversation" means a blank one. Said here because everything after it
    counts bubbles, and a test that starts against the last conversation's
    answer already on screen passes without anybody being answered — which is
    how three of these went green through an app that replied to nothing.
    """
    _watch_the_wire(page)
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        # NOTE: headless-emulator Chrome completes no synthetic CDP pointer
        # click — actionability+dispatch hangs though the element is visible and
        # stable (elementFromPoint is self). Drive the app's own click handler
        # directly via `dispatch_event`, the same input path `_press_mic` already
        # uses on every lane; on real Chrome it fires the handler identically.
        cast("_PointerDispatcher", history).dispatch_event("click", {"bubbles": True})
    new_chat = page.locator("#session-new")
    new_chat.wait_for(state="visible", timeout=CONNECT_BUDGET_MS)
    cast("_PointerDispatcher", new_chat).dispatch_event("click", {"bubbles": True})
    expect(page.locator("#status")).to_have_text("listening", timeout=CONNECT_BUDGET_MS)
    expect(page.locator(".msg")).to_have_count(0, timeout=CONNECT_BUDGET_MS)


def _wait_to_be_answered(page: Page, already: int, timeout_ms: int) -> None:
    """Wait for an answer to *this* turn — one more than was there before."""
    try:
        page.wait_for_function(
            "(already) => document.querySelectorAll('.msg.assistant').length > already",
            arg=already,
            timeout=timeout_ms,
            polling=100.0,  # rAF poll stalls on emulator Chrome (see _await_mic_loop)
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            f"I spoke and waited {timeout_ms / 1000:.0f}s without being answered. "
            f"The app wrote down {_spoken_words_on_screen(page)!r} of what I said, "
            f"the server said {_what_the_server_said(page)}, "
            f"and what I sent was {_what_i_actually_sent(page)}."
        ) from None


def _press_mic(page: Page, pointer_id: int) -> int:
    """Press and hold the halo, and return a cursor into the voice-event log."""
    mic = page.locator("#mic")
    # NOTE: `scroll_into_view_if_needed` runs CDP actionability ("waiting for
    # stable"), which never settles on headless-emulator Chrome — the halo's
    # animation keeps the compositor's stability check from completing, where
    # real Chrome tolerates it. Scroll DOM-direct instead; the halo is always
    # in-viewport on this single-screen PWA, so this is near-no-op and reaches
    # the same readiness on both lanes.
    page.evaluate(
        "() => document.querySelector('#mic')?.scrollIntoView({block:'center'})"
    )
    box = mic.bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    cursor: object = page.evaluate("() => window.__voice.length")
    assert isinstance(cursor, int), (
        f"the voice-event cursor was not an integer: {cursor!r}"
    )
    assert not isinstance(cursor, bool), (
        f"the voice-event cursor was a boolean, not an integer: {cursor!r}"
    )
    cast("_PointerDispatcher", mic).dispatch_event(
        "pointerdown",
        {
            "pointerId": pointer_id,
            "isPrimary": True,
            "button": 0,
            "buttons": 1,
            "clientX": box["x"] + box["width"] / 2,
            "clientY": box["y"] + box["height"] / 2,
        },
    )
    page.wait_for_function(
        """cursor => window.__voice
          .slice(cursor)
          .some((event) => event[0] === 'start' && event[1] === 'hold')""",
        arg=cursor,
        timeout=5_000,
        polling=100.0,  # rAF poll stalls on emulator Chrome (see _await_mic_loop)
    )
    assert_v62_capture_probe_clean(page)
    return cursor


def _release_mic(page: Page, pointer_id: int, voice_cursor: int) -> None:
    """Let go, which is what completes an utterance and sends it."""
    mic = page.locator("#mic")
    box = mic.bounding_box()
    assert box is not None, "the microphone button vanished before release"
    cast("_PointerDispatcher", mic).dispatch_event(
        "pointerup",
        {
            "pointerId": pointer_id,
            "isPrimary": True,
            "button": 0,
            "buttons": 0,
            "clientX": box["x"] + box["width"] / 2,
            "clientY": box["y"] + box["height"] / 2,
        },
    )
    page.wait_for_function(
        """cursor => window.__voice
          .slice(cursor)
          .some((event) => event[0] === 'end')""",
        arg=voice_cursor,
        timeout=5_000,
        polling=100.0,  # rAF poll stalls on emulator Chrome (see _await_mic_loop)
    )
    assert_v62_capture_probe_clean(page)


def _cancel_mic(page: Page, pointer_id: int, voice_cursor: int) -> None:
    """End the calibration hold WITHOUT sending anything.

    Cancelled and not released, and this is the whole reason the presses here
    are dispatched pointer events rather than `page.mouse`: a release completes
    an utterance and sends a real voice message, and every test in this file
    counts user bubbles. A calibration press that sent one would put a second
    bubble on screen and red the lane for a reason that has nothing to do with
    the app.
    """
    mic = page.locator("#mic")
    cast("_PointerDispatcher", mic).dispatch_event(
        "pointercancel",
        {
            "pointerId": pointer_id,
            "isPrimary": True,
            "button": 0,
            "buttons": 0,
        },
    )
    page.wait_for_function(
        """cursor => window.__voice
          .slice(cursor)
          .some((event) => event[0] === 'end' && event[1] === true)""",
        arg=voice_cursor,
        timeout=5_000,
        polling=100.0,  # rAF poll stalls on emulator Chrome (see _await_mic_loop)
    )
    assert_v62_capture_probe_clean(page)


def _await_mic_loop(page: Page, predicate: str, argument: object, failure: str) -> None:
    """Wait on the microphone's own state, and say what it was if it never came."""
    try:
        page.wait_for_function(
            predicate,
            arg=argument,
            timeout=ALIGNMENT_CEILING_MS,
            # headless-emulator Chrome stalls the default rAF poll, so the
            # evidence-backed waits here use a timer poll (same trick as the
            # DOM-direct input drive): the page-wide rAF/compositor deficit.
            polling=100.0,
        )
    except PlaywrightTimeoutError:
        assert_v62_capture_probe_clean(page)
        loop = page.evaluate("() => window.__micLoop")
        raise AssertionError(f"{failure}: {loop!r}") from None


def _say_the_sentence(page: Page) -> int:
    """Hold the halo across exactly one whole rendition of the recording.

    Chromium's fake microphone loops the WAV from the moment the browser starts
    and never stops, so pressing at a wall-clock instant presses at an arbitrary
    point in a sentence. Held for a constant, that capture carries a partial
    rendition at each end, and the detector is free to segment on a partial one —
    which is how "I had a long day and I would like to talk about it." was once
    written down as "i have it, thinking about it."

    So the boundaries are observed rather than assumed. A calibration press waits
    until the stream has been through speech and back to silence, then is
    cancelled; the transition counts at that moment are the baseline. The real
    press therefore begins in silence, and is held until both counts have moved
    past that baseline with the stream quiet again — one whole rendition, with
    silence either side of it, every time rather than on average.
    """
    calibration_cursor = _press_mic(page, _CALIBRATION_POINTER_ID)
    _await_mic_loop(
        page,
        """() => window.__micLoop.speechTransitions >= 1
          && window.__micLoop.quietTransitions >= 1
          && window.__micLoop.state === 'quiet'""",
        None,
        "the microphone never reached a silence to start speaking from",
    )
    _cancel_mic(page, _CALIBRATION_POINTER_ID, calibration_cursor)

    baseline = cast(
        "Mapping[str, object]",
        page.evaluate(
            """() => ({
              speech: window.__micLoop.speechTransitions,
              quiet: window.__micLoop.quietTransitions,
              samples: window.__micLoop.pcmSamples,
              loop: window.__fakeMicLoopSamples,
            })"""
        ),
    )
    speech = baseline.get("speech")
    quiet = baseline.get("quiet")
    assert type(speech) is int, (
        f"the microphone's speech-transition count was not a number: {baseline!r}"
    )
    assert type(quiet) is int, (
        f"the microphone's quiet-transition count was not a number: {baseline!r}"
    )
    samples = baseline.get("samples")
    assert type(samples) is int, (
        f"the microphone's PCM-sample count was not a number: {baseline!r}"
    )
    loop_samples = baseline.get("loop")
    assert type(loop_samples) is int, (
        f"the fake microphone's loop length was not a number: {baseline!r}"
    )
    assert loop_samples > 0, (
        f"the fake microphone's loop length was not positive: {baseline!r}"
    )

    voice_cursor = _press_mic(page, _SPEAKING_POINTER_ID)
    _await_mic_loop(
        page,
        """counts => window.__micLoop.speechTransitions > counts.speech
          && window.__micLoop.quietTransitions > counts.quiet
          && window.__micLoop.state === 'quiet'
          && window.__micLoop.quietSamples >= counts.tail
          && window.__micLoop.pcmSamples - counts.samples >= counts.loop""",
        {
            "speech": speech,
            "quiet": quiet,
            "tail": TRAILING_SILENCE_SAMPLES,
            "samples": samples,
            "loop": loop_samples,
        },
        "the recording never played a whole sentence through while I held the button",
    )
    observed_samples = page.evaluate(
        "start => window.__micLoop.pcmSamples - start", samples
    )
    assert type(observed_samples) is int, (
        f"the observed PCM span was not a number: {observed_samples!r}"
    )
    assert observed_samples >= loop_samples, (
        f"the observed PCM span was {observed_samples}, below one loop ({loop_samples})"
    )
    _release_mic(page, _SPEAKING_POINTER_ID, voice_cursor)
    return observed_samples


# Driving one real spoken turn at the shipped client is not this file's private
# business any more: AC-5's reload test needs the same three steps, and a second
# copy of them would be a second thing to keep true. Exported under public names
# rather than reached for through the underscored ones, so the sharing is a
# decision recorded here instead of a convention broken over there.
watch_the_wire = _watch_the_wire
start_new_conversation = _start_new_conversation
say_the_sentence = _say_the_sentence
# Exported for laness that must install the SAME loop probe but cannot take a
# speaking fixture — the Android T2 lane reaches Chrome over CDP and wires its
# own microphone, so it needs the probe installed beside it rather than via a
# host browser fixture. One copy, kept true, not a second one to drift.
mic_loop_probe = _MIC_LOOP_PROBE


def _watch_the_speaker(page: Page) -> None:
    """Keep hold of the peer connections so their audio can be asked about later.

    Reaching past the screen, and deliberately: whether sound came out of the
    speaker is not rendered anywhere, and this lane exists precisely because
    what is on screen has been agreeing with a broken app. The wrapper only
    remembers the connections the app makes — it stands in for nothing, answers
    nothing, and changes nothing about the call.
    """
    page.add_init_script(
        """
        window.__peers = [];
        const Native = window.RTCPeerConnection;
        window.RTCPeerConnection = class extends Native {
          constructor(...args) {
            super(...args);
            window.__peers.push(this);
          }
        };
        """
    )


def _sound_out_of_the_speaker(page: Page) -> float:
    """How much sound has actually arrived to be played, over every connection.

    Audio energy rather than bytes: a stream can carry packets and carry
    silence in them, and a companion that mouths its answer is as much use as
    one that says nothing. Summed over connections because a turn that outlived
    a reconnect is answered over the second one.
    """
    return cast(
        float,
        page.evaluate(
            """async () => {
                let energy = 0;
                for (const peer of (window.__peers || [])) {
                  const report = await peer.getStats();
                  for (const stat of report.values()) {
                    if (stat.type !== 'inbound-rtp') continue;
                    if (stat.kind && stat.kind !== 'audio') continue;
                    if (stat.mediaType && stat.mediaType !== 'audio') continue;
                    if (Number.isFinite(stat.totalAudioEnergy)) {
                      energy += stat.totalAudioEnergy;
                    }
                  }
                }
                return energy;
            }"""
        ),
    )


def _wait_to_be_spoken_to(page: Page, budget_ms: int) -> float:
    """Wait until sound has come out of the speaker, and say how much."""
    deadline = time.monotonic() + budget_ms / 1000
    energy = 0.0
    while time.monotonic() < deadline:
        energy = _sound_out_of_the_speaker(page)
        if energy > 0:
            return energy
        page.wait_for_timeout(250)
    return energy


def _spoken_words_on_screen(page: Page) -> str:
    """Everything the page is showing as having come from me."""
    return " ".join(
        page.locator(".msg.user").all_text_contents()
        + [
            value or ""
            for value in page.locator(".msg.user").evaluate_all(
                "nodes => nodes.map(n => n.dataset.transcript ?? '')"
            )
        ]
    ).lower()


#: The placeholder bubble the app adds the instant a press ends, before any of
#: the owner's words exist. `ensurePendingAudioTurnBubble` marks it, and
#: `discardAudioTurn` removes it once the server has the turn durably.
_PLACEHOLDER_BUBBLE = ".msg.user[data-voice-pending]"
#: Long enough that a placeholder still standing has stopped waiting on an ack
#: and started being stuck, short enough not to stretch the lane. AC-5 allows a
#: pending message 30s to resolve, so this is nowhere near a verdict on it —
#: it is the difference between "cleared in a few frames" and "worth measuring
#: properly under AC-5", which is exactly the question the two-bubble reading
#: left open.
_PLACEHOLDER_SETTLE_MS = 2_000


def _how_long_the_placeholder_lingers(page: Page) -> float | None:
    """How long after the words appear the pending bubble is still up.

    `None` means it outlasted the sample — not that it never goes, which this
    window is far too short to claim. The owner's words and the server's durable
    acceptance arrive on different messages, so both bubbles standing at once is
    expected for some interval; the number is what says whether that interval is
    a few frames or something AC-5 needs to look at.
    """
    started = time.monotonic()
    deadline = started + _PLACEHOLDER_SETTLE_MS / 1000
    while time.monotonic() < deadline:
        if page.locator(_PLACEHOLDER_BUBBLE).count() == 0:
            return round((time.monotonic() - started) * 1000, 1)
        page.wait_for_timeout(25)
    return None


def _emit_ac3_assertion(
    page: Page,
    *,
    stopped_speaking: float,
    bubble_after_ms: float,
    pattern: re.Pattern[str],
    input_samples: int,
) -> tuple[str, int]:
    """Emit AC-3's binding outcome and return its assertion inputs."""
    words_after_ms = (time.monotonic() - stopped_speaking) * 1000
    heard = _spoken_words_on_screen(page)
    bubbles_when_the_words_landed = page.locator(".msg.user").count()
    placeholder_cleared_after_ms = _how_long_the_placeholder_lingers(page)
    bubbles_once_it_settled = page.locator(".msg.user").count()
    # AC-5 owns timing; AC-3's verdict is only the final phrase and message count.
    print(
        "GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-3",
                "evaluated": True,
                "budget_ms": HEARD_BUDGET_MS,
                "bubble_after_ms": round(bubble_after_ms, 1),
                "words_after_ms": round(words_after_ms, 1),
                "headroom_ms": round(HEARD_BUDGET_MS - words_after_ms, 1),
                "ran_out_of_budget": words_after_ms > HEARD_BUDGET_MS,
                "heard": heard,
                "input_samples": input_samples,
                "input_seconds": round(input_samples / 16_000, 3),
                "passed": bool(pattern.search(heard)) and bubbles_once_it_settled == 1,
                "bubbles_when_the_words_landed": bubbles_when_the_words_landed,
                "placeholder_cleared_after_ms": placeholder_cleared_after_ms,
                "bubbles_once_it_settled": bubbles_once_it_settled,
            },
            sort_keys=True,
        )
    )
    return heard, bubbles_once_it_settled


def _assert_playback_control(page: Page, role: str, phase: str) -> None:
    """Require one role's control inside AC-4's measured DOM window."""
    try:
        page.wait_for_function(
            """role => (window.__ac4PlaybackWindows || [])
              .some((item) => item.role === role)""",
            arg=role,
            timeout=CONNECT_BUDGET_MS,
        )
    except PlaywrightTimeoutError:
        # The DOM alone cannot say whether a missing message was never sent by
        # the server or was sent and not drawn. Asking the server for the same
        # conversation the screen is showing separates them, and the id is only
        # recoverable from a bubble's own archive url.
        state = page.evaluate(
            """async () => {
              const messages = [...document.querySelectorAll('.msg')].map((node) => ({
                className: node.className,
                transcript: node.dataset.transcript || null,
                audioUrl: node.dataset.audioUrl || null,
                text: node.textContent,
              }));
              const withUrl = messages.find((item) => item.audioUrl);
              const id = withUrl
                ? (withUrl.audioUrl.match(/sessions\\/([0-9a-f]+)\\//) || [])[1]
                : null;
              let stored = null;
              if (id) {
                try {
                  const response = await fetch(`/api/sessions/${id}`, {cache: 'no-store'});
                  const body = await response.json();
                  stored = {
                    status: response.status,
                    turns: (body.turns || []).map((turn) => ({
                      role: turn.role,
                      words: (turn.text || '').slice(0, 40),
                    })),
                  };
                } catch (error) {
                  stored = {error: String(error)};
                }
              }
              return {
                windows: window.__ac4PlaybackWindows || [],
                messages,
                openSession: id,
                stored,
              };
            }"""
        )
        raise AssertionError(
            f"AC-4 {phase} {role} message never appeared: {state!r}"
        ) from None
    page.wait_for_function(
        """([role, budget]) => {
          const witness = (window.__ac4PlaybackWindows || [])
            .filter((item) => item.role === role).at(-1);
          return witness && (
            witness.controlAt !== null
            || performance.now() - witness.appearedAt > budget
          );
        }""",
        arg=[role, PLAYBACK_CONTROL_BUDGET_MS],
        timeout=PLAYBACK_CONTROL_BUDGET_MS + 1_000,
    )
    witness = cast(
        "Mapping[str, object]",
        page.evaluate(
            """role => (window.__ac4PlaybackWindows || [])
              .filter((item) => item.role === role).at(-1)""",
            role,
        ),
    )
    appeared_at = witness.get("appearedAt")
    control_at = witness.get("controlAt")
    assert type(appeared_at) in (int, float), (
        f"AC-4 {phase} {role} appearance was not measured: {witness!r}"
    )
    appeared = cast("int | float", appeared_at)
    control = (
        cast("int | float", control_at) if type(control_at) in (int, float) else None
    )
    delta_ms = float(control) - float(appeared) if control is not None else None
    passed = delta_ms is not None and delta_ms <= PLAYBACK_CONTROL_BUDGET_MS
    dom_state: object = None
    if not passed:
        # Why the control never rendered: did the bubble carry data-audio-url at
        # all (server-frame shape), or carry it with no wave attached (observer
        # shape)? Without this the two mechanisms read identically as `null`.
        dom_state = page.evaluate(
            """() => ({
              bubbles: [...document.querySelectorAll('.msg')].map((node) => ({
                className: node.className,
                audioUrl: node.dataset.audioUrl || null,
                hasWave: Boolean(node.querySelector('.play-button')),
                transcript: (node.dataset.transcript || '').slice(0, 80),
                dataset: {...node.dataset},
                text: (node.textContent || '').slice(0, 80),
              })),
              peerConnectionId: typeof peerConnectionId === 'undefined'
                ? null : peerConnectionId,
              frames: (window.__received || [])
                .filter((m) => ['transcript', 'transcript_audio', 'audio_turn_ack',
                  'session'].includes(m.type))
                .map((m) => ({
                  type: m.type, role: m.role ?? null, id: m.id ?? null,
                  session_id: m.session_id ?? null, has_audio: m.has_audio ?? null,
                  turn_id: m.turn_id ?? null, pc_id: m.pc_id ?? null,
                  status: m.status ?? null, text_length: (m.text || '').length,
                })),
            })"""
        )
    print(
        "GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-4",
                "claim": "playback_control",
                "phase": phase,
                "role": role,
                "evaluated": True,
                "budget_ms": PLAYBACK_CONTROL_BUDGET_MS,
                "appeared_at_ms": round(float(appeared), 1),
                "control_at_ms": (
                    round(float(control), 1) if control is not None else None
                ),
                "delta_ms": round(delta_ms, 1) if delta_ms is not None else None,
                "passed": passed,
            },
            sort_keys=True,
        )
    )
    assert passed, (
        f"the {phase} {role} voice message had no working playback control "
        f"within {PLAYBACK_CONTROL_BUDGET_MS}ms of appearing: {witness!r} "
        f"dom={dom_state!r}"
    )


def _assert_audio_plays(page: Page, role: str, phase: str) -> None:
    """Click one role's player and require a resolved, advancing media element."""
    button = page.locator(f".msg.{role} .play-button").last
    audio_url = button.get_attribute("data-audio-url")
    assert audio_url, f"the {phase} {role} playback control had no audio URL"
    cursor = page.evaluate("() => (window.__ac4MediaPlays || []).length")
    assert type(cursor) is int, f"the media-play cursor was invalid: {cursor!r}"
    button.click()
    try:
        page.wait_for_function(
            """([url, cursor]) => {
              const absolute = new URL(url, document.baseURI).href;
              const audio = [...document.querySelectorAll('audio[hidden]')]
                .find((item) => item.src === absolute);
              const play = (window.__ac4MediaPlays || []).slice(cursor)
                .find((item) => item.hidden && item.media === audio);
              return Boolean(
                audio && play && play.rejected === null
                && (audio.currentTime > 0.05 || (audio.ended && audio.duration > 0))
              );
            }""",
            arg=[audio_url, cursor],
            timeout=PLAYBACK_START_BUDGET_MS,
        )
    except PlaywrightTimeoutError:
        pass
    witness = cast(
        "Mapping[str, object]",
        page.evaluate(
            """([url, cursor]) => {
              const absolute = new URL(url, document.baseURI).href;
              const audio = [...document.querySelectorAll('audio[hidden]')]
                .find((item) => item.src === absolute);
              const play = (window.__ac4MediaPlays || []).slice(cursor)
                .find((item) => item.hidden && item.media === audio);
              const net = performance.getEntriesByType('resource')
                .filter((entry) => entry.name === absolute)
                .map((entry) => ({
                  start: Math.round(entry.startTime),
                  dur: Math.round(entry.duration),
                  transfer: entry.transferSize,
                  decoded: entry.decodedBodySize,
                }));
              return {
                url: absolute,
                play_called: Boolean(play),
                play_resolved: play?.resolved === true,
                play_rejected: play?.rejected ?? null,
                current_time: audio?.currentTime ?? null,
                duration: audio?.duration ?? null,
                ended: audio?.ended === true,
                net,
                // A `play()` that never settles and a `play()` that was never
                // going to fetch look identical in the four fields above. These
                // separate them: NETWORK_NO_SOURCE (3) with HAVE_NOTHING (0) is
                // an element that rejected its own source, NETWORK_LOADING (2)
                // is a fetch that started and did not finish, and NETWORK_IDLE
                // (1) after a `load()` is the stall the shipped `load()` in
                // `companion.js` was added to prevent.
                network_state: audio?.networkState ?? null,
                ready_state: audio?.readyState ?? null,
                media_error: audio?.error
                  ? {code: audio.error.code, message: audio.error.message}
                  : null,
                src: audio?.getAttribute('src') ?? null,
                current_src: audio?.currentSrc ?? null,
                connected: audio?.isConnected ?? null,
                // Chromium defers media loading for a document it considers
                // hidden, which a just-reloaded page in this lane can be.
                visibility: document.visibilityState,
              };
            }""",
            [audio_url, cursor],
        ),
    )
    current_time = witness.get("current_time")
    duration = witness.get("duration")
    current = (
        cast("int | float", current_time)
        if type(current_time) in (int, float)
        else None
    )
    media_duration = (
        cast("int | float", duration) if type(duration) in (int, float) else None
    )
    passed = bool(
        witness.get("play_called") is True
        and witness.get("play_rejected") is None
        and (
            (current is not None and float(current) > 0.05)
            or (
                witness.get("ended") is True
                and media_duration is not None
                and float(media_duration) > 0
            )
        )
    )
    print(
        "GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-4",
                "claim": "audio_playback",
                "phase": phase,
                "role": role,
                "evaluated": True,
                "budget_ms": PLAYBACK_START_BUDGET_MS,
                "play_resolved": witness.get("play_resolved"),
                "play_called": witness.get("play_called"),
                "play_rejected": witness.get("play_rejected"),
                "net": witness.get("net"),
                "network_state": witness.get("network_state"),
                "ready_state": witness.get("ready_state"),
                "media_error": witness.get("media_error"),
                "src": witness.get("src"),
                "current_src": witness.get("current_src"),
                "connected": witness.get("connected"),
                "visibility": witness.get("visibility"),
                "current_time": current_time,
                "duration": duration,
                "ended": witness.get("ended"),
                "passed": passed,
            },
            sort_keys=True,
        )
    )
    assert passed, f"the {phase} {role} archived audio did not play: {witness!r}"


def _assert_archived_duration_labels(page: Page) -> tuple[str, str]:
    labels: list[str] = []
    for role in ("user", "assistant"):
        message = page.locator(f".msg.{role}").last
        url = message.locator(".play-button").get_attribute("data-audio-url")
        assert url
        response = page.request.get(url)
        assert response.ok
        with wave.open(BytesIO(response.body()), "rb") as wav:
            seconds = int(wav.getnframes() / wav.getframerate() + 0.5)
        expected = f"{seconds // 60}:{seconds % 60:02d}"
        assert seconds > 0
        expect(message.locator(".voice-duration")).to_have_text(expected)
        labels.append(expected)
    return labels[0], labels[1]


def _assert_duration_labels_survive_a_rapid_switch(
    page: Page, labels: tuple[str, str]
) -> None:
    user = page.locator(".msg.user .play-button").last
    if user.get_attribute("data-i18n-aria") == "pauseAudio":
        user.click()
    selected = page.evaluate(
        """() => {
          const user = [...document.querySelectorAll(".msg.user .play-button")].at(-1);
          const assistant = [...document.querySelectorAll(".msg.assistant .play-button")].at(-1);
          user.click();
          assistant.click();
          const players = [...document.querySelectorAll("audio[hidden]")]
            .filter((audio) => audio.src.includes("/turns/"));
          return players.length === 1 && players[0].src === assistant.dataset.audioUrl;
        }"""
    )
    assert selected is True
    page.wait_for_function(
        """() => {
          const assistant = [...document.querySelectorAll(".msg.assistant .play-button")].at(-1);
          return [...document.querySelectorAll("audio[hidden]")].some((audio) =>
            audio.currentSrc === assistant.dataset.audioUrl && audio.readyState >= 1
          );
        }""",
        timeout=PLAYBACK_START_BUDGET_MS,
    )
    for role, expected in zip(("user", "assistant"), labels, strict=True):
        expect(page.locator(f".msg.{role} .voice-duration").last).to_have_text(expected)


def _assert_playback_surface(page: Page, phase: str) -> None:
    """Verify both voice-message players and their audio in one rendered phase."""
    for role in ("user", "assistant"):
        _assert_playback_control(page, role, phase)
        _assert_audio_plays(page, role, phase)


def _session_id_from_player(page: Page) -> str:
    """Read the durable conversation ID from the rendered audio contract."""
    audio_url = page.locator(".msg.user .play-button").last.get_attribute(
        "data-audio-url"
    )
    assert audio_url, "the live user player had no durable audio URL"
    match = re.search(r"/api/sessions/([^/]+)/turns/[^/]+/audio(?:$|\?)", audio_url)
    assert match is not None, f"the live user audio URL was malformed: {audio_url!r}"
    return match.group(1)


def _open_stored_conversation(page: Page, session_id: str) -> None:
    """Open one durable conversation through the owner's history controls."""
    history = page.locator("#history")
    opened_slideover = history.is_visible()
    if opened_slideover:
        history.click()
    card = page.locator(f'[data-session-id="{session_id}"] .session-card')
    expect(card).to_be_visible(timeout=CONNECT_BUDGET_MS)
    card.click()
    if opened_slideover:
        expect(page.locator("#sessions-panel")).to_be_hidden()


@pytest.mark.browser_process_isolated
def test_both_voice_messages_have_working_playback_live_and_after_returning(
    loop_aligned_speaking_page: Page, real_voice_server: str
) -> None:
    """AC-4: both sides play within 2s, after restart, and after re-entry."""
    page = loop_aligned_speaking_page
    _start_new_conversation(page, real_voice_server)

    _say_the_sentence(page)
    expect(
        page.locator(".msg.user:not([data-voice-pending]):not([data-voice-unheard])")
    ).to_have_count(1, timeout=TURN_SETTLE_TIMEOUT_MS)
    # Assert the user half as soon as its final bubble exists. Waiting for the
    # model first would let a missing user control hide behind a minute of LLM work.
    _assert_playback_control(page, "user", "live")

    _wait_to_be_answered(page, 0, TURN_SETTLE_TIMEOUT_MS)
    _assert_playback_control(page, "assistant", "live")
    live_labels = _assert_archived_duration_labels(page)
    for role in ("user", "assistant"):
        _assert_audio_plays(page, role, "live")
    _assert_duration_labels_survive_a_rapid_switch(page, live_labels)
    session_id = _session_id_from_player(page)

    page.reload(wait_until="domcontentloaded")
    expect(page.locator("#mic")).to_be_visible(timeout=CONNECT_BUDGET_MS)
    page.locator("#mic").click()
    expect(page.locator("#status")).to_have_text("listening", timeout=CONNECT_BUDGET_MS)
    expect(
        page.locator(
            ".msg.user:not([data-voice-pending]):not([data-voice-unheard])"
            ":not([data-voice-unsent])"
        )
    ).to_have_count(1, timeout=CONNECT_BUDGET_MS)
    expect(page.locator(".msg.assistant")).to_have_count(1, timeout=CONNECT_BUDGET_MS)
    assert _assert_archived_duration_labels(page) == live_labels
    _assert_playback_surface(page, "after_restart")

    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text("listening", timeout=CONNECT_BUDGET_MS)
    expect(
        page.locator(
            ".msg:not([data-voice-pending]):not([data-voice-unheard])"
            ":not([data-voice-unsent])"
        )
    ).to_have_count(0, timeout=CONNECT_BUDGET_MS)
    page.evaluate(
        """() => {
          window.__ac4PlaybackWindows = [];
          window.__ac4MediaPlays = [];
        }"""
    )
    _open_stored_conversation(page, session_id)
    assert _assert_archived_duration_labels(page) == live_labels
    _assert_playback_surface(page, "after_reentry")


def test_i_say_something_and_the_companion_writes_down_what_i_said(
    loop_aligned_speaking_page: Page, real_voice_server: str
) -> None:
    """The point: the words I spoke are the words it heard.

    This is the assertion no other lane in this repo can make. Delivery and
    confirmation are already covered — a turn arrives whole and is acked — and
    all of that was green through the whole period the app was unusable,
    because a turn that arrives and is transcribed to nothing is a turn that
    arrived.
    """
    page = loop_aligned_speaking_page
    _start_new_conversation(page, real_voice_server)

    input_samples = _say_the_sentence(page)
    # The clock starts where the app's work starts. Starting it at the press
    # would fold in the calibration hold, which waits an unbounded time for the
    # fake microphone's loop to come round to a silence — Chromium's audio
    # timing, not this app's, and not what HEARD_BUDGET_MS is a claim about.
    stopped_speaking = time.monotonic()

    pattern = re.compile("|".join(re.escape(phrase) for phrase in SPOKEN_PHRASES))
    bubble_after_ms = 0.0
    try:
        expect(page.locator(".msg.user")).to_have_count(
            1, timeout=TURN_SETTLE_TIMEOUT_MS
        )
        bubble_after_ms = (time.monotonic() - stopped_speaking) * 1000
        page.wait_for_function(
            """([phrases]) => {
                const said = Array.from(document.querySelectorAll('.msg.user'))
                  .map((n) => (n.textContent || '') + ' ' + (n.dataset.transcript || ''))
                  .join(' ')
                  .toLowerCase();
                return phrases.some((phrase) => said.includes(phrase));
            }""",
            arg=[list(SPOKEN_PHRASES)],
            timeout=TURN_SETTLE_TIMEOUT_MS,
        )
    except (AssertionError, PlaywrightTimeoutError) as error:
        bubble_after_ms = (time.monotonic() - stopped_speaking) * 1000
        _emit_ac3_assertion(
            page,
            stopped_speaking=stopped_speaking,
            bubble_after_ms=bubble_after_ms,
            pattern=pattern,
            input_samples=input_samples,
        )
        if isinstance(error, AssertionError):
            raise
        raise AssertionError(
            f"The turn never settled within {TURN_SETTLE_TIMEOUT_MS / 1000:.0f}s. "
            f"The app wrote down {_spoken_words_on_screen(page)!r}, "
            f"the server said {_what_the_server_said(page)}, "
            f"and what I sent was {_what_i_actually_sent(page)}."
        ) from None
    heard, bubbles_once_it_settled = _emit_ac3_assertion(
        page,
        stopped_speaking=stopped_speaking,
        bubble_after_ms=bubble_after_ms,
        pattern=pattern,
        input_samples=input_samples,
    )
    assert pattern.search(heard), (
        f"I said {SPOKEN_SENTENCE!r}, the app wrote down {heard!r}, "
        f"the server said {_what_the_server_said(page)}, "
        f"the words it sent were {_words_the_server_sent(page)}, "
        f"and what I sent was {_what_i_actually_sent(page)}.\n"
        f"How the screen got that way: {_how_the_bubble_got_there(page)}"
    )
    assert bubbles_once_it_settled == 1, (
        f"the spoken turn settled as {bubbles_once_it_settled} user messages"
    )


def test_i_say_something_and_the_companion_answers_me(
    loop_aligned_speaking_page: Page, real_voice_server: str
) -> None:
    """The point: I get an answer back, in words, to the thing I said.

    A companion that hears and says nothing is the same silence as one that
    never heard, so hearing is only half of it. This waits for the reply to be
    written, which is the last link in the chain the owner is standing at the
    end of.
    """
    page = loop_aligned_speaking_page
    _start_new_conversation(page, real_voice_server)
    already = page.locator(".msg.assistant").count()

    _say_the_sentence(page)

    _wait_to_be_answered(page, already, TURN_SETTLE_TIMEOUT_MS)
    answer = (page.locator(".msg.assistant").last.text_content() or "").strip()
    assert answer, "the companion produced an empty reply"
    # An answer, yes, but not *that* one. The companion now says out loud when
    # it could not make out a word, which is right for the owner and would be
    # a hole in this test: a recogniser that returned nothing every time would
    # leave the lane green, since something was always said back. What this
    # test is standing at the end of is the chain that produces a real reply.
    assert unheard.what_to_say("en") not in answer, (
        f"I said {SPOKEN_SENTENCE!r} clearly and the only thing that came "
        f"back was the companion telling me it could not make out a word. "
        f"The app wrote down {_spoken_words_on_screen(page)!r} of what I said."
    )


def test_i_say_something_and_the_companion_says_it_back_out_loud(
    loop_aligned_speaking_page: Page, real_voice_server: str
) -> None:
    """The point: the answer is spoken, not merely written.

    Every assertion in this lane, and in every lane before it, reads the
    screen. That is half the app. The owner is holding a phone to their ear —
    a companion whose reply appears as a bubble and never reaches the speaker
    is broken in exactly the way none of these tests could see, and the suite
    stayed green through several such days.

    So this asks the connection itself what came back: not that packets
    arrived, but that they carried sound. A silent stream is a silent room.
    """
    page = loop_aligned_speaking_page
    _watch_the_speaker(page)
    _start_new_conversation(page, real_voice_server)
    already = page.locator(".msg.assistant").count()

    _say_the_sentence(page)

    _wait_to_be_answered(page, already, TURN_SETTLE_TIMEOUT_MS)
    heard = _wait_to_be_spoken_to(page, SPOKEN_REPLY_BUDGET_MS)

    assert heard > 0, (
        "the companion wrote me an answer and never said a word of it out loud"
    )


def test_the_answer_arrives_before_i_would_have_given_up(
    loop_aligned_speaking_page: Page, real_voice_server: str
) -> None:
    """The point: an answer that arrives eventually is not the same as working.

    Every other test here waits as long as it takes and calls that a pass, so
    the whole time this app answered in minutes it was green. What the owner
    experiences is not whether the reply exists but how long they sit in silence
    holding a phone, so the wait itself is the assertion, measured from the
    moment they let go of the button — which is the moment they start waiting.

    It fails loudly with the number, because "too slow" is only actionable if it
    says how slow.
    """
    page = loop_aligned_speaking_page
    _start_new_conversation(page, real_voice_server)
    already = page.locator(".msg.assistant").count()

    _say_the_sentence(page)
    released = time.monotonic()

    _wait_to_be_answered(page, already, ANSWER_BUDGET_MS)
    waited = time.monotonic() - released

    assert waited * 1000 <= ANSWER_BUDGET_MS, (
        f"I let go of the button and waited {waited:.1f}s to be answered"
    )


def test_nothing_is_left_waiting_after_a_real_sentence(
    loop_aligned_speaking_page: Page, real_voice_server: str
) -> None:
    """The point: the bubble from my screenshot does not survive a real turn.

    The owner's photograph of this app broken is a column of messages reading
    "waiting for the connection". A turn that is heard and answered clears; one
    that is refused says why. Either settles. Still waiting is the failure.

    The message has to be there before "nothing is waiting" means anything: an
    empty conversation has nothing waiting in it either, and would have passed
    this test every day the app dropped every word spoken into it.
    """
    page = loop_aligned_speaking_page
    _start_new_conversation(page, real_voice_server)

    _say_the_sentence(page)

    gate = GateMarker(
        "AC-5",
        "no-waiting-bubble-after-real-sentence",
        start="spoken utterance released",
        end="user turn settled",
        server=real_voice_server,
    )
    try:
        expect(page.locator(".msg.user")).to_have_count(
            1, timeout=TURN_SETTLE_TIMEOUT_MS
        )
    except AssertionError:
        gate.measured["user_message_count"] = page.locator(".msg.user").count()
        gate.record({"user_message_present": False})
        raise
    gate.measured["user_message_count"] = 1
    gate.record({"user_message_present": True})
    try:
        expect(page.locator(".msg[data-voice-pending]")).to_have_count(
            0, timeout=TURN_SETTLE_TIMEOUT_MS
        )
    except AssertionError:
        gate.measured["pending_count"] = page.locator(
            ".msg[data-voice-pending]"
        ).count()
        gate.record({"no_pending_placeholder": False})
        raise
    gate.measured["pending_count"] = 0
    gate.record({"no_pending_placeholder": True})
    gate.emit()
