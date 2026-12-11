"""A spoken language switch changes the language of the very next reply.

Real English and Spanish WAVs enter through a browser MediaStream, cross the
real WebRTC/data-channel transport, and are decoded and answered by the real
STT, LLM, and TTS pipeline. The data-channel probe only observes shipped
messages; it never replaces either endpoint.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.transcript_identity import (
    IDENTITY_FLOOR,
    IDENTITY_MARGIN,
    identity_scores,
    transcripts_identify,
    word_recall,
)
from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
    trusted_mic_press,
)
from tests.utils import container_files
from tests.utils.gate_marker import GateMarker
from tests.utils.mic_keep_alive import MIC_KEEP_ALIVE_JS, assert_mic_keep_alive_is_exact
from therapy.dialogue.language_choice import label_language

pytestmark = pytest.mark.e2e

_AUDIO_DIR = Path(__file__).resolve().parents[2] / "data" / "audio"
CONNECT_CEILING_MS = 60_000
_TURN_CEILING_MS = 120_000

_INSTRUMENT_BODY = """
(() => {
  window.__voiceMessages = [];
  window.__voiceGestures = [];

  // The app wraps a connect failure in a `ConnectionAttemptError` and passes
  // the original along as the standard `cause`. A person reading DevTools can
  // open it; Playwright reads `message.text()`, which flattens to the wrapper
  // alone — so the lane sees "failed at remote_description" and never what
  // actually threw. Unwrapping the chain here is a limitation of this reader,
  // not a gap in the app: the console already carries the cause.
  const logError = console.error.bind(console);
  console.error = (...args) => {
    const unwrapped = [];
    for (const arg of args) {
      let cause = arg instanceof Error ? arg.cause : undefined;
      for (let depth = 0; cause && depth < 5; depth += 1) {
        unwrapped.push(`\\n  caused by ${cause.stack || cause}`);
        cause = cause instanceof Error ? cause.cause : undefined;
      }
    }
    logError(...args, ...unwrapped);
  };

  // The app fails a connect when ICE gathering finishes with no relay
  // candidate, and says exactly that -- but not which candidates it did get,
  // nor which relay it was dialling, so the same message covers "the TURN
  // server refused us", "we asked the wrong host" and "gathering ended before
  // the allocation answered". Those have different fixes. Gathering starts at
  // `setLocalDescription`, so that is where the watch is attached: one line per
  // candidate, plus the server list the peer was actually built with.
  // Buffered on purpose. Gathering is decided inside ~100ms, and a console call
  // per candidate is ~25 CDP round-trips inside that window — enough to move the
  // race this trace exists to observe. Every line is timestamped in-page and the
  // whole batch leaves as one message once gathering settles.
  let peerSeq = 0;
  const setLocalDescription = RTCPeerConnection.prototype.setLocalDescription;
  RTCPeerConnection.prototype.setLocalDescription = function (...args) {
    if (!this.__iceWatch) {
      const id = (this.__iceWatch = (peerSeq += 1));
      const configured = this.getConfiguration ? this.getConfiguration() : {};
      const urls = (configured.iceServers || []).flatMap((s) => s.urls || []);
      const opened = performance.now();
      const trace = [`servers ${JSON.stringify(urls)}`];
      // Anything noted after the batch has gone out gets its own line rather
      // than being dropped. Gathering settles before the answer arrives on some
      // runs and after it on others, and an instrument that can only record the
      // second ordering would report that ordering on every run it reports at
      // all — which is the trap this campaign keeps rebuilding.
      const note = (line) => {
        const stamped = `+${(performance.now() - opened).toFixed(1)}ms ${line}`;
        if (flushed) console.info(`[ice] pc#${id} late ${stamped}`);
        else trace.push(stamped);
      };
      let flushed = false;
      const flush = () => {
        if (flushed) return;
        flushed = true;
        const relays = trace.filter((l) => l.includes("typ relay")).length;
        console.info(`[ice] pc#${id} relays=${relays}\\n  ${trace.join("\\n  ")}`);
      };
      // A failing attempt closes its peer; without this the trace of the run we
      // actually care about would be the one that never gets flushed.
      this.__iceFlush = flush;
      this.addEventListener("icecandidate", (event) => {
        // A null candidate is the end-of-gathering marker, not a candidate.
        if (!event.candidate) {
          note("(gathering ended)");
          flush();
          return;
        }
        note(event.candidate.candidate);
      });
      // The STUN/TURN server's own answer. Without this the trace can say only
      // "no relay arrived" and every reason for that looks identical; with it
      // the 401, the 486 and the plain socket error are three different lines.
      this.addEventListener("icecandidateerror", (event) => {
        note(
          `ERROR ${event.errorCode} ${event.errorText}` +
            ` url=${event.url} from=${event.address}:${event.port}`,
        );
      });
      this.addEventListener("icegatheringstatechange", () => {
        note(`gathering=${this.iceGatheringState}`);
        if (this.iceGatheringState === "complete") flush();
      });
      this.__iceNote = note;
    }
    return setLocalDescription.apply(this, args);
  };

  // The client applies the answer at app.js:3392 and only then waits for
  // gathering (:3413), so the answer lands INSIDE the gathering window. The
  // mechanism this was added to test — that applying the answer prunes BUNDLEd
  // transports and closes their TURN connections — is REFUTED: over 15 peers the
  // answer's position grades the relay COUNT cleanly and says nothing about the
  // failure, because failing peers get no relay for it to be early relative to.
  // The line stays because the answer is still the clock every other event in
  // this trace is read against, and a trace that omits it cannot be aligned with
  // the browser's own log.
  const setRemoteDescription = RTCPeerConnection.prototype.setRemoteDescription;
  RTCPeerConnection.prototype.setRemoteDescription = function (...args) {
    this.__iceNote?.(`setRemoteDescription(${args[0]?.type || "?"}) applied`);
    return setRemoteDescription.apply(this, args);
  };

  // Deferring the real close by 1500ms was tried here on 2026-08-16, to find out
  // whether a relay candidate would arrive after the app gives up. It does not
  // survive its own capability check and must NOT be reinstated as-is: six runs
  // went 6/6 green where the same head had been 3-red-in-10, and the relay counts
  // came back 3/7/8/4/4/6 against a prior population of only 0, 1, 4 and 12. An
  // instrument that suppresses the failure it was built to observe cannot be used
  // to interpret it. Detail in VERIFICATION.md, "Deferring the close does not
  // survive its capability check".
  const closePeer = RTCPeerConnection.prototype.close;
  RTCPeerConnection.prototype.close = function (...args) {
    this.__iceFlush?.();
    return closePeer.apply(this, args);
  };

  const createDataChannel = RTCPeerConnection.prototype.createDataChannel;
  RTCPeerConnection.prototype.createDataChannel = function (...args) {
    const dataChannel = createDataChannel.apply(this, args);
    dataChannel.addEventListener("message", (event) => {
      try { window.__voiceMessages.push(JSON.parse(event.data)); } catch {}
    });
    return dataChannel;
  };

  const micIsLive = (fixture) => (
    fixture?.destination?.stream?.getAudioTracks()[0]?.readyState === "live"
  );

  const ensureFixtureMic = () => {
    // A destination whose track has been stopped can never carry audio again,
    // and nothing revives it — so when that has happened, mint a new one. The
    // app stops the microphone on teardown, which is correct, and a real
    // browser answers the next getUserMedia with a fresh track; a fixture that
    // kept handing back the dead one turned every conversation restart into a
    // permanently deaf page, and the utterance that followed vanished with no
    // symptom but silence. The AudioContext is reused deliberately: contexts
    // are a limited resource and only the destination goes stale.
    if (!window.__fixtureMic) {
      window.__fixtureMic = { context: new AudioContext(), destination: null };
    }
    if (!micIsLive(window.__fixtureMic)) {
      window.__fixtureMic.destination =
        window.__fixtureMic.context.createMediaStreamDestination();
      const {context, destination} = window.__fixtureMic;
      window.__keepMicAlive(context, destination);
      if (navigator.userAgent.includes("Firefox/")) {
        window.__fixtureMic.clock?.stop();
        const clock = context.createOscillator();
        const inaudible = context.createGain();
        // Keep the Firefox render channel present across clips and their release tails.
        inaudible.gain.value = 1 / 131072;
        clock.connect(inaudible).connect(destination);
        clock.start();
        window.__fixtureMic.clock = clock;
      }
      window.__micRemints = (window.__micRemints || 0) + 1;
      console.info(
        `[fixture-mic] reminted #${window.__micRemints},`,
        `track ${window.__fixtureMic.destination.stream.getAudioTracks()[0]?.id}`,
      );
    }
    return window.__fixtureMic;
  };

  // A stopped track is the one microphone failure with no symptom of its own:
  // capture stays wired, the peer stays connected, the recording is silence,
  // and every log downstream reports the absence of speech rather than the end
  // of the device. `stop()` does not fire `ended` either, so a listener cannot
  // see it. Announcing the call, with the stack that made it, is the only way
  // the console can say who ended the microphone and when.
  const stopTrack = MediaStreamTrack.prototype.stop;
  MediaStreamTrack.prototype.stop = function (...args) {
    // Counted as well as announced. The warning names who ended the microphone,
    // which is what a human debugging a silent run needs; a test that wants to
    // assert it reached the post-teardown state needs a number it can read back.
    if (this.kind === "audio") {
      window.__micStops = (window.__micStops || 0) + 1;
    }
    console.warn(
      `[fixture-mic] stop() on ${this.kind} track, was ${this.readyState}`,
      new Error("stopped from").stack,
    );
    return stopTrack.apply(this, args);
  };

  navigator.mediaDevices.getUserMedia = async () => {
    const fixture = ensureFixtureMic();
    // While the track is live this hands the SAME stream to every caller, which
    // no real browser does — one call, one fresh track. So two OVERLAPPING
    // connect attempts share a track object here and share nothing in the
    // field, and whatever either of them does to the microphone happens to
    // both. Counting the handouts is what makes that visible: a run that asked
    // twice and a run that asked once are otherwise the same run from outside
    // the page. Sharing across a teardown is a different thing and is not done
    // — see `ensureFixtureMic`, which remints once the track has been stopped.
    window.__micHandouts = (window.__micHandouts || 0) + 1;
    const track = fixture.destination.stream.getAudioTracks()[0];
    console.info(
      `[fixture-mic] handout #${window.__micHandouts},`,
      `track ${track?.id} is ${track?.readyState}`,
    );
    return fixture.destination.stream;
  };

  let resumeForHold;
  document.addEventListener("pointerdown", event => {
    if (!event.isTrusted || !document.getElementById("mic")?.contains(event.target)) return;
    window.__voiceFixturePointerId = event.pointerId;
    resumeForHold = ensureFixtureMic().context.resume();
    void resumeForHold.catch(() => {});
  }, true);

  window.__playVoiceFixture = async (encoded) => {
    const fixture = ensureFixtureMic();
    if (!resumeForHold) throw new Error("fixture playback requires a trusted mic press");
    await resumeForHold;
    const bytes = Uint8Array.from(atob(encoded), (value) => value.charCodeAt(0));
    const buffer = await fixture.context.decodeAudioData(bytes.buffer);
    const source = fixture.context.createBufferSource();
    source.buffer = buffer;
    source.connect(fixture.destination);
    const ended = new Promise((resolve) => {
      source.addEventListener("ended", resolve, { once: true });
    });
    source.start();
    await ended;
  };

  let workerSequence = 0;
  window.Worker = new Proxy(Worker, {construct(target, args) {
    const worker = Reflect.construct(target, args);
    if (!String(args[0]).includes("/capture-v62/mic-capture-worker.js")) return worker;
    const sequence = ++workerSequence;
    const record = event => window.__voiceGestures.push({
      type: event.type, id: event.id, mode: event.mode, granted: event.granted, worker: sequence,
    });
    const post = worker.postMessage;
    worker.postMessage = function(message, ...rest) {
      if (!message?.replayed && ["arm", "promote", "release", "cancel", "draft", "interrupt", "policy"].includes(message?.type)) {
        record(message);
      }
      return Reflect.apply(post, this, [message, ...rest]);
    };
    worker.addEventListener("message", ({data}) => {
      if (["refused", "discarded", "draft", "not-recorded"].includes(data?.effect?.type)) record(data.effect);
    });
    return worker;
  }});
  document.addEventListener("pointerup", event => {
    if (document.getElementById("mic")?.contains(event.target)) {
      window.__voiceGestures.push({type: "pointer-up", pointerId: event.pointerId});
    }
  }, true);
  const terminal = event => ["release", "cancel", "draft", "interrupt", "refused", "discarded", "not-recorded"].includes(event.type)
    || (event.type === "policy" && event.granted === false);
  const sameHold = (event, arm) => event.worker === arm.worker
    && (event.id === arm.id || event.type === "interrupt");
  window.__voiceHoldStarted = after => {
    const events = window.__voiceGestures.slice(after);
    const arm = events.find(event => event.type === "arm" && event.mode === "manual");
    if (!arm) return null;
    const inputs = events.filter(event => sameHold(event, arm));
    if (inputs.some(terminal)) return null;
    return inputs.some(event => event.type === "promote" && event.mode === "hold") ? arm.id : null;
  };
  window.__voiceHoldReleased = (after, id, pointerId, releaseAfter) => {
    const events = window.__voiceGestures.slice(after);
    const armIndex = events.findIndex(event => event.type === "arm" && event.mode === "manual" && event.id === id);
    if (armIndex < 0) return false;
    const arm = events[armIndex];
    const promoted = events.findIndex((event, index) => index > armIndex && sameHold(event, arm)
      && event.type === "promote" && event.mode === "hold");
    const up = events.findIndex((event, index) => index > promoted && event.type === "pointer-up" && event.pointerId === pointerId
      && after + index >= releaseAfter);
    const end = events.findIndex((event, index) => index > armIndex && sameHold(event, arm) && terminal(event));
    return promoted > armIndex && up > promoted && end > up && events[end].type === "release";
  };
})();
"""

#: The fixture microphone script, ready to install as it stands. It carries the
#: keep-alive it calls (`ensureFixtureMic` -> `window.__keepMicAlive`), so no
#: importer can install it without its dependency and fail at the microphone.
INSTRUMENT = MIC_KEEP_ALIVE_JS + _INSTRUMENT_BODY + V62_CAPTURE_PROBE


def _audio_fixture(name: str) -> str:
    """Encode one checked-in utterance without involving the service worker."""
    assert name in {"one_sentence_16k.wav", "dia-largo.wav"}
    fixture = _AUDIO_DIR / name
    assert fixture.is_file(), f"missing spoken fixture: {fixture}"
    return base64.b64encode(fixture.read_bytes()).decode("ascii")


def _spoken_words(name: str) -> str:
    """What the synthesiser was told to say, as recorded when the WAV was made.

    Read from the manifest rather than written out here, because the assertion
    is only worth anything if the expected sentence comes from upstream of the
    recogniser. `tests/scripts/make_spoken_fixtures.py` writes both.
    """
    manifest = json.loads((_AUDIO_DIR / "spoken.json").read_text(encoding="utf-8"))
    entry = manifest.get(name)
    assert entry is not None, (
        f"{name} has no declared words in {_AUDIO_DIR / 'spoken.json'}; "
        "regenerate the fixtures with tests/scripts/make_spoken_fixtures.py"
    )
    return str(entry["text"])


def _messages(page: Page) -> list[Mapping[str, object]]:
    """Return every server message passively observed on the data channel."""
    return cast("list[Mapping[str, object]]", page.evaluate("window.__voiceMessages"))


def transcripts(page: Page, role: str) -> list[Mapping[str, object]]:
    return [
        message
        for message in _messages(page)
        if message.get("type") == "transcript" and message.get("role") == role
    ]


def wait_for_transcripts(page: Page, role: str, count: int) -> None:
    try:
        page.wait_for_function(
            """([role, count]) => window.__voiceMessages.filter(
              (message) => message?.type === "transcript" && message.role === role
            ).length >= count""",
            arg=[role, count],
            timeout=_TURN_CEILING_MS,
        )
    except PlaywrightTimeoutError:
        kept = page.evaluate(
            """() => typeof captureRecoveryStore === "undefined" ? [] :
              captureRecoveryStore.items().map(({record: {effect}}) => ({
                id: effect.id, type: effect.type, reason: effect.reason,
                pcmBytes: effect.pcm?.byteLength,
              }))"""
        )
        raise AssertionError(
            f"the {count}th {role} transcript never arrived; "
            f"kept audio {kept!r}; server messages {json.dumps(_messages(page), indent=2)}"
        ) from None


def _wait_for_settled_reply(page: Page, count: int) -> None:
    """Wait until the counted reply has finished and the real peer listens again."""
    try:
        page.wait_for_function(
            """(count) => {
              const messages = window.__voiceMessages;
              const replies = messages
                .map((message, index) => ({ message, index }))
                .filter(({ message }) => (
                  message?.type === "transcript" && message.role === "assistant"
                ));
              if (replies.length < count) return false;
              return messages.slice(replies[count - 1].index + 1).some(
                (message) => message?.type === "presence"
                  && message.state === "listening"
              );
            }""",
            arg=count,
            timeout=_TURN_CEILING_MS,
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            f"reply {count} never completed; "
            f"the server sent {json.dumps(_messages(page), indent=2)}"
        ) from None


def prepare_spoken_mic(page: Page) -> None:
    """Establish Firefox's render input before measuring speech."""
    if not page.evaluate('() => navigator.userAgent.includes("Firefox/")'):
        return

    mic = page.locator("#mic")
    box = mic.bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    with trusted_mic_press(page):
        try:
            page.wait_for_function(
                "() => voiceCaptureWasLive && nativeRows.size === 1",
                timeout=10_000,
            )
        finally:
            # Slide the held pointer above the dock's cancellation threshold.
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2 - 64)
            page.mouse.up()
    page.wait_for_function(
        "() => nativeRows.size === 0 && micTrack?.readyState === 'live'",
        timeout=10_000,
    )


def speak(page: Page, fixture_name: str) -> None:
    """Hold the shipped halo until one complete real WAV has finished playing."""
    starts = page.evaluate("() => window.__voiceGestures.length")
    with trusted_mic_press(page):
        page.wait_for_function(
            "(after) => window.__voiceHoldStarted(after) !== null",
            arg=starts,
            timeout=10_000,
        )
        gesture_id = page.evaluate("(after) => window.__voiceHoldStarted(after)", starts)
        assert isinstance(gesture_id, str), "the manual hold ended before WAV playback"
        pointer_id = page.evaluate("() => window.__voiceFixturePointerId")
        assert isinstance(pointer_id, int), "the fixture missed the trusted mic press"
        assert_mic_keep_alive_is_exact(page)
        page.evaluate(
            "(encoded) => window.__playVoiceFixture(encoded)",
            _audio_fixture(fixture_name),
        )
        release_after = page.evaluate("() => window.__voiceGestures.length")
        page.mouse.up()
        page.wait_for_function(
            "({after, id, pointerId, releaseAfter}) => window.__voiceHoldReleased(after, id, pointerId, releaseAfter)",
            arg={"after": starts, "id": gesture_id, "pointerId": pointer_id, "releaseAfter": release_after},
            timeout=10_000,
        )
        assert_v62_capture_probe_clean(page)


def _reply_voice_switches(log_text: str) -> list[str]:
    """Every language the reply voice was actually re-voiced to, in order.

    Read from the server's own stdout because the switch has no client-visible
    effect: the reply audio is opaque to the browser. This is the only
    observable that watches the app's decision rather than the model's habit of
    answering in whatever language it was addressed in.
    """
    switches: list[str] = []
    for line in log_text.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("event.name") != "voice.reply_voice_switched":
            continue
        operation = event.get("operation")
        if isinstance(operation, str) and operation.startswith("language:"):
            switches.append(operation.removeprefix("language:"))
    return switches


#: Wordings by which a reply-language instruction claims authority beyond the
#: turn it was issued for. Held here as the contract rather than compared
#: against the production string, so this states the invariant independently of
#: however the note happens to be phrased.
#:
#: A directive worded this way is still in force when the next turn arrives, and
#: the context is append-only: nothing can supersede it. Switch language once
#: and the model holds two standing orders that contradict each other, so which
#: language the owner is answered in stops being the app's decision and becomes
#: the model's coin flip.
#: Only the *switch* wordings. A pin is a mode the user set deliberately and is
#: meant to stand until they change it, so it is not a violation of this rule
#: and this test does not exercise pinning. (Pins accumulate the same way when
#: changed twice — filed separately; not AC-9's to assert.)
_OPEN_ENDED_LANGUAGE_CLAIMS = (
    "until they switch again",
    "hasta que cambie de idioma",
    "até novo aviso",
)


def _instructions_that_outlive_their_turn(
    journal_path: Path, spoken: tuple[str, ...]
) -> tuple[list[int], list[str], list[str]]:
    """What the app sent the model for *these* turns, and which orders stand.

    The journal belongs to the session-scoped server and therefore holds every
    other test's turns too, so requests are matched to this test by the sentence
    that was actually spoken. Without that, a full-suite run would read someone
    else's conversation. That also rules out counting the journal's rows as an
    independent witness — most of them belong to other tests.

    Returns three things, because "no open-ended instruction" is satisfied by an
    empty journal just as well as by a correct one, and because the two ways of
    finding nothing need to be told apart at the call site rather than guessed
    at. Per spoken sentence, how many journalled requests carried it; the
    offending instructions; and every user turn the journal actually held. A
    caller that placed nothing can then say whether the journal was empty (the
    app's defect) or full of turns worded differently (the recogniser drifted,
    and the matcher here is what failed) instead of blaming the app for both.

    Read from the app's own interaction journal — what it actually sent — since
    the reply text only shows what the model did with it.
    """
    requests = [
        cast("str", row[0])
        for row in container_files.sqlite_rows(
            journal_path,
            "select provider_request_json from interactions order by started_at",
        )
        if row[0]
    ]

    standing: list[str] = []
    placements = [0] * len(spoken)
    journalled_turns: list[str] = []
    for raw in requests:
        messages = json.loads(raw).get("messages", [])
        latest_turn = next(
            (
                str(message.get("content", ""))
                for message in reversed(messages)
                if message.get("role") == "user"
            ),
            "",
        )
        if latest_turn:
            journalled_turns.append(latest_turn)
        # Same identity rule AC-3's gates use, and for the same reason: the
        # journal holds other tests' turns, so a row has to recall ITS sentence
        # well and recall it clearly better than the other one. Recogniser
        # accuracy is not what is being asserted here — placement is.
        recalls = [word_recall(latest_turn, sentence) for sentence in spoken]
        best = max(recalls)
        index = recalls.index(best)
        clear = all(
            best - other >= IDENTITY_MARGIN
            for position, other in enumerate(recalls)
            if position != index
        )
        if best < IDENTITY_FLOOR or not clear:
            continue
        placements[index] += 1
        for message in messages:
            if message.get("role") != "system":
                continue
            content = str(message.get("content", ""))
            if any(claim in content for claim in _OPEN_ENDED_LANGUAGE_CLAIMS):
                standing.append(" ".join(content.split())[:120])
    return placements, standing, journalled_turns


def test_reply_language_follows_each_utterance_when_the_language_changes_mid_conversation(
    page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
    real_voice_server_journal_path: Path,
    spoken_sentence: str,
) -> None:
    """English then Spanish are both transcribed and answered in kind."""
    log_offset = (
        real_voice_server_log_path.stat().st_size
        if real_voice_server_log_path.exists()
        else 0
    )
    page.add_init_script(INSTRUMENT)
    page.goto(f"{real_voice_server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    page.wait_for_function(
        "() => document.querySelector('#status')?.textContent === 'listening'",
        timeout=CONNECT_CEILING_MS,
    )
    assert page.locator("#lang").input_value() == "", (
        "reply language must be automatic for a spoken-language-switch test"
    )

    prepare_spoken_mic(page)
    speak(page, "one_sentence_16k.wav")
    wait_for_transcripts(page, "user", 1)
    wait_for_transcripts(page, "assistant", 1)
    _wait_for_settled_reply(page, 1)

    speak(page, "dia-largo.wav")
    wait_for_transcripts(page, "user", 2)
    wait_for_transcripts(page, "assistant", 2)
    _wait_for_settled_reply(page, 2)

    # Instrument for the open Link-B RCA, not an assertion. The failing path
    # dumps the server's messages inside `wait_for_transcripts`; the passing
    # path never did, so `{"type": "signalling", "message": "renegotiate"}` has
    # only ever been observed on runs that failed. Until it is known whether a
    # renegotiate also rides along on a run that works, its presence on a red
    # run means nothing. Window: page load to here, which covers everything
    # before the first transcript, where any loss would have happened.
    print(
        "[server-messages] "
        + json.dumps(
            [
                cast("Mapping[str, object]", message.get("message", {})).get("type")
                if message.get("type") == "signalling"
                else message.get("type")
                for message in _messages(page)
            ]
        )
    )

    users = transcripts(page, "user")
    replies = transcripts(page, "assistant")
    english_words = str(users[0].get("text", "")).lower()
    spanish_words = str(users[1].get("text", "")).lower()
    said_in_spanish = _spoken_words("dia-largo.wav")
    # One identity rule for both turns, and it is AC-3's — the owner ruled
    # recogniser accuracy out of that gate on 2026-08-14 for the same reason it
    # does not belong in this one, and `transcript_identity` says in its own
    # docstring that a criterion whose gates disagree about what counts as the
    # same utterance is the defect the ruling exists to remove. What this AC
    # needs is that each turn came back as ITS sentence and not the other one,
    # which is what makes the language tags and reply languages below mean
    # anything; whether Whisper spelled `día` with its accent is not this app's
    # to fix. The recall matrix is printed either way, because the loaded-7 red
    # had to be reconstructed from server logs for want of exactly that.
    heard_turns = [english_words, spanish_words]
    said_turns = [spoken_sentence, said_in_spanish]
    gate = GateMarker(
        "AC-9",
        "each-reply-follows-the-language-of-its-utterance",
        start="the server log offset is taken, before the page loads",
        end="the second reply has settled and the peer listens again",
        server=real_voice_server,
        user_turn_ids=[message.get("turn_id") for message in users],
    )
    gate.measured.update(
        heard_turns=heard_turns,
        recall=identity_scores(heard_turns, said_turns),
        user_languages=[message.get("language") for message in users],
    )
    gate.record(
        {"turns_heard_as_themselves": transcripts_identify(heard_turns, said_turns)}
    )
    assert transcripts_identify(heard_turns, said_turns), (
        f"the spoken turns did not come back as themselves: heard {heard_turns!r} "
        f"against {said_turns!r}, recall={identity_scores(heard_turns, said_turns)!r} "
        f"(floor {IDENTITY_FLOOR}, margin {IDENTITY_MARGIN})"
    )
    gate.record(
        {
            "switch_detected_on_spoken_turns": [
                message.get("language") for message in users
            ]
            == ["en", "es"]
        }
    )
    assert [message.get("language") for message in users] == ["en", "es"], (
        f"the language switch was not detected on the spoken turns: {users}"
    )

    # Checked before anything that reads the reply text, because this is the
    # cause and those are the symptom. The context the model was handed is
    # append-only, so turn 1's "reply in English until they switch again" is
    # still in force when turn 2's Spanish note is appended; whichever of the
    # two contradicting orders the model obeys is not the app's decision. That
    # is why the reply-text assertions below pass on some runs and fail on
    # others with nothing about the app changed. This one is deterministic: a
    # language instruction may never be worded to outlive the turn that asked
    # for it.
    placements, outliving, journalled_turns = _instructions_that_outlive_their_turn(
        real_voice_server_journal_path,
        (spoken_sentence, said_in_spanish),
    )
    # Per spoken sentence rather than a total, so the message can name the right
    # subsystem: an empty journal is the app's defect, while a journal full of
    # turns worded differently is the recogniser drifting past this test's
    # matcher. The old total could not tell those apart and blamed the app for
    # both.
    gate.measured.update(placements=placements, outliving=outliving)
    gate.record({"each_turn_journalled_once": placements == [1, 1]})
    assert placements == [1, 1], (
        "each spoken turn must appear in exactly one journalled request, or "
        "there is no record to check the standing-instruction rule against. "
        f"Placements per spoken sentence: {placements}. The journal's own user "
        f"turns were {journalled_turns[-4:]!r}"
    )
    gate.record({"no_language_order_outlives_its_turn": not outliving})
    assert not outliving, (
        "the app told the model to keep replying in one language beyond the turn "
        "that asked for it, so a later switch cannot supersede it; a switched "
        f"conversation is then answered in whichever language the model picks: {outliving}"
    )

    reply_texts = [str(message.get("text", "")).strip() for message in replies]
    assert all(reply_texts), f"a language-switched reply was empty: {replies}"
    actual_reply_languages = [
        label_language(text, fallback="und") for text in reply_texts
    ]
    # Which language the model chose to answer in is model adherence, ruled out
    # of this AC's gate (r9) and tracked as follow-up; recorded, not asserted.
    print(
        "AC9_MODEL_ADHERENCE "
        + json.dumps({"expected": ["en", "es"], "replied": actual_reply_languages}),
        flush=True,
    )
    # Requirement 3: the app's label for each reply is the language of the
    # reply it actually sent, judged on the full text.
    labels = [message.get("language") for message in replies]
    gate.measured.update(reply_labels=labels, reply_languages=actual_reply_languages)
    gate.record({"reply_labels_match_full_text": labels == actual_reply_languages})
    assert labels == actual_reply_languages, (
        "the app labelled a reply with a language other than that of its full "
        f"text: labels={labels}, full_text_languages={actual_reply_languages}, "
        f"replies={reply_texts!r}"
    )

    # Every assertion above is satisfied by the reply *text* being Spanish, and
    # the model answers in the language it was addressed in whether or not the
    # app decided anything. This one watches the decision: the voice the reply
    # is spoken with. A correct run re-voices once per utterance — the opening
    # English turn is a switch too, because the conversation does not start out
    # committed to a language.
    with real_voice_server_log_path.open(encoding="utf-8", errors="replace") as log:
        log.seek(log_offset)
        window = log.read()
    gate.measured.update(reply_voice_switches=_reply_voice_switches(window))
    gate.record(
        {
            "reply_voice_follows_each_utterance": _reply_voice_switches(window)
            == ["en", "es"]
        }
    )
    assert _reply_voice_switches(window) == ["en", "es"], (
        "the reply voice did not follow each spoken utterance; the server "
        f"re-voiced to {_reply_voice_switches(window)!r} across the two turns"
    )
    gate.emit()
