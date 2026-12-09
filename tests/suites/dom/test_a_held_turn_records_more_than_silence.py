"""The recording a held turn sends has the owner's voice in it, not zeros.

Every other test of this path asks whether the message *arrived*: one begin, its
chunks, one end, under one id, resent until the server confirms it. All of that
was green through the whole period the owner pressed the button, spoke, and was
told "I could not make out any words" — because a turn full of digital silence
arrives exactly as reliably as a turn full of speech, and is acknowledged just
the same.

So this asks the other question. It reads the PCM the client actually put on
the wire and looks for sound in it. Nothing downstream can recover from getting
this wrong: the recogniser hears silence, honestly reports nothing, and the
whole of the rest of the app is left explaining an empty message.
"""

from __future__ import annotations

import array
from base64 import b64decode

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)

pytestmark = pytest.mark.dom


def _live(app: AppHarness) -> None:
    """Take the current peer to an open channel that can carry a turn."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _hold(app: AppHarness) -> None:
    """Press and hold, through the event the dock itself emits."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode: "hold" } }),
        )""",
    )


def _release(app: AppHarness) -> None:
    """Let go, through the event the dock itself emits."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", { detail: { cancelled: false } }),
        )""",
    )


def _wait_for_phase(app: AppHarness, phase: str, timeout: int = 5000) -> None:
    """Wait until the current channel carries one requested turn phase."""
    app.page.wait_for_function(
        """(want) => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === want)""",
        arg=phase,
        timeout=timeout,
    )


def _loudest_recorded_sample(app: AppHarness) -> int:
    """The furthest any recorded sample got from silence, across the whole turn.

    Read off the wire rather than out of the client's own variables, because the
    wire is what the server has to work with. Peak rather than average: a real
    recording that happens to begin in a pause still has to have something in it
    somewhere, and one that is zero everywhere has nothing anywhere.
    """
    peak = 0
    for message in app.sent():
        if message.get("type") != "audio_turn" or message.get("phase") != "chunk":
            continue
        encoded = message.get("pcm")
        assert isinstance(encoded, str), (
            f"a chunk of my recording carried no audio at all: {message!r}"
        )
        samples = array.array("h")
        samples.frombytes(b64decode(encoded))
        peak = max(peak, max((abs(sample) for sample in samples), default=0))
    return peak


def test_holding_the_button_records_sound_and_not_silence(app: AppHarness) -> None:
    """The point: what I recorded is what the microphone heard.

    The browser here has a fake microphone playing a tone, so anything but a
    flat zero means the sound made it from the device, through the capture
    graph, into the message. Nothing in this test is about the tone; it is
    about whether the path from the microphone to the wire carries anything at
    all.
    """
    _live(app)

    observe_native_capture(app)
    _hold(app)
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app, nonzero=True)
    _release(app)
    _wait_for_phase(app, "end")

    peak = _loudest_recorded_sample(app)
    assert peak > 0, (
        "I held the button and spoke, and the recording that left my phone was "
        "digital silence from end to end — every word I said is already gone "
        "before the server has a chance to hear it"
    )


def test_holding_the_button_keeps_the_sender_trackless(app: AppHarness) -> None:
    """A hold enables local capture without attaching its RTP twin."""
    _live(app)
    assert app.page.evaluate(
        "() => window.__rtc.latest().getSenders()[0]?.track === null",
    ), "push-to-talk did not begin with a trackless sender"

    observe_native_capture(app)
    _hold(app)
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app, nonzero=True)
    routing = app.page.evaluate(
        """() => ({
            senderDetached: window.__rtc.latest().getSenders()[0]?.track === null,
            localTrackAlive: micTrack?.enabled === true,
        })""",
    )

    assert routing["senderDetached"], (
        "holding sent a lossy RTP copy beside the reliable buffered turn"
    )
    assert routing["localTrackAlive"], (
        "holding silenced the microphone the buffered turn is recorded from"
    )

    _release(app)
    _wait_for_phase(app, "end")
    assert app.page.evaluate(
        "() => window.__rtc.latest().getSenders()[0]?.track === null",
    ), "releasing the hold attached the push-to-talk microphone"
