"""Starting a second conversation must not cost you the microphone.

Switching conversations tears the live peer down, and tearing it down stops the
microphone track — `disconnectConversation` calls `stop()` on it, which is
right: the device should not stay open for a conversation that has ended. What
must survive is the ability to get it back. A browser answers the next
`getUserMedia` with a fresh track, so the user says the next thing and is heard.

This is the invariant AC-9 tripped over sideways. Its node went red once in
eight runs with a signature that looked like a transport fault and was not: the
peer had reconnected fine, and the second utterance simply never registered as
speech — no `user-started-speaking`, no transcript, and several seconds later
the assistant saying it could not make that out. The cause was the test
microphone handing back the same track after it had been stopped, so the page
was deaf from the teardown onward. Detail in VERIFICATION.md, "AC-9 mode B RCA".

That made the failure a once-in-eight race, because it needed the app to restart
a conversation on its own. Nothing about the underlying state is racy, though —
it is just "the microphone was stopped, then asked for again". So this test
reaches it the way a user does, by starting another conversation on purpose, and
gets a deterministic answer every run.

The instrument and audio helpers are the AC-9 node's. They are shared rather
than copied because the microphone shim is precisely the thing whose behaviour
is under test here: a second copy could drift from the one AC-9 depends on, and
then this test would be guarding something no other test uses.

Real e2e: the shipped app in a real browser against `real_voice_server` — real
backend, real transport, real STT. The synthetic microphone is the lane's
standard audio input, not a stub of the subsystem under test.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.test_reply_language_follows_each_utterance_when_the_language_changes_mid_conversation import (  # noqa: E501
    INSTRUMENT,
    prepare_spoken_mic,
    speak,
    transcripts,
    wait_for_transcripts,
)
from tests.suites.e2e.voice_helpers import wait_for_new_voice_session
from tests.utils.gate_marker import GateMarker

pytestmark = pytest.mark.e2e


def _start_a_conversation(page: Page) -> None:
    # The new-conversation button lives in the conversation list, and the app
    # closes that list once a conversation is running. Reopening it is part of
    # what a user does to start another one, not a way around the UI — so this
    # opens it only when the button is not already reachable, which makes the
    # helper work identically on a fresh page and mid-conversation.
    new_conversation = page.locator("#session-new")
    if not new_conversation.is_visible():
        page.locator("#history").click()
    previous_session = page.evaluate("() => openSessionId")
    new_conversation.click()
    wait_for_new_voice_session(page, previous_session)


def test_the_microphone_still_works_after_starting_another_conversation(
    page: Page, real_voice_server: str
) -> None:
    page.add_init_script(INSTRUMENT)
    page.goto(f"{real_voice_server}/")

    _start_a_conversation(page)
    prepare_spoken_mic(page)
    speak(page, "one_sentence_16k.wav")
    wait_for_transcripts(page, "user", 1)

    # The teardown. This is the ordinary way to reach the state — the app hangs
    # up the live peer, which stops the microphone, and then connects again.
    _start_a_conversation(page)

    # Observation windows, both stated before the assertions run. The mic
    # counters are read straight after the restart settles, from an init script
    # that has been accumulating since before the first connect, so their window
    # strictly contains both conversations. The transcript wait below polls for
    # up to CONNECT_CEILING_MS; under the defect no transcript is ever produced
    # because the audio is never heard at all, so the window closes on a settled
    # outcome rather than on a slow one.
    stopped = page.evaluate("() => window.__micStops || 0")
    reminted = page.evaluate("() => window.__micRemints || 0")

    # The one precondition: prove the state was actually reached before
    # asserting anything about behaviour in it. The state IS "the microphone was
    # stopped", and nothing else is required to have happened yet — so a red
    # here means this test stopped reproducing the situation, not that the
    # microphone broke.
    #
    # The remint count is deliberately NOT asserted. Reminting is what the
    # fixture does in response to the stop, which makes it behaviour under
    # observation rather than evidence the state was entered; gating on it would
    # report "this repro is broken" for precisely the condition the repro exists
    # to reach. It is carried into the failure message below instead, where it
    # says which of the two things went wrong. (Reading note: the counter counts
    # the first creation too, so an untouched run reads 1, not 0.)
    assert stopped >= 1, (
        "the restart did not stop the microphone, so this run never reached the "
        f"state under test (stops={stopped}, remints={reminted})"
    )

    gate = GateMarker(
        "AC-9",
        "the-microphone-is-heard-again-after-another-conversation-starts",
        start="the restart into another conversation has stopped the microphone",
        end="a second user transcript arrives or wait_for_transcripts' ceiling elapses",
        server=real_voice_server,
    )
    gate.measured.update(mic_stops=stopped, mic_remints=reminted)

    # The invariant: speak into the new conversation and be heard.
    prepare_spoken_mic(page)
    speak(page, "one_sentence_16k.wav")
    try:
        wait_for_transcripts(page, "user", 2)
    except AssertionError:
        # The binding claim is this wait, so its own outcome is the conjunct.
        gate.record({"second_conversation_utterance_transcribed": False})
        raise AssertionError(
            "nothing said after starting the second conversation was ever "
            f"transcribed. The microphone was stopped {stopped}x and reminted "
            f"{reminted}x, and the peer reconnected — so the utterance was "
            "played into a microphone nobody was listening to. Transcripts so "
            f"far: {[t.get('text') for t in transcripts(page, 'user')]}"
        ) from None
    gate.record({"second_conversation_utterance_transcribed": True})
    gate.emit()
