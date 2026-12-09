"""A dead worker never leaves my message pending past 30 s from when it was first shown.

C3 Part 3 (AC-5, AC-10; spec C2 R33.3). AC-5's 30 s start when my message's pending
state is first drawn, and nothing restarts them: not its acceptance, not a reconnect
that resends it, not the server's recovery, not my coming back to the app.

I record U in conversation A. Its durable acceptance is stored and its ACK is held
(`hold_before_intake_ack`), the worker holding it is killed (SIGKILL through the
container), and my page can reach nobody (its offers and hang-ups fail, as with no
network) until well past 30 s. Recovery is kept incomplete: A's reply to U is held
before it is stored (`hold_before_canonical_commit`). Then my page can reach the
server again, and I leave the app and come back. The page reconnects A and either
resends U or reads its durable receipt in history. My words come back recognised
while the answer is still on its way.

Real Chrome and real models on `lifecycle_fault_server` (H5), two workers.

**Preconditions, else VOID.** Both workers quiescent (H7). U's ACK barrier was
reached in a worker; the page drew U's pending state (the observer's first sample);
after the return the page resent U (an `end` for U on the wire) or received its
durable intake in A's history; neither seam was `released_by_timeout`, and the
dying process never let U's ACK go before its kill.
The reply seam is armed past the words wait (`_REPLY_SEAM_DEADLINE_S`), so that wait's
own failure is a red and never the seam's deadline; and a seam release sent while the
carrier cleans up is judged last (`CleanupReleases`), never raised over its verdict.
A seam's expiry voids only inside the observation, which ends as the words wait does:
one that expires while a cleanup release goes unanswered is kept in the witness.

**Observation window (G-17).** From U's first pending render (`__voiceStates`, an
in-page MutationObserver sampling the transcript as each task leaves it) to U's words
shown back, recognised, after the return (`_WORDS_BACK_WITHIN_MS`); the window spans the kill, the
deadline, the reconnect, the late ACK and the return.
- `resolved_by_the_deadline`: at 30 s after the first render, U's bubble is no
  placeholder, and is retryable with a retry control. Reddening value: a placeholder
  at 30 s.
- `no_placeholder_after_the_deadline`: no sample after 30 s shows a placeholder
  (`data-voice-pending` / `data-voice-processing`), the return included. Reddening
  value: any such sample, as when the late ACK or the reconnect starts the clock again.
- `recognition_not_rewritten_unheard`: no sample ever marks U unheard, and its
  recognised words are shown. Reddening value: an unheard note, or no words.

**RED at HEAD** (`dddf0f0` + these seams): the reconnect resends U under a full new
budget ("sending…") and the late ACK draws "transcribing" with a fresh 30 s, both past
the deadline. **Mutation (G-14):** the accepted turn takes a fresh clock at its ACK
(`settleDurablyAcceptedAudioTurn`) -> `no_placeholder_after_the_deadline` RED.
"""

from __future__ import annotations

import json
import re
import time
import wave
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Final, cast

import pytest
from playwright.sync_api import CDPSession, Page

from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    PageSilence,
    SeamName,
    await_quiescence,
    drive_seam,
    let_go_before_its_death,
    say_one_turn,
    seams_let_go_at_their_deadline,
    void_carrier,
    wait_for_held,
)
from tests.suites.e2e.test_my_answer_survives_the_worker_under_my_conversation_being_killed import (
    _kill,  # pyright: ignore[reportPrivateUsage]
    _warm_record,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import (
    SPOKEN_PHRASES,
    SPOKEN_WAV,
    current_session_id,
    open_empty_conversation,
    sent,
    wait_for,
)
from tests.utils.deadline import declared_wait
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from therapy.voice.recovery_policy import delegated_recording_observation_s

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
_ACK_SEAM: Final = "hold_before_intake_ack"
_ACK_SEAM_DEADLINE_S: Final = 30.0
#: A barrier is reached while its seam is armed or not at all: past the ACK seam's
#: deadline no `held` can follow. The decode hold is reached seconds after the kill.
_HELD_WITHIN_S: Final = _ACK_SEAM_DEADLINE_S
_REPLY_SEAM: Final = "hold_before_canonical_commit"
_DECODE_SEAM: Final = "hold_before_decode"
#: AC-5's bound, from the first render.
_PENDING_BOUND_MS: Final = 30_000
#: Past the bound by enough that the page's own reconnects have all given up.
_UNREACHABLE_UNTIL_MS: Final = 36_000
#: How far past that the wait for the page's clock to reach it may run.
_PAGE_CLOCK_GRACE_MS: Final = 10_000
#: The replacement resumes the page with U accepted and no canonical words yet.
_EMPTY_RESUME_WITHIN_MS: Final = 60_000
_APP_JS: Final = Path(__file__).resolve().parents[3] / "src/therapy/server/static/capture-v62/app.js"


def _page_ms(constant: str) -> int:
    """One of the shipped page's millisecond constants, read off its source."""
    found = re.search(
        rf"^const {constant} = (\d+);$", _APP_JS.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert found is not None, f"app.js no longer declares {constant}"
    return int(found.group(1))


def _spoken_s() -> float:
    with wave.open(str(SPOKEN_WAV), "rb") as fixture:
        return fixture.getnframes() / fixture.getframerate()


#: What the server pads a held turn with before it is heard: warm-up, release and
#: trailing silence (pipeline.py `_HELD_TURN_*_SAMPLES`: 0.4 + 0.02 + 1.5 s), rounded up.
_HELD_TURN_PADDING_S: Final = 2.0
#: The most audio U's decode is given: the fixture I hold the mic through, padded.
_U_AUDIO_AT_MOST_S: Final = _spoken_s() + _HELD_TURN_PADDING_S
#: The page reconnects A and shows U's words after a real decode. No
#: liveness guess: counted decode passes, the original outage and handoffs, then one
#: commit, one reconciliation interval and one read. The 30 s assertion stays separate.
_WORDS_BACK_WITHIN_MS: Final = round(
    1000 * delegated_recording_observation_s()
    + _page_ms("DURABLE_VOICE_RECONCILE_INTERVAL_MS")
    + _page_ms("DURABLE_VOICE_STATUS_TIMEOUT_MS")
)
#: Every bounded wait between the arming and the words wait, each at its bound: U's ACK
#: barrier reached, the unreachable window waited out, and, where the page resumes
#: first, the decode hold reached and the empty resume received.
_BEFORE_THE_WORDS_WAIT_S: Final = (
    _HELD_WITHIN_S
    + (_UNREACHABLE_UNTIL_MS + _PAGE_CLOCK_GRACE_MS) / 1000
    + _HELD_WITHIN_S
    + _EMPTY_RESUME_WITHIN_MS / 1000
)
#: Room for the steps between those waits that carry no bound of their own (U spoken,
#: the kill, the hide and show); a run that used more is VOID before the words wait.
_STEPS_ROOM_S: Final = 30.0
#: The decode seam is let go just before the words wait.
_DECODE_SEAM_DEADLINE_S: Final = _BEFORE_THE_WORDS_WAIT_S + _STEPS_ROOM_S
#: The reply seam holds through the words wait, so that wait's failure is a red of its
#: own and never "a seam let go at its deadline".
_REPLY_SEAM_DEADLINE_S: Final = _DECODE_SEAM_DEADLINE_S + _WORDS_BACK_WITHIN_MS / 1000
_AC: Final = "C3-part3"
_CLAIM: Final = "a-dead-worker-never-leaves-my-message-pending-past-30-s"

#: In the page, ahead of the app: one sample per task that changed the transcript,
#: each with what U's bubble claims then, on the page's own clock.
_VOICE_STATES_JS: Final = """
(() => {
  window.__voiceStates = [];
  const sample = () => {
    const chat = document.querySelector("#chat");
    if (!chat) return;
    const bubbles = [...chat.querySelectorAll(".msg.user")];
    const state = {
      at: performance.now(),
      placeholder: bubbles.some((b) => b.dataset.voicePending === "true"
        || b.dataset.voiceProcessing === "true"),
      retryable: bubbles.some((b) => b.dataset.voiceRetryable === "true"
        || b.dataset.voiceUndelivered === "true"),
      retry: bubbles.some((b) => b.querySelector("button") !== null),
      unheard: bubbles.some((b) => b.dataset.voiceUnheard === "true"),
      texts: bubbles.map((b) => b.textContent || ""),
    };
    const last = window.__voiceStates.at(-1);
    const same = last && ["placeholder", "retryable", "retry", "unheard"]
      .every((key) => last[key] === state[key])
      && last.texts.join("\\u0000") === state.texts.join("\\u0000");
    if (!same && window.__voiceStates.length < 2000) window.__voiceStates.push(state);
  };
  new MutationObserver(sample).observe(document, {
    subtree: true, childList: true, attributes: true, characterData: true,
  });
})();
"""


# Observe the JSON the app reads, before it can render that history and open the new channel.
_RETURN_HISTORY_JS: Final = r"""
(() => {
  window.__returnHistory = [];
  const fetch = window.fetch.bind(window);
  window.fetch = (input, init) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    const method = (init?.method || input.method || "GET").toUpperCase();
    const offer = method === "POST" && url.pathname === "/api/offer";
    const detail = method === "GET" && /^\/api\/sessions\/[^/]+$/.test(url.pathname);
    const response = fetch(input, init);
    if (url.origin !== location.origin || !(offer || detail)) return response;
    return response.then((reply) => {
      if (!reply.ok) return reply;
      const json = reply.json.bind(reply);
      reply.json = () => {
        const reading = json();
        void reading.then((body) => {
          if (!Array.isArray(body?.voice_intakes)) return;
          window.__returnHistory.push({
            type: offer ? "offer" : "session_detail",
            session_id: offer ? body.session_id : body.session?.id,
            voice_intakes: body.voice_intakes,
            __observedAt: performance.now(),
          });
        }, () => {});
        return reading;
      };
      return reply;
    });
  };
})();
"""


#: What the page holds of its transport, by its own word: the peer and both channels.
_PAGE_TRANSPORT_JS: Final = """
() => (0, eval)(`({
  peer: typeof pc === "object" && pc ? {
    connection: pc.connectionState,
    ice: pc.iceConnectionState,
    signaling: pc.signalingState,
  } : null,
  channel: typeof channel === "object" && channel ? channel.readyState : null,
  active_channel: typeof activeChannel === "object" && activeChannel
    ? activeChannel.readyState : null,
  peer_id: typeof peerConnectionId === "string" ? peerConnectionId : null,
})`)
"""


def _what_the_page_sent(page: Page, turn_id: str) -> dict[str, object]:
    """U as the page put it on a channel, and the transport it had: whether a void's
    missing barrier is a turn never sent, or one sent and never taken in."""
    of_u = [m for m in sent(page) if m.get("turn_id") == turn_id]
    return {
        "sent_for_u": [
            {k: m.get(k) for k in ("type", "phase", "__observedAt")} for m in of_u
        ],
        "sent_total": len(sent(page)),
        "transport": page.evaluate(_PAGE_TRANSPORT_JS),
    }


def _states(page: Page) -> list[dict[str, Any]]:
    return cast("list[dict[str, Any]]", page.evaluate("() => window.__voiceStates"))


def _ends_since(
    messages: Sequence[Mapping[str, object]], turn_id: str, since_ms: float,
) -> int:
    """U's `end`s put on a channel after `since_ms` (the page's clock)."""
    return sum(
        message.get("type") == "audio_turn"
        and message.get("phase") == "end"
        and message.get("turn_id") == turn_id
        and cast(float, message.get("__observedAt", 0.0)) > since_ms
        for message in messages
    )


def _require_post_return_delivery(
    resent: int,
    history: Sequence[Mapping[str, object]],
    *,
    session: str,
    turn: str,
    returned_at: float,
    evidence: dict[str, object],
) -> str | None:
    for snapshot in history:
        source = snapshot.get("type")
        observed_at = snapshot.get("__observedAt")
        intakes = snapshot.get("voice_intakes")
        if (
            not isinstance(source, str)
            or source not in ("offer", "session_detail", "session")
            or snapshot.get("session_id") != session
            or not isinstance(observed_at, (float, int))
            or observed_at <= returned_at
            or not isinstance(intakes, list)
        ):
            continue
        if any(
            intake.get("session_id") == session and intake.get("turn_id") == turn
            for intake in cast("list[Mapping[str, object]]", intakes)
            if isinstance(intake, dict)
        ):
            return source
    if resent < 1:
        void_carrier(
            "the return neither resent U nor received its durable intake in A",
            {"ends": resent} | evidence,
            pending={},
            explains={},
        )
    return None


def _state_at(states: list[dict[str, Any]], at: float) -> dict[str, Any] | None:
    """The state the bubble was in at `at`: the last sample taken by then."""
    earlier = [state for state in states if state["at"] <= at]
    return earlier[-1] if earlier else None


def test_a_dead_worker_never_leaves_my_message_pending_for_thirty_seconds(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    _exercise_dead_worker_return(
        lifecycle_fault_pages, lifecycle_fault_server, lifecycle_fault_server_log_path,
        resume_before_recognition=False,
    )


def test_words_recognized_after_the_empty_replacement_resume_appear_without_another_return(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    """Hold headless decode until the resumed page has received empty history."""
    _exercise_dead_worker_return(
        lifecycle_fault_pages, lifecycle_fault_server, lifecycle_fault_server_log_path,
        resume_before_recognition=True,
    )


def _exercise_dead_worker_return(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
    *,
    resume_before_recognition: bool,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    await_quiescence(server, workers=_WORKERS)
    gate = partial(
        print_gate_assertion,
        _AC,
        _CLAIM,
        start="U's first pending render",
        end=f"U's words shown back after the return (<= {_WORDS_BACK_WITHIN_MS} ms)",
    )

    page = lifecycle_fault_pages()
    silence = PageSilence.install(page)
    page.add_init_script(_VOICE_STATES_JS)
    page.add_init_script(_RETURN_HISTORY_JS)
    open_empty_conversation(page, server)
    session = current_session_id(page)
    start_offset = log.stat().st_size
    cleanup = CleanupReleases(server)
    witness: dict[str, object] = {
        "server": server,
        "session": session,
        "releases_unanswered": cleanup.unanswered,
    }
    visibility: CDPSession | None = None
    armed_at = time.monotonic()
    drive_seam(
        server, _ACK_SEAM, "arm", session_id=session, deadline_s=_ACK_SEAM_DEADLINE_S
    )
    # Armed before the kill: a recovery job takes U up within seconds of it (C3
    # Part 5), and is held here, so recovery stays incomplete through the return.
    drive_seam(
        server,
        _REPLY_SEAM,
        "arm",
        session_id=session,
        deadline_s=_REPLY_SEAM_DEADLINE_S,
    )
    if resume_before_recognition:
        drive_seam(
            server, _DECODE_SEAM, "arm", session_id=session,
            deadline_s=_DECODE_SEAM_DEADLINE_S,
        )
    try:
        turn = say_one_turn(page)
        witness["turn"] = turn
        held = wait_for_held(
            log, start_offset, _ACK_SEAM, within_s=_HELD_WITHIN_S, turn_id=turn
        )
        if held is None or not held.get("incarnation"):
            void_carrier(
                "U's ACK barrier was never reached in a worker",
                {"held": held, "page": _what_the_page_sent(page, turn)} | witness,
                pending={},
                explains={},
            )
        victim = _warm_record(log, held["service.instance.id"])
        witness["victim"] = {k: victim.get(k) for k in ("index", "pid")}
        silence.silence(True)
        _kill(cast(int, victim["pid"]))
    finally:
        cleanup.release(_ACK_SEAM, session_id=session)
    states = _states(page)
    first_render = next((s["at"] for s in states if s["placeholder"]), None)
    if first_render is None:
        void_carrier(
            "U's pending state was never drawn",
            {"states": states} | witness,
            pending={},
            explains={},
        )
    witness["first_render_ms"] = first_render
    wait_for(
        page,
        "(until) => performance.now() >= until",
        first_render + _UNREACHABLE_UNTIL_MS,
        "the page's clock never passed the deadline",
        timeout_ms=_UNREACHABLE_UNTIL_MS + _PAGE_CLOCK_GRACE_MS,
    )
    words_failure: AssertionError | None = None
    returned_at = 0.0  # unread if the observation fails
    resent = 0  # set by the words wait; unread when it failed
    history: list[Mapping[str, object]] = []
    try:
        returned_at = cast(float, page.evaluate("() => performance.now()"))
        witness["returned_ms"] = returned_at
        silence.silence(False)
        visibility, witness["hidden_by"] = hide_page(page)
        show_page(page, visibility)
        visibility = None
        if resume_before_recognition:
            recovered = wait_for_held(
                log, start_offset, _DECODE_SEAM, within_s=_HELD_WITHIN_S,
                turn_id=turn,
                accept=lambda record: str(record.get("pc_id", "")).startswith("recovery-"),
            )
            if recovered is None:
                void_carrier(
                    "headless recovery never reached the decode hold",
                    witness, pending={}, explains={},
                )
            wait_for(
                page,
                """([session, turn, since]) => window.__voiceReceived.some((message) =>
                    message.type === 'session' && message.session_id === session
                    && message.__observedAt > since
                    && Array.isArray(message.turns) && message.turns.length === 0
                    && (message.voice_intakes || []).some((i) => i.turn_id === turn
                        && i.status === 'processing'))""",
                [session, turn, returned_at],
                "the replacement never resumed with U accepted but no canonical words",
                timeout_ms=_EMPTY_RESUME_WITHIN_MS,
            )
            # No more page actions: recognition persists only after this resume.
            drive_seam(server, _DECODE_SEAM, "release", session_id=session)
            witness["empty_resume_before_recognition"] = True
        witness["armed_for_s"] = armed_for_s = time.monotonic() - armed_at
        if armed_for_s > _DECODE_SEAM_DEADLINE_S:
            void_carrier(
                "the steps before the words wait left the reply seam less than that wait",
                {"room_s": _DECODE_SEAM_DEADLINE_S} | witness,
                pending={},
                explains={},
            )
        phrases = list(SPOKEN_PHRASES)
        with declared_wait(_WORDS_BACK_WITHIN_MS / 1000 + BROWSER_COMMAND_TIMEOUT_S, "U's words shown back after the return"):
            wait_for(
                page,
                """([phrases, turn]) => [...document.querySelectorAll('#chat .msg.user')]
                  .some((bubble) => bubble.dataset.clientTurnId === turn
                    && bubble.dataset.turnId && phrases.some((phrase) =>
                    (bubble.textContent || '').toLowerCase().includes(phrase)))""",
                [phrases, turn],
                "U's recognised words were never shown back after the return",
                timeout_ms=_WORDS_BACK_WITHIN_MS,
            )
        states = _states(page)
        sent_frames, history = cast(
            "list[list[Mapping[str, object]]]",
            page.evaluate("""() => [
                window.__voiceSent || [],
                [...window.__returnHistory,
                 ...(window.__voiceReceived || []).filter((m) => m.type === "session")],
            ]"""),
        )
        resent = _ends_since(sent_frames, turn, returned_at)
    except AssertionError as error:
        words_failure = error  # judged below, after any seam void, never while unwinding
    finally:
        # Observation ends here, the words wait over either way: what the log gains
        # while the carrier cleans up is not what it judged.
        observed_to = log.stat().st_size
        if visibility is not None:
            show_page(page, visibility)
        seams: tuple[SeamName, ...] = (_REPLY_SEAM, _DECODE_SEAM) if resume_before_recognition else (_REPLY_SEAM,)
        for seam in seams:
            cleanup.release(seam, session_id=session)

    window = records(log, start_offset, observed_to)
    expired, expired_in_cleanup = seams_let_go_at_their_deadline(
        log, start_offset, observed_to
    )
    # A seam that outlived the observation and expired under an unanswered cleanup
    # release changed nothing that was judged: said, never a void over a red.
    witness["seams_expired_in_cleanup"] = expired_in_cleanup
    if expired:
        void_carrier(
            "a seam let go at its deadline",
            {"expired": expired, "window": window[-40:]}, pending={}, explains={},
        )
    if words_failure is not None:
        raise words_failure
    if let_go_before_its_death(window, held):
        void_carrier(
            "the barrier let go before the kill, so the kill was past its boundary",
            {"let_go": let_go_before_its_death(window, held)},
            pending={},
            explains={},
        )
    witness["receipt_source"] = _require_post_return_delivery(
        resent, history, session=session, turn=turn, returned_at=returned_at,
        evidence={"states": states} | witness,
    )
    deadline = first_render + _PENDING_BOUND_MS
    at_deadline = _state_at(states, deadline)
    after = [
        {k: s[k] for k in ("at", "placeholder", "retryable", "texts")}
        for s in states
        if s["at"] > deadline and s["placeholder"]
    ]
    unheard = [s for s in states if s["unheard"]]
    measured: dict[str, object] = {
        "at_deadline": at_deadline,
        "placeholders_after_deadline": after,
        "unheard_samples": len(unheard),
        "ends_sent": resent,
        "samples": len(states),
        "last": states[-1] if states else None,
    }
    print("[c3-part3] " + json.dumps(measured | witness, default=str))

    resolved = (
        at_deadline is not None
        and not at_deadline["placeholder"]
        and bool(at_deadline["retryable"])
        and bool(at_deadline["retry"])
    )
    gate({"resolved_by_the_deadline": resolved}, measured=measured, witness=witness)
    assert resolved, f"U was not resolved, retryably, by 30 s: {measured!r}"
    gate(
        {"no_placeholder_after_the_deadline": not after},
        measured=measured,
        witness=witness,
    )
    assert not after, f"a placeholder for U outlived its 30 s: {after!r}"
    gate(
        {"recognition_not_rewritten_unheard": not unheard},
        measured=measured,
        witness=witness,
    )
    assert not unheard, f"U, recognised, was shown as unheard: {measured!r}"
    cleanup.judge()
