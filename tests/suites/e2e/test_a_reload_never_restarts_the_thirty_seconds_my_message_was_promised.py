"""A reload never restarts the 30 s my message was promised when first shown.

C3 Part 3b (AC-5, AC-10; spec C2 R33.3; Sol review of `ae1acd1`, P2). AC-5's 30 s
start when my message's pending state is first drawn, and a reload is not the owner
asking again: the page's clock does not survive it, so the first render is kept on
the wall clock with the recording it belongs to.

I record U in conversation A. Its durable acceptance is stored and its ACK is held
(`hold_before_intake_ack`); the worker holding it is killed (SIGKILL through the
container), so that ACK is lost, and my page can reach nobody (its offers and
hang-ups fail, as with no network) until past 30 s. Then the page reloads: it
restores U from its outbox, reconnects A, resends U and is told the server has had it
all along, and my words come back recognised.

U stays unrecognised across the reload: main's recovery job takes U up about 1 s
after the kill (Part 5), so its decode is held (`hold_before_decode`) until the
reloaded page has been served its history, its read of A and its offer's answer, and
only then let go. Otherwise history can draw U's words before the outbox restore
draws U at all (`rca-3b-run9`).

Real Chrome and real models on `lifecycle_fault_server` (H5), two workers.

**Preconditions, else VOID.** Both workers quiescent (H7). U's ACK barrier was
reached in a worker; the page drew U's pending state before the reload (the
observer's first sample); the reload came at least 30 s after it; no seam was
`released_by_timeout`, and the dying process never let U's ACK go before its kill.
U's decode barrier was reached in a recovery job, in another process, before the
reload. No history of A served to the reloaded page before that barrier was let go
recognised U (A holds no user turn, and U's intake is not `completed`), each read
from its response by an in-page fetch observer installed ahead of the app, from the
reload until both the read and the offer's answer are served (<= 60 s).

**Observation window (G-17).** From the reload to U's words shown back, recognised
(within the derived words guard), every change sampled as its task leaves it (an in-page
MutationObserver installed ahead of the app on every load), on the wall clock.
- `retryable_at_once_after_the_reload`: the first sample after the reload that
  draws U at all draws it retryable, with a retry control, and not as a placeholder.
  Reddening value: a placeholder ("sending…", "transcribing"), as when the restored
  turn takes a fresh clock.
- `no_placeholder_after_the_reload`: no sample after the reload shows a placeholder.
  Reddening value: any such sample, as when the history's reconciliation takes the
  reload's clock.
- `recognition_not_rewritten_unheard`: no sample marks U unheard, and its words are
  shown (the positive witness of the window's end).

**RED at `fe26980`:** the restored outbox entry takes `pendingSince ??=
performance.now()` and history copies it, so U is drawn "sending…" then
"transcribing" for ~30 s more after the reload. **Mutation (G-14):** hydration takes
a fresh clock (`rehydrateAudioTurnOutbox`) -> `retryable_at_once_after_the_reload`
RED.

**Delayed-acceptance arm** (Sol review of `613a662`, #5). U is held before its durable
acceptance (`hold_before_voice_intake`) until 15 s after its first render, then
accepted and acked at once: the ACK releases the recording. Its decode is held
(`hold_before_decode`), so it is still being recognised when the page reloads at
20 s; history then says the server has held it for ~5 s. Preconditions, else VOID:
both barriers reached for U; the ACK reached the page between 14 s and 19 s after
the first render; the reload came between 19 s and 28 s; no seam let go at its
deadline. Window: U's state as the page draws it 31 s after the first render, then
to U's words shown back within the derived guard.
- `retryable_by_its_first_renders_deadline`: at 31 s U is drawn retryable, with a
  retry control, and not as a placeholder. Reddening value: still "transcribing",
  as at `613a662` (the first render went with the outbox record at the ACK, and the
  server's acceptance age alone gave it until 45 s).
- `recognition_not_rewritten_unheard`, as above.
**Mutation (G-14):** the first render is deleted at the ACK -> RED.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, Final, cast

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.inference_fault import records
from tests.suites.e2e.lifecycle_carriers import (
    CleanupReleases,
    PageSilence,
    await_quiescence,
    drive_seam,
    let_go_before_its_death,
    say_one_turn,
    void_carrier,
    wait_for_held,
    wait_until_accepted,
)
from tests.suites.e2e.test_a_dead_worker_never_leaves_my_message_pending_for_thirty_seconds import (
    _WORDS_BACK_WITHIN_MS as _DERIVED_WORDS_BACK_WITHIN_MS,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_my_answer_survives_the_worker_under_my_conversation_being_killed import (
    _kill,  # pyright: ignore[reportPrivateUsage]
    _warm_record,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import (
    CONNECT_CEILING_MS,
    SPOKEN_PHRASES,
    current_session_id,
    open_empty_conversation,
    wait_for,
)
from tests.utils.deadline import declared_wait
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.type_contracts import PointerDispatcher

pytestmark = [pytest.mark.e2e, pytest.mark.lifecycle_carrier]

_WORKERS: Final = 2
_HELD_WITHIN_S: Final = 60.0
_ACK_SEAM: Final = "hold_before_intake_ack"
_ACK_SEAM_DEADLINE_S: Final = 30.0
#: AC-5's bound, from the first render.
_PENDING_BOUND_MS: Final = 30_000
#: The reload comes past the bound by enough that nothing the page arms survives it.
_RELOAD_AFTER_MS: Final = 32_000
#: The page reconnects A, resends U and shows its words, after a real decode: the
#: same wait as the dead-worker carrier's, and its sum of product terms (a decode's
#: deferral, one decode at its hang bound, one page read), no liveness guess.
_WORDS_BACK_WITHIN_MS: Final = _DERIVED_WORDS_BACK_WITHIN_MS
_AC: Final = "C3-part3b"
_CLAIM: Final = "a-reload-never-restarts-the-30-s-my-message-was-promised"
_ACCEPTANCE_SEAM: Final = "hold_before_voice_intake"
_DECODE_SEAM: Final = "hold_before_decode"
#: Past the read at 31 s and the reconnect before it.
_DECODE_SEAM_DEADLINE_S: Final = 120.0
#: From its arm: U spoken and killed for, the reload at 32 s, then the read and the
#: reconnect (<= 60 s) the recovery job's decode waits out.
_RECOVERY_DECODE_SEAM_DEADLINE_S: Final = 180.0
#: The delayed-acceptance arm's timeline, from U's first render.
_ACCEPT_AFTER_MS: Final = 15_000
_ACKED_WITHIN_MS: Final = (14_000, 19_000)
_RELOAD_LATE_ACK_AFTER_MS: Final = 20_000
_RELOADED_WITHIN_MS: Final = (19_000, 28_000)
#: AC-5's bound, with 1 s for the page's own timer to fire and draw.
_READ_AT_MS: Final = _PENDING_BOUND_MS + 1_000
_CLAIM_LATE_ACK: Final = (
    "a-reload-after-a-late-ack-keeps-the-30-s-my-message-was-promised"
)

#: In the page, ahead of the app, on every load: one sample per task that changed
#: the transcript, with what U's bubble claims then, on the wall clock (the page's
#: own clock restarts at the reload).
_VOICE_STATES_JS: Final = """
(() => {
  window.__voiceStates = [];
  const sample = () => {
    const chat = document.querySelector("#chat");
    if (!chat) return;
    const bubbles = [...chat.querySelectorAll(".msg.user:not([data-voice-kept-publication])")];
    const state = {
      wall: Date.now(),
      drawn: bubbles.length > 0,
      placeholder: bubbles.some((b) => b.dataset.voicePending === "true"
        || b.dataset.voiceProcessing === "true"),
      retryable: bubbles.some((b) => b.dataset.voiceRetryable === "true"
        || b.dataset.voiceUndelivered === "true"),
      retry: bubbles.some((b) => b.querySelector("button") !== null),
      unheard: bubbles.some((b) => b.dataset.voiceUnheard === "true"),
      texts: bubbles.map((b) => b.textContent || ""),
    };
    const last = window.__voiceStates.at(-1);
    const same = last && ["drawn", "placeholder", "retryable", "retry", "unheard"]
      .every((key) => last[key] === state[key])
      && last.texts.join("\\u0000") === state.texts.join("\\u0000");
    if (!same && window.__voiceStates.length < 2000) window.__voiceStates.push(state);
  };
  new MutationObserver(sample).observe(document, {
    subtree: true, childList: true, attributes: true, characterData: true,
  });
})();
"""


#: In the page, ahead of the app, on every load: each history of a conversation the
#: page is served (a read of it, an offer's answer), with the user turns and intake
#: states it carried, as the app's own fetch resolves.
_HISTORY_SERVED_JS: Final = """
(() => {
  window.__historyServed = [];
  const realFetch = window.fetch.bind(window);
  const historyOf = (url, method) => {
    if (method === "POST" && url.pathname === "/api/offer") {
      return { kind: "offer", session: url.searchParams.get("session") };
    }
    const read = /^\\/api\\/sessions\\/([^/]+)$/.exec(url.pathname);
    if (method === "GET" && read) {
      return { kind: "read", session: decodeURIComponent(read[1]) };
    }
    return null;
  };
  window.fetch = (input, init) => {
    const raw = typeof input === "string" ? input : (input && input.url) || "";
    const method = ((init && init.method) || (input && input.method) || "GET")
      .toUpperCase();
    const history = historyOf(new URL(raw, location.href), method);
    const answered = realFetch(input, init);
    if (!history) return answered;
    return answered.then((response) => {
      const served = { ...history, status: response.status, wall: Date.now() };
      response.clone().json().then(
        (body) => window.__historyServed.push({
          ...served,
          userTurns: (body.turns || [])
            .filter((turn) => turn && turn.role === "user")
            .map((turn) => turn.client_turn_id ?? null),
          intakes: (body.voice_intakes || [])
            .map((intake) => [intake && intake.turn_id, intake && intake.status]),
        }),
        () => window.__historyServed.push({ ...served, unreadable: true }),
      );
      return response;
    });
  };
})();
"""


def _named(window: list[dict[str, Any]], **fields: object) -> list[dict[str, Any]]:
    return [
        record
        for record in window
        if all(record.get(key) == value for key, value in fields.items())
    ]


def _states(page: Page) -> list[dict[str, Any]]:
    return cast("list[dict[str, Any]]", page.evaluate("() => window.__voiceStates"))


def _served(page: Page) -> list[dict[str, Any]]:
    return cast(
        "list[dict[str, Any]]", page.evaluate("() => window.__historyServed || []")
    )


def _may_recognise(served: dict[str, Any], turn: str) -> bool:
    """Whether a served history showed `turn` recognised, or cannot be read to say."""
    if served.get("unreadable"):
        return True
    intakes = cast("list[list[object]]", served.get("intakes", []))
    return bool(served.get("userTurns")) or [turn, "completed"] in intakes


#: U's bubble as drawn now, read on demand: a bubble that has not changed since its
#: last sample leaves no new one.
_STATE_NOW_JS: Final = """() => {
  const bubbles = [...document.querySelectorAll("#chat .msg.user:not([data-voice-kept-publication])")];
  return {
    wall: Date.now(),
    drawn: bubbles.length > 0,
    placeholder: bubbles.some((b) => b.dataset.voicePending === "true"
      || b.dataset.voiceProcessing === "true"),
    retryable: bubbles.some((b) => b.dataset.voiceRetryable === "true"
      || b.dataset.voiceUndelivered === "true"),
    retry: bubbles.some((b) => b.querySelector("button") !== null),
    unheard: bubbles.some((b) => b.dataset.voiceUnheard === "true"),
    texts: bubbles.map((b) => b.textContent || ""),
  };
}"""


def _wait_until_page_wall(page: Page, at_ms: float, what: str) -> None:
    wait_for(
        page,
        "(until) => Date.now() >= until",
        at_ms,
        what,
        timeout_ms=max(0, int(at_ms - cast(float, page.evaluate("() => Date.now()"))))
        + 10_000,
    )


def _void_unless_within(
    value: float, bounds: tuple[int, int], what: str, witness: dict[str, object]
) -> None:
    if not bounds[0] <= value < bounds[1]:
        void_carrier(
            f"{what}: {value:.0f} ms, outside {bounds}",
            witness,
            pending={},
            explains={},
        )


def test_a_reload_never_restarts_the_thirty_seconds_my_message_was_promised(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    await_quiescence(server, workers=_WORKERS)
    gate = partial(
        print_gate_assertion,
        _AC,
        _CLAIM,
        start="the reload, past U's 30 s",
        end=f"U's words shown back after reload (<= {_WORDS_BACK_WITHIN_MS} ms)",
    )

    page = lifecycle_fault_pages()
    silence = PageSilence.install(page)
    page.add_init_script(_VOICE_STATES_JS)
    page.add_init_script(_HISTORY_SERVED_JS)
    open_empty_conversation(page, server)
    session = current_session_id(page)
    start_offset = log.stat().st_size
    witness: dict[str, object] = {"server": server, "session": session}
    drive_seam(
        server,
        _DECODE_SEAM,
        "arm",
        session_id=session,
        deadline_s=_RECOVERY_DECODE_SEAM_DEADLINE_S,
    )
    released_decode = False
    try:
        drive_seam(
            server,
            _ACK_SEAM,
            "arm",
            session_id=session,
            deadline_s=_ACK_SEAM_DEADLINE_S,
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
                    {"held": held} | witness,
                    pending={},
                    explains={},
                )
            victim = _warm_record(log, held["service.instance.id"])
            witness["victim"] = {k: victim.get(k) for k in ("index", "pid")}
            silence.silence(True)
            kill_offset = log.stat().st_size
            _kill(cast(int, victim["pid"]))
        finally:
            cleanup.release(_ACK_SEAM, session_id=session)
        # The recovery job takes U up about 1 s after the kill; the decode it reaches
        # waits out the reload, so U is still unrecognised when the page asks. The
        # dying worker's live path may have reached the same barrier before its kill.
        job_held = wait_for_held(
            log,
            kill_offset,
            _DECODE_SEAM,
            within_s=_HELD_WITHIN_S,
            accept=lambda record: (
                str(record.get("pc_id", "")).startswith("recovery-")
                and record.get("pid") != victim.get("pid")
            ),
            turn_id=turn,
            session_id=session,
        )
        if (
            job_held is None
            or not str(job_held.get("pc_id", "")).startswith("recovery-")
            or job_held.get("pid") == victim.get("pid")
        ):
            void_carrier(
                "U's decode barrier was never reached in a recovery job",
                {"job_held": job_held} | witness,
                pending={},
                explains={},
            )
        witness["job_held"] = {k: job_held.get(k) for k in ("pc_id", "pid")}
        before = _states(page)
        first_render = next((s["wall"] for s in before if s["placeholder"]), None)
        if first_render is None:
            void_carrier(
                "U's pending state was never drawn before the reload",
                {"states": before} | witness,
                pending={},
                explains={},
            )
        witness["first_render_wall_ms"] = first_render
        wait_for(
            page,
            "(until) => Date.now() >= until",
            first_render + _RELOAD_AFTER_MS,
            "the page's clock never passed the deadline",
            timeout_ms=_RELOAD_AFTER_MS + 10_000,
        )
        # The page is reachable again from the reload on: the silence lives in the page.
        page.reload()
        reloaded_at = cast(float, page.evaluate("() => Date.now()"))
        witness["reloaded_at_wall_ms"] = reloaded_at
        # Back in A, as a tapped notification opens it, and connected.
        page.evaluate(
            "(sessionId) => { location.hash = `#session/${sessionId}`; }", session
        )
        wait_for(
            page,
            """(sessionId) => (0, eval)(
              "typeof openSessionId === 'string' ? openSessionId : null"
            ) === sessionId""",
            session,
            f"the reloaded page never opened conversation {session!r} again",
            timeout_ms=CONNECT_CEILING_MS,
        )
        cast("PointerDispatcher", page.locator("#connect")).dispatch_event("click", {})
        # Its read of A and its offer's answer: the history the reload is drawn from.
        wait_for(
            page,
            """(sessionId) => ["read", "offer"].every((kind) =>
              (window.__historyServed || []).some((served) => served.kind === kind
                && served.session === sessionId && served.status === 200))""",
            session,
            f"the reloaded page was never served its read and offer of {session!r}",
            timeout_ms=CONNECT_CEILING_MS,
        )
        served = [s for s in _served(page) if s["session"] == session]
        witness["served_before_release"] = served
        drive_seam(server, _DECODE_SEAM, "release", session_id=session)
        released_decode = True
        phrases = list(SPOKEN_PHRASES)
        with declared_wait(_WORDS_BACK_WITHIN_MS / 1000 + BROWSER_COMMAND_TIMEOUT_S, "U's words shown back after the reload"):
            wait_for(
                page,
                """([phrases, turn]) => [...document.querySelectorAll('#chat .msg.user')]
                  .some((bubble) => bubble.dataset.clientTurnId === turn
                    && bubble.dataset.turnId && phrases.some((phrase) =>
                    (bubble.textContent || '').toLowerCase().includes(phrase)))""",
                [phrases, turn],
                "U's recognised words were never shown back after the reload",
                timeout_ms=_WORDS_BACK_WITHIN_MS,
            )
    finally:
        if not released_decode:
            cleanup.release(_DECODE_SEAM, session_id=session)
    after = _states(page)
    end_offset = log.stat().st_size

    window = records(log, start_offset, end_offset)
    if _named(window, **{"event.name": "test_seam", "outcome": "released_by_timeout"}):
        void_carrier(
            "a seam let go at its deadline",
            {"window": window[-40:]},
            pending={},
            explains={},
        )
    if let_go_before_its_death(window, held):
        void_carrier(
            "the barrier let go before the kill, so the kill was past its boundary",
            {"let_go": let_go_before_its_death(window, held)},
            pending={},
            explains={},
        )
    if reloaded_at - first_render < _PENDING_BOUND_MS:
        void_carrier(
            "the reload came inside U's 30 s",
            {"reloaded_after_ms": reloaded_at - first_render} | witness,
            pending={},
            explains={},
        )
    recognised_before_release = [s for s in served if _may_recognise(s, turn)]
    if recognised_before_release:
        void_carrier(
            "U was recognised in the history the reloaded page was served",
            {"served": recognised_before_release} | witness,
            pending={},
            explains={},
        )
    first_drawn = next((s for s in after if s["drawn"]), None)
    placeholders = [
        {k: s[k] for k in ("wall", "placeholder", "retryable", "texts")}
        for s in after
        if s["placeholder"]
    ]
    unheard = [s for s in after if s["unheard"]]
    measured: dict[str, object] = {
        "reloaded_after_ms": reloaded_at - first_render,
        "first_drawn_after_reload": first_drawn,
        "placeholders_after_reload": placeholders,
        "unheard_samples": len(unheard),
        "samples": len(after),
        "last": after[-1] if after else None,
    }
    print("[c3-part3b] " + json.dumps(measured | witness, default=str))

    at_once = (
        first_drawn is not None
        and not first_drawn["placeholder"]
        and bool(first_drawn["retryable"])
        and bool(first_drawn["retry"])
    )
    gate(
        {"retryable_at_once_after_the_reload": at_once},
        measured=measured,
        witness=witness,
    )
    assert at_once, f"U was not drawn retryable at once after the reload: {measured!r}"
    gate(
        {"no_placeholder_after_the_reload": not placeholders},
        measured=measured,
        witness=witness,
    )
    assert not placeholders, f"a placeholder for U came back: {placeholders!r}"
    gate(
        {"recognition_not_rewritten_unheard": not unheard},
        measured=measured,
        witness=witness,
    )
    assert not unheard, f"U, recognised, was shown as unheard: {measured!r}"
    cleanup.judge()


def test_a_reload_after_a_late_ack_keeps_the_thirty_seconds_my_message_was_promised(
    lifecycle_fault_pages: Callable[[], Page],
    lifecycle_fault_server: str,
    lifecycle_fault_server_log_path: Path,
) -> None:
    server, log = lifecycle_fault_server, lifecycle_fault_server_log_path
    cleanup = CleanupReleases(server)
    await_quiescence(server, workers=_WORKERS)
    gate = partial(
        print_gate_assertion,
        _AC,
        _CLAIM_LATE_ACK,
        start="U's first render, accepted and acked at ~15 s, reloaded at ~20 s",
        end="U's words shown back after the reload (<= 240 s)",
    )

    page = lifecycle_fault_pages()
    page.add_init_script(_VOICE_STATES_JS)
    open_empty_conversation(page, server)
    session = current_session_id(page)
    start_offset = log.stat().st_size
    witness: dict[str, object] = {"server": server, "session": session}
    drive_seam(
        server,
        _DECODE_SEAM,
        "arm",
        session_id=session,
        deadline_s=_DECODE_SEAM_DEADLINE_S,
    )
    released_decode = False
    try:
        drive_seam(
            server,
            _ACCEPTANCE_SEAM,
            "arm",
            session_id=session,
            deadline_s=_ACK_SEAM_DEADLINE_S,
        )
        try:
            turn = say_one_turn(page)
            witness["turn"] = turn
            held = wait_for_held(
                log,
                start_offset,
                _ACCEPTANCE_SEAM,
                within_s=_HELD_WITHIN_S,
                turn_id=turn,
            )
            if held is None:
                void_carrier(
                    "U's acceptance barrier was never reached",
                    witness,
                    pending={},
                    explains={},
                )
            first_render = next(
                (s["wall"] for s in _states(page) if s["placeholder"]), None
            )
            if first_render is None:
                void_carrier(
                    "U's pending state was never drawn",
                    witness,
                    pending={},
                    explains={},
                )
            witness["first_render_wall_ms"] = first_render
            _wait_until_page_wall(
                page,
                first_render + _ACCEPT_AFTER_MS,
                "the page's clock never reached U's late acceptance",
            )
        finally:
            cleanup.release(_ACCEPTANCE_SEAM, session_id=session)
        wait_until_accepted(page, turn)
        acked_at = cast(float, page.evaluate("() => Date.now()"))
        witness["acked_after_ms"] = acked_at - first_render
        _void_unless_within(
            acked_at - first_render, _ACKED_WITHIN_MS, "U's ACK came", witness
        )
        decode_held = wait_for_held(
            log, start_offset, _DECODE_SEAM, within_s=_HELD_WITHIN_S, turn_id=turn
        )
        if decode_held is None:
            void_carrier("U's decode was never held", witness, pending={}, explains={})
        _wait_until_page_wall(
            page,
            first_render + _RELOAD_LATE_ACK_AFTER_MS,
            "the page's clock never reached the reload",
        )
        page.reload()
        reloaded_at = cast(float, page.evaluate("() => Date.now()"))
        witness["reloaded_after_ms"] = reloaded_at - first_render
        _void_unless_within(
            reloaded_at - first_render, _RELOADED_WITHIN_MS, "the reload came", witness
        )
        page.evaluate(
            "(sessionId) => { location.hash = `#session/${sessionId}`; }", session
        )
        wait_for(
            page,
            """(sessionId) => (0, eval)(
              "typeof openSessionId === 'string' ? openSessionId : null"
            ) === sessionId""",
            session,
            f"the reloaded page never opened conversation {session!r} again",
            timeout_ms=CONNECT_CEILING_MS,
        )
        cast("PointerDispatcher", page.locator("#connect")).dispatch_event("click", {})
        _wait_until_page_wall(
            page, first_render + _READ_AT_MS, "the page's clock never reached 31 s"
        )
        at_deadline = cast("dict[str, Any]", page.evaluate(_STATE_NOW_JS))
        drive_seam(server, _DECODE_SEAM, "release", session_id=session)
        released_decode = True
        phrases = list(SPOKEN_PHRASES)
        with declared_wait(_WORDS_BACK_WITHIN_MS / 1000 + BROWSER_COMMAND_TIMEOUT_S, "U's words shown back after the reload"):
            wait_for(
                page,
                """([phrases, turn]) => [...document.querySelectorAll('#chat .msg.user')]
                  .some((bubble) => bubble.dataset.clientTurnId === turn
                    && bubble.dataset.turnId && phrases.some((phrase) =>
                    (bubble.textContent || '').toLowerCase().includes(phrase)))""",
                [phrases, turn],
                "U's recognised words were never shown back after the reload",
                timeout_ms=_WORDS_BACK_WITHIN_MS,
            )
    finally:
        if not released_decode:
            cleanup.release(_DECODE_SEAM, session_id=session)
    after = [s for s in _states(page) if s["wall"] >= reloaded_at]
    end_offset = log.stat().st_size

    window = records(log, start_offset, end_offset)
    if _named(window, **{"event.name": "test_seam", "outcome": "released_by_timeout"}):
        void_carrier(
            "a seam let go at its deadline",
            {"window": window[-40:]},
            pending={},
            explains={},
        )
    unheard = [s for s in after if s["unheard"]]
    measured: dict[str, object] = {
        "acked_after_ms": acked_at - first_render,
        "reloaded_after_ms": reloaded_at - first_render,
        "at_deadline": at_deadline,
        "read_after_ms": at_deadline["wall"] - first_render,
        "unheard_samples": len(unheard),
        "samples": len(after),
        "last": after[-1] if after else None,
    }
    print("[c3-part3b-late-ack] " + json.dumps(measured | witness, default=str))

    by_its_deadline = (
        bool(at_deadline["drawn"])
        and not at_deadline["placeholder"]
        and bool(at_deadline["retryable"])
        and bool(at_deadline["retry"])
    )
    gate(
        {"retryable_by_its_first_renders_deadline": by_its_deadline},
        measured=measured,
        witness=witness,
    )
    assert by_its_deadline, (
        f"U was not retryable by 30 s from its first render: {measured!r}"
    )
    gate(
        {"recognition_not_rewritten_unheard": not unheard},
        measured=measured,
        witness=witness,
    )
    assert not unheard, f"U, recognised, was shown as unheard: {measured!r}"
    cleanup.judge()
