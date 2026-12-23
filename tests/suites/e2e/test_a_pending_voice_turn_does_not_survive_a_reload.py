"""AC-5 — a pending voice turn resolves, or is told once the app has tried enough; it never sticks.

The owner's photograph of this app broken is a column of messages reading
"waiting for the connection" that never clears. AC-5 says any pending-state
message resolves to final content or an explicit, retryable error, and zero
placeholders survive a background->foreground cycle. The error comes once the app's
own tries have failed for minutes (`Reconnect.worthTelling`), not after a fixed 30s.

This test drives a real, complete spoken turn to the SUT's shipped client,
waiting until the turn is shown as a pending bubble, then reloads the page
before the server's acknowledgement lands. The reload is the honest
reproduction of "I closed the tab and came back": the outbox is durable, so the
turn must come back and then settle — not hang as a placeholder forever.

**Branch exercised (spec r7 sequencing note).** AC-5's first sentence is
unconditional and this is the branch it names: a pending turn that the app
cannot deliver must reach an explicit, retryable error inside the budget. It is
the reload branch, not the background->foreground one, and it is deliberately
the harder of the two — a reload destroys the page context, so the turn has to
come back from durable storage before it can settle at all, and no live
`visibilitychange` handler is around to reconnect for it. AC-8 (push) does not
gate this branch: push would let a *reply* arrive after the socket is released,
and nothing here is waiting on a reply. What is waiting is an unacknowledged
outbound turn with no channel, which push cannot deliver either.

No part of the audio path is replaced. The in-page audio source stands in for
the microphone driver only, which the voice-messaging spec explicitly permits;
capture, transport, STT, the model and the data channel are all the real thing.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import TypedDict, cast

import pytest
from playwright.sync_api import Page, Request, Route, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.test_voice_real_pipeline import (
    say_the_sentence,
    start_new_conversation,
    watch_the_wire,
)
from tests.suites.e2e.voice_helpers import (
    open_empty_conversation,
    say_one_utterance,
)
from tests.utils.deadline import fail_after
from tests.utils.gate_marker import GateMarker
from tests.utils.gate_void import declare_void
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S, wait_for_async_predicate

pytestmark = pytest.mark.e2e

# The app tries by itself for TELL_AFTER_MS (ui/reconnect.js, 150s) before it says a
# turn did not get through, and says it when a try fails, which is one AUDIO_TURN_RETRY_MS
# later at most. A placeholder still on screen after that has nobody looking after it.
AC5_TOLD_WITHIN_MS = 170_000
AC5_OBSERVATION_MS = AC5_TOLD_WITHIN_MS + 5_000
CONNECT_BUDGET_MS = 60_000
TURN_BUDGET_MS = 120_000

# How a settled user turn is read off the shipped surface. A bubble is settled
# when it is one of AC-5's two outcomes and nothing else: the explicit retryable
# error the client draws for a turn it could not deliver, or the turn's own
# final content. Every other marker the client can put on a user bubble is named
# here and excluded on purpose — an unsent draft was never in flight, a queued
# text message is not this turn, and `data-voice-unheard` is the server refusing
# the audio, which is a different AC's outcome and must not be read as a pass.
_SETTLED_JS = """
const users = [...document.querySelectorAll('.msg.user')];
const text = (el) => (el.textContent || '').trim();
const pending = users.filter((el) => el.dataset.voicePending === 'true');
const stranded = users.filter((el) => el.dataset.voiceUndelivered === 'true');
const delivered = users.filter(
  (el) =>
    !el.dataset.voicePending &&
    !el.dataset.voiceUndelivered &&
    !el.dataset.voiceUnheard &&
    !el.dataset.voiceUnsent &&
    !el.dataset.queued &&
    text(el).length > 0,
);
"""

class _ReloadSettlement(TypedDict):
    pending: int
    stranded: int
    strandedText: list[str]
    strandedRetries: int
    delivered: int
    deliveredText: list[str]
    unheard: int


class _TransportLoss(TypedDict):
    before: str
    after: str
    turnId: str
    phase: str
    seq: int
    pcmBytes: int


_RELOAD_RENDER_CLOCK = (
    """(() => {
      const target = JSON.parse(sessionStorage.getItem('__ac5ReloadTurn') || 'null');
      const read = () => {
    """
    + _SETTLED_JS
    + """
        const now = performance.timeOrigin + performance.now();
        if (!target) {
          if (pending.length && window.__ac5PendingAt === undefined) {
            const original = [...audioTurnOutbox.values()].find(
              (entry) => pending.includes(entry.pendingBubble),
            );
            const durable = [...pendingDurableAudioTurns].find(
              ([, entry]) => pending.includes(entry.bubble),
            );
            const turnId = original?.turnId ?? durable?.[0];
            if (turnId) {
              window.__ac5PendingAt = now;
              window.__ac5TurnId = turnId;
            }
          }
          return;
        }

        if (now > target.deadline || window.__ac5SettledAt !== undefined) return;
        const retries = stranded.map(
          (el) => el.querySelector('button[data-voice-undelivered-retry]'),
        );
        const errorText = stranded.map((el) => [...el.childNodes]
          .filter((node) => node.nodeType === Node.TEXT_NODE)
          .map((node) => node.textContent || '').join('').trim());
        const reading = {
          pending: pending.length,
          stranded: stranded.length,
          strandedText: errorText,
          strandedRetries: retries.filter(Boolean).length,
          delivered: delivered.length,
          deliveredText: delivered.map(text),
          unheard: users.filter(el => el.dataset.voiceUnheard === 'true').length,
        };
        window.__ac5Reading = reading;
        if (pending.length) return;
        const retryable =
          stranded.length === 1 && !delivered.length && errorText[0] &&
          retries[0]?.dataset.voiceUndeliveredRetry === target.turnId && !retries[0].disabled;
        const stored =
          delivered.length === 1 && !stranded.length &&
          delivered[0].dataset.clientTurnId === target.turnId && delivered[0].dataset.turnId;
        if (retryable || stored) window.__ac5SettledAt = now;
      };
      new MutationObserver(read).observe(document, {
        subtree: true, childList: true, attributes: true, characterData: true,
      });
      read();
    })();
    """
)


@pytest.mark.parametrize("strand_transport", [False, True], ids=["race", "stranded"])
def test_a_pending_voice_turn_resolves_within_budget_after_a_reload(
    loop_aligned_speaking_page: Page,
    real_voice_server: str,
    strand_transport: bool,
) -> None:
    """A persisted pending turn must not hang as a placeholder across a reload.

    G-17 observation starts when the original page first renders the pending
    bubble. The reloaded transcript must settle within AC5_TOLD_WITHIN_MS.
    AC5_OBSERVATION_MS leaves 5s to diagnose a late settlement.

    G-8 positive witness: taken *before* the reload, where a pending bubble is
    unconditional — the client marks the turn the moment it completes. It cannot
    be taken after the reload, and an earlier revision of this test that tried
    reddened the full suite for a reason that was not AC-5's: whether a pending
    bubble comes back depends on whether the reload beat the server's ack. The
    race arm leaves that timing alone. The stranded arm closes the real peer
    before the completed recording's end send and refuses subsequent offers and
    deliveries at the network boundary.
    It neither fabricates nor suppresses an ACK. The witness proves pending, and
    the settled-count below is non-vacuous by construction rather than by timing:
    it requires a settled bubble to be present, not merely a pending one absent.

    The stranded arm establishes its conversation through the text composer
    first, so the reload can read a materialized session. Its observer counts all
    pending user bubbles and follows the voice turn's identity for settlement.
    Automatic reconnect must fail at
    the network boundary before reload, while the original clock keeps running.

    Both arms of AC-5's disjunction are therefore asserted, and exactly one may
    hold. If the reload won, the turn is stranded and must carry an explicit note
    plus its retry control — the cheapest way to make a bare zero-count go green
    is to stop marking the bubble, which would leave the owner with a message
    that silently never sent. If the ack won, the turn is real history and must
    carry its own final content. Which arm ran is printed as AC5_SETTLEMENT.

    G-14 mutation: delete the `armAudioTurnRetry(entry)` call from
    `ensurePendingAudioTurnBubble` in `app.js`. Without it a rehydrated turn has
    no timer, no channel and no ack, so the placeholder is still on screen at the
    end and this test reds for AC-5's own reason. The mutation bites on
    the stranded arm, which is the arm the fix exists for; on the delivered arm
    there is no stranded turn for a deadline to rescue, and AC5_SETTLEMENT says
    which arm a given run took.
    """
    page = loop_aligned_speaking_page
    render_clock = _RELOAD_RENDER_CLOCK
    if strand_transport:
        render_clock = render_clock.replace(
            "const users = [...document.querySelectorAll('.msg.user')];",
            """const allUsers = [...document.querySelectorAll('.msg.user')];
            const users = allUsers.filter(
              el => !target || el.dataset.clientTurnId === target.turnId
                || el === audioTurnOutbox.get(target.turnId)?.pendingBubble,
            );""",
        ).replace(
            "const pending = users.filter(", "const pending = allUsers.filter("
        )
    page.add_init_script(render_clock)
    watch_the_wire(page)
    start_new_conversation(page, real_voice_server)

    refused_offers: list[str] = []
    failed_offers: list[str] = []
    if strand_transport:
        page.locator("#text-toggle").click()
        page.locator("#text").fill("I want to reflect on a demanding day.")
        page.locator("#text").press("Enter")
        page.wait_for_function(
            """async () => {
              const response = await fetch(`/api/sessions/${openSessionId}`);
              return response.ok && (await response.json()).turns.some(
                turn => turn.role === 'user',
              );
            }""",
            timeout=TURN_BUDGET_MS,
        )

        def refuse_offer(route: Route) -> None:
            refused_offers.append(route.request.url)
            route.abort("internetdisconnected")

        def note_failed_offer(request: Request) -> None:
            if "/api/offer" in request.url:
                failed_offers.append(request.url)

        page.on("requestfailed", note_failed_offer)
        page.route("**/api/offer*", refuse_offer)
        page.route(
            "**/api/sessions/*/voice-turns/*",
            lambda route: route.abort("internetdisconnected"),
        )
        page.evaluate("""() => {
          const peer = pc;
          const wire = channel;
          const send = wire.send;
          wire.send = function (...args) {
            const message = JSON.parse(args[0]);
            if (!window.__ac5TransportLoss && message.type === 'audio_turn'
              && message.phase === 'end' && window.__captured[message.turn_id]?.pcm_bytes > 0) {
              window.__ac5TransportLoss = {
                before: peer.connectionState,
                turnId: message.turn_id, phase: message.phase, seq: message.seq,
                pcmBytes: window.__captured[message.turn_id].pcm_bytes,
              };
              peer.close();
              window.__ac5TransportLoss.after = peer.connectionState;
            }
            return Reflect.apply(send, this, args);
          };
        }""")

    # Drive one real, complete spoken turn. On completion the client persists
    # the turn to the durable outbox and shows it as a pending bubble.
    say_the_sentence(page)
    page.wait_for_function(
        "() => document.querySelectorAll('.msg.user[data-voice-pending]').length >= 1",
        timeout=TURN_BUDGET_MS,
    )

    pending_at: object = page.evaluate("() => window.__ac5PendingAt")
    assert isinstance(pending_at, int | float), (
        "the first pending render was not recorded"
    )

    deadline_ms = pending_at + AC5_OBSERVATION_MS
    browser_now = "() => performance.timeOrigin + performance.now()"
    target: object = page.evaluate(
        """deadline => {
          const turnId = window.__ac5TurnId;
          if (turnId) sessionStorage.setItem('__ac5ReloadTurn', JSON.stringify({turnId, deadline}));
          return turnId;
        }""",
        deadline_ms,
    )
    assert isinstance(target, str), "the original pending bubble has no turn identity"
    if strand_transport:
        loss = cast("_TransportLoss", page.evaluate("() => window.__ac5TransportLoss"))
        print("AC5_TRANSPORT_LOSS " + json.dumps(loss, sort_keys=True), flush=True)
        assert loss["before"] == "connected", f"no live peer to disconnect: {loss}"
        assert loss["after"] == "closed", f"the peer did not close: {loss}"
        assert loss["turnId"] == target, f"the fault missed the pending turn: {loss}"
        assert loss["phase"] == "end", f"the fault missed the completed end: {loss}"
        assert loss["seq"] > 1, f"the fault preceded the recording's PCM: {loss}"
        assert loss["pcmBytes"] > 0, f"the completed recording had no PCM: {loss}"
        page.wait_for_function(
            """async turnId => {
              const database = await new Promise((resolve, reject) => {
                const native = audioTurnOutbox.get(turnId)?.ledger;
                const request = indexedDB.open(native
                  ? 'therapy-voice-capture-v62' : 'therapy-voice-outbox');
                request.onsuccess = () => resolve(request.result);
                request.onerror = () => reject(request.error);
              });
              try {
                return await new Promise((resolve, reject) => {
                  const store = database.objectStoreNames.contains('publications')
                    ? 'publications' : 'turns';
                  const request = database.transaction(store, 'readonly')
                    .objectStore(store).get(turnId);
                  request.onsuccess = () => resolve(store === 'publications'
                    ? request.result?.attempted === true : Boolean(request.result));
                  request.onerror = () => reject(request.error);
                });
              } finally { database.close(); }
            }""",
            arg=target,
            timeout=max(1, deadline_ms - float(page.evaluate(browser_now))),
        )
        session: object = page.evaluate("""turnId => {
          const session = audioTurnOutbox.get(turnId)?.sessionId;
          if (session) history.replaceState(null, '', `#session/${encodeURIComponent(session)}`);
          return session;
        }""", target)
        assert isinstance(session, str), "the pending turn has no conversation to reload"
        remaining = max(1, deadline_ms - float(page.evaluate(browser_now)))
        if not failed_offers:
            page.wait_for_event(
                "requestfailed",
                predicate=lambda request: "/api/offer" in request.url,
                timeout=remaining,
            )
        assert failed_offers, "no automatic reconnect failed before reload"
    gate = GateMarker(
        "AC-5",
        "a-pending-turn-settles-within-budget-after-a-reload",
        start="the original page's first pending bubble render",
        end="AC5_OBSERVATION_MS after that render, 5s past AC5_TOLD_WITHIN_MS",
        server=real_voice_server,
        turn_id=target,
    )
    settled_after_pending_ms: float | None = None
    try:
        remaining = max(1, deadline_ms - float(page.evaluate(browser_now)))
        page.reload(wait_until="domcontentloaded", timeout=remaining)
        remaining = max(1, deadline_ms - float(page.evaluate(browser_now)))
        expect(page.locator("#mic")).to_be_visible(timeout=remaining)
        settled_at: object = page.evaluate("() => window.__ac5SettledAt")
        settlement_wait_timed_out = False
        if settled_at is None:
            remaining = max(1, deadline_ms - float(page.evaluate(browser_now)))
            try:
                handle = page.wait_for_function(
                    "deadline => window.__ac5SettledAt <= deadline && window.__ac5SettledAt",
                    arg=deadline_ms,
                    timeout=remaining,
                )
            except PlaywrightTimeoutError:
                settlement_wait_timed_out = True
            else:
                settled_at = handle.json_value()
        if not settlement_wait_timed_out:
            assert isinstance(settled_at, int | float), (
                "the first settlement was not recorded"
            )
            settled_after_pending_ms = settled_at - pending_at
    finally:
        # The observer freezes the first complete snapshot and stops reading at the deadline.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to read the settlement"):
            reading = cast(
                "_ReloadSettlement | None", page.evaluate("() => window.__ac5Reading")
            )
        settlement: _ReloadSettlement = reading or {
            "pending": 0,
            "stranded": 0,
            "strandedText": [],
            "strandedRetries": 0,
            "delivered": 0,
            "deliveredText": [],
            "unheard": 0,
        }
        print("AC5_SETTLEMENT " + json.dumps(settlement, sort_keys=True), flush=True)
        within_budget = (
            settled_after_pending_ms is not None
            and 0 <= settled_after_pending_ms <= AC5_TOLD_WITHIN_MS
        )
        gate.measured.update(
            settlement=settlement, settled_after_pending_ms=settled_after_pending_ms
        )
        gate.record(
            {
                "settled_or_told_within_the_apps_tries": within_budget,
                "no_placeholder_left": settlement["pending"] == 0,
                "settled_into_exactly_one_branch": (settlement["stranded"] > 0)
                != (settlement["delivered"] > 0),
            }
        )

    assert settlement["pending"] == 0, (
        f"a placeholder outlived the budget: {settlement}"
    )
    stranded = settlement["stranded"]
    delivered = settlement["delivered"]
    if strand_transport:
        print("AC5_REFUSED_OFFERS " + json.dumps(refused_offers), flush=True)
        gate.record({"stranded_branch_exercised": stranded == 1 and delivered == 0})
        assert stranded == 1, (
            f"the disconnected turn did not take the stranded branch: {settlement}"
        )
        assert delivered == 0, f"the disconnected turn was delivered: {settlement}"
        assert refused_offers, "the network fault never refused a reconnect offer"
    assert (stranded > 0) != (delivered > 0), (
        f"the turn settled into neither branch, or into both at once: {settlement}"
    )

    if stranded:
        # Stranded branch: the reload beat the acknowledgement, the durable
        # outbox brought the turn back with no channel to send it on, and the
        # app told it once its tries had failed. AC-5 demands the error be explicit and
        # retryable, so the note must say something and carry its own control.
        gate.record({"stranded_note_says_something": all(settlement["strandedText"])})
        assert all(settlement["strandedText"]), (
            f"the settled bubble says nothing: {settlement}"
        )
        gate.record(
            {
                "stranded_note_carries_its_retry": settlement["strandedRetries"]
                == stranded
            }
        )
        assert settlement["strandedRetries"] == stranded, (
            f"a settled error with no way to retry it: {settlement}"
        )
    else:
        # Delivered branch: the acknowledgement won the race before the reload,
        # so the turn is real history now and there was never anything left to
        # strand. AC-5's "resolves to final content" arm — the bubble carries
        # the turn's own words rather than a placeholder.
        gate.record({"delivered_turn_has_its_words": all(settlement["deliveredText"])})
        assert all(settlement["deliveredText"]), (
            f"a delivered turn with no content: {settlement}"
        )
    assert within_budget, (
        f"the reloaded turn settled {settled_after_pending_ms!r}ms after its first "
        f"pending render, with {AC5_TOLD_WITHIN_MS}ms to do it in: {settlement}"
    )
    gate.emit()


# The acknowledged turn, read off the shipped surface by its own identity. A
# reload after the durable ACK leaves no outbox copy to rehydrate, so the only
# way back for it is the server's record, and the two outcomes AC-5 allows are
# the stored words or the explicit retryable note — never silence, and never
# "this never reached me" about a recording the server has already kept.
_ACCEPTED_TURN_READING = """
turnId => {
  const users = [...document.querySelectorAll('.msg.user')];
  const text = (el) => (el.textContent || '').trim();
  const mine = users.filter((el) => el.dataset.clientTurnId === turnId);
  const stored = mine.filter(
    (el) => el.dataset.turnId && !el.dataset.voicePending && text(el).length > 0,
  );
  const retryable = mine.filter(
    (el) => el.dataset.voiceRetryable === 'true' && el.querySelector('button') !== null,
  );
  return {
    pending: users.filter((el) => el.dataset.voicePending === 'true').length,
    undelivered: users.filter((el) => el.dataset.voiceUndelivered === 'true').length,
    mine: mine.length,
    stored: stored.length,
    storedText: stored.map(text),
    retryable: retryable.length,
    retryableText: retryable.map(text),
  };
}
"""

_ACCEPTED_TURN_SETTLED = (
    "turnId => { const r = ("
    + _ACCEPTED_TURN_READING
    + ")(turnId); return r.pending === 0 && (r.stored > 0 || r.retryable > 0); }"
)

_DURABLE_ACK_FOR_TURN = """
() => {
  const ack = (window.__received || []).find(
    (m) => m && m.type === 'audio_turn_ack' && m.status === 'accepted'
      && m.acceptance === 'durable_audio' && typeof m.turn_id === 'string',
  );
  return ack ? { turnId: ack.turn_id, sessionId: ack.session_id ?? null } : null;
}
"""

# The server's own record of the turn, read the way the reloaded page reads it.
_SERVER_RECORD_OF_TURN = """
async ([sessionId, turnId]) => {
  const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
  if (!response.ok) return { status: response.status };
  const detail = await response.json();
  const intake = (detail.voice_intakes || []).find((i) => i && i.turn_id === turnId);
  return {
    status: response.status,
    intakeStatus: intake ? intake.status : null,
    turnRows: (detail.turns || []).filter((t) => t && t.client_turn_id === turnId).length,
  };
}
"""


def test_a_voice_turn_the_server_accepted_is_still_shown_after_a_reload(
    loop_aligned_speaking_page: Page,
    real_voice_server: str,
) -> None:
    """AC-5's delivered arm, pinned: reload after the durable ACK, before the words.

    The node above cannot choose its arm — whether the reload beats the ACK is a
    race — and on the record it has taken the stranded arm every time but once.
    The once was a canonical-gate red (2026-11-03): the ACK landed 320 ms before
    the reload, the reloaded page treated a conversation holding only an
    accepted, untranscribed recording as empty, and the owner's message was
    simply gone from the screen while the server went on to answer it.

    So this node waits for the ACK on the wire before reloading. That observes
    the SUT; it does not steer it — the server sends the ACK on its own schedule
    and nothing is held back or replayed.

    G-8 positive witness: before the reload, the ACK for this turn has arrived,
    the server's record of the conversation holds the turn as an intake still
    processing, and no stored turn carries its id — the words being absent from
    the wire is not enough, because a stored turn would already be recoverable
    the old way and the node would pass without the fix. If recognition ever
    finishes before a reload issued on the ACK, the witness fails loudly rather
    than letting the node drift onto another arm.

    The same holds for what the reloaded page itself is told: its own boot
    `/api/sessions` row for the conversation must list no stored turn and the
    one accepted recording.

    G-17 observation window: opens at the reload, closes at AC5_OBSERVATION_MS
    (5s past AC5_TOLD_WITHIN_MS). Inside it the surface must show nothing
    still pending, no "never reached me" note, and this turn as either its
    stored words or the explicit retryable note with its control. The extra 5s is
    the diagnostic wait; the bound itself is asserted separately, from the ACK
    being seen to the turn being settled on screen.
    """
    page = loop_aligned_speaking_page
    watch_the_wire(page)
    start_new_conversation(page, real_voice_server)

    say_the_sentence(page)
    page.wait_for_function(
        "() => document.querySelectorAll('.msg.user[data-voice-pending]').length >= 1",
        timeout=TURN_BUDGET_MS,
    )
    raw_ack: object = page.wait_for_function(
        _DURABLE_ACK_FOR_TURN, timeout=TURN_BUDGET_MS
    ).json_value()
    ack_seen = time.monotonic()
    assert isinstance(raw_ack, dict), (
        f"the durable acknowledgement was unreadable: {raw_ack!r}"
    )
    ack = cast("Mapping[str, object]", raw_ack)
    turn_id = ack.get("turnId")
    session_id = ack.get("sessionId")
    assert isinstance(turn_id, str), f"the acknowledgement carried no turn id: {ack!r}"
    assert turn_id, "the durable acknowledgement carried an empty turn id"
    assert isinstance(session_id, str), (
        f"the acknowledgement named no conversation: {ack!r}"
    )
    assert session_id, "the durable acknowledgement named an empty conversation"
    words_already_arrived = page.evaluate(
        """turnId => (window.__received || []).some(
          (m) => m && m.type === 'transcript' && m.role === 'user'
            && m.turn_id === turnId,
        )""",
        turn_id,
    )
    assert words_already_arrived is False, (
        "the user's words arrived before the reload could be issued on the "
        "acknowledgement, so this run cannot exercise the accepted-not-yet-"
        f"transcribed window: turn {turn_id}"
    )
    record = page.evaluate(_SERVER_RECORD_OF_TURN, [session_id, turn_id])
    assert record == {"status": 200, "intakeStatus": "processing", "turnRows": 0}, (
        "the reload would not land on an accepted, untranscribed turn — the "
        f"server's record of it is {record!r}"
    )

    # The witness above is taken before the reload; this one is what the
    # reloaded page itself was told while deciding where to arrive. A stored
    # turn here would let the old turn-count path open the conversation, and
    # the node would pass without the fix ever running.
    with page.expect_response(
        lambda response: (
            response.request.method == "GET"
            and response.url.split("?", 1)[0].endswith("/api/sessions")
        ),
        timeout=CONNECT_BUDGET_MS,
    ) as arrival_list:
        page.reload(wait_until="domcontentloaded")
    listed = cast("Mapping[str, object]", arrival_list.value.json())
    rows = cast("list[Mapping[str, object]]", listed.get("sessions") or [])
    [arrived_on] = [row for row in rows if row.get("id") == session_id]
    assert arrived_on.get("turn_count") == 0, (
        f"the reloaded page already saw a stored turn: {arrived_on!r}"
    )
    assert arrived_on.get("voice_intake_count") == 1, (
        f"the reloaded page was not told about the accepted recording: {arrived_on!r}"
    )
    expect(page.locator("#mic")).to_be_visible(timeout=CONNECT_BUDGET_MS)
    gate = GateMarker(
        "AC-5",
        "an-accepted-turn-is-still-shown-settled-after-a-reload",
        start="the reload issued on the turn's durable ACK",
        end="AC5_OBSERVATION_MS later; the bound is AC5_TOLD_WITHIN_MS from the ACK seen",
        turn_id=turn_id,
        session_id=session_id,
    )

    try:
        page.wait_for_function(
            _ACCEPTED_TURN_SETTLED, arg=turn_id, timeout=AC5_OBSERVATION_MS
        )
        settled_after_ack_s = time.monotonic() - ack_seen
    finally:
        # Read the accepted turn already on screen, without extending its assertion window.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to read the accepted turn"):
            reading = page.evaluate(
                "turnId => (" + _ACCEPTED_TURN_READING + ")(turnId)", turn_id
            )
        print(
            "AC5_ACCEPTED_SETTLEMENT " + json.dumps(reading, sort_keys=True),
            flush=True,
        )
        # Recorded here, from the asserts' own expressions over this same reading,
        # so a settle wait that times out still prints passed:false as it raises.
        gate.measured.update(reading=reading)
        gate.record(
            {
                "no_placeholder_left": reading["pending"] == 0,
                "kept_recording_not_called_undelivered": reading["undelivered"] == 0,
                "turn_settled_on_screen_once": reading["stored"] + reading["retryable"]
                == 1,
                "stored_turn_says_something": all(reading["storedText"]),
                "retryable_note_says_something": all(reading["retryableText"]),
            }
        )

    assert reading["pending"] == 0, f"a placeholder outlived the budget: {reading}"
    assert reading["undelivered"] == 0, (
        f"a recording the server kept was called undelivered: {reading}"
    )
    assert reading["stored"] + reading["retryable"] == 1, (
        f"the accepted turn is not on screen exactly once, settled: {reading}"
    )
    assert all(reading["storedText"]), f"the stored turn says nothing: {reading}"
    assert all(reading["retryableText"]), f"the retryable note says nothing: {reading}"
    print(f"AC5_ACCEPTED_SETTLED_AFTER_ACK_S {settled_after_ack_s:.3f}", flush=True)
    gate.measured.update(settled_after_ack_s=settled_after_ack_s)
    in_time = settled_after_ack_s <= AC5_TOLD_WITHIN_MS / 1000
    gate.record({"settled_or_told_within_the_apps_tries": in_time})
    assert in_time, (
        f"the accepted turn took {settled_after_ack_s:.1f}s from its ACK to settle, "
        f"past AC5_TOLD_WITHIN_MS: {reading}"
    )
    gate.emit()


_BG_FG_READING = """
() => {
  const users = [...document.querySelectorAll('.msg.user')];
  const text = (el) => (el.textContent || '').trim();
  const pending = users.filter(
    (el) => el.dataset.voicePending === 'true'
      || el.dataset.voiceProcessing === 'true',
  );
  const stranded = users.filter((el) => el.dataset.voiceUndelivered === 'true');
  const retryable = users.filter(
    (el) => el.dataset.voiceRetryable === 'true'
      && el.querySelector('button') !== null,
  );
  const delivered = users.filter(
    (el) =>
      !el.dataset.voicePending
      && !el.dataset.voiceProcessing
      && !el.dataset.voiceUndelivered
      && !el.dataset.voiceRetryable
      && !el.dataset.voiceUnheard
      && !el.dataset.voiceUnsent
      && !el.dataset.queued
      && text(el).length > 0,
  );
  return {
    pending: pending.length,
    stranded: stranded.length,
    strandedText: stranded.map(text),
    strandedRetries: stranded.filter(
      (el) => el.querySelector('[data-voice-undelivered-retry]') !== null,
    ).length,
    retryable: retryable.length,
    retryableText: retryable.map(text),
    delivered: delivered.length,
    deliveredText: delivered.map(text),
    unheard: users.filter((el) => el.dataset.voiceUnheard === 'true').length,
  };
}
"""

_BG_FG_SETTLED = (
    "() => { const r = ("
    + _BG_FG_READING
    + ")(); return r.pending === 0 && (r.delivered > 0 || r.retryable > 0 || r.stranded > 0); }"
)


def test_no_placeholder_survives_a_background_to_foreground_cycle(
    speaking_page: Page,
    real_voice_server: str,
) -> None:
    """AC-5's second sentence: zero placeholders survive a background->foreground cycle.

    Observation window (G-17): opens when the page returns to the foreground
    (`show_page` -> `document.hidden === false`) after backgrounding with a
    pending voice turn on screen; closes when the turn settles (zero pending
    bubbles and at least one settled user bubble) or at AC5_OBSERVATION_MS
    (AC5_TOLD_WITHIN_MS and 5s). The words are stored before the page is shown, so
    this one settles within 30s whatever the app's patience is, asserted separately
    as `settled_after_pending_s <= 30.0` from when the pending bubble first
    appeared.

    Positive witness (G-8): before backgrounding, at least one `.msg.user`
    bubble carries `data-voice-pending="true"`; during the cycle,
    `document.hidden` transitions `true` then `false`; on foreground, at least
    one settled user bubble (delivered words, retryable note with button, or
    stranded note with retry control) is present in the same `.msg.user`
    collection.

    Reddening value: `pending >= 1` on foreground after settlement/budget, or
    `settled_count == 0`, or `settled_after_pending_s > 30.0`.
    """
    page = speaking_page
    open_empty_conversation(page, real_voice_server)

    say_one_utterance(page)
    page.wait_for_function(
        "() => document.querySelectorAll('.msg.user[data-voice-pending]').length >= 1",
        timeout=TURN_BUDGET_MS,
    )
    pending_drawn_at = time.monotonic()
    pending_before_hide = int(
        page.evaluate(
            "() => document.querySelectorAll('.msg.user[data-voice-pending]').length"
        )
    )
    assert pending_before_hide >= 1, (
        "no pending bubble was present before backgrounding"
    )
    # The server's durable ACK on the pending bubble: backgrounding before it lands
    # takes the hidden page's undelivered branch instead of the durable one.
    page.wait_for_function(
        "() => document.querySelector("
        "'.msg.user[data-voice-pending][data-voice-transcribing=\"true\"]') !== null",
        timeout=TURN_BUDGET_MS,
    )
    acked_before_hide = True
    pending_turn = cast(
        "list[str]",
        page.evaluate("() => [[...pendingDurableAudioTurns.keys()][0], openSessionId]"),
    )

    visibility_session = None
    hidden_observed = False
    turn_stored_before_show = False
    visible_restored = False
    try:
        visibility_session, hidden_mechanism = hide_page(page)
        hidden_observed = bool(page.evaluate("() => document.hidden === true"))
        assert hidden_observed, (
            f"the page did not observe document.hidden=true via {hidden_mechanism}"
        )
        # Wait for the hidden-page disconnect to tear down the live channel or
        # for the durable ACK to land while hidden, so foregrounding exercises
        # the real return-from-background reconciliation path.
        page.wait_for_function(
            "() => document.hidden === true",
            timeout=5_000,
        )
        # The reported path: the return reads a session whose canonical turn is
        # already stored. Showing earlier reads it still being transcribed.
        wait_for_async_predicate(
            page,
            """async ([turnId, sessionId]) => {
                const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
                if (!response.ok) return false;
                const detail = await response.json();
                return (detail.turns || []).some(
                    (turn) => turn.role === "user" && turn.client_turn_id === turnId,
                );
            }""",
            pending_turn,
            timeout=TURN_BUDGET_MS,
        )
        turn_stored_before_show = True
    finally:
        show_page(page, visibility_session)
    visible_restored = bool(page.evaluate("() => document.hidden === false"))
    assert visible_restored, "the page did not return to document.hidden=false"

    gate = GateMarker(
        "AC-5",
        "no-placeholder-survives-a-background-to-foreground-cycle",
        start="foreground return after backgrounding with a pending voice turn",
        end="turn settles on screen or AC5_OBSERVATION_MS; budget <= 30s from pending",
        server=real_voice_server,
        pending_before_hide=pending_before_hide,
        hidden_mechanism=hidden_mechanism,
        hidden_observed=hidden_observed,
        visible_restored=visible_restored,
    )

    settled_after_pending_s: float | None = None
    try:
        page.wait_for_function(_BG_FG_SETTLED, timeout=AC5_OBSERVATION_MS)
        settled_after_pending_s = time.monotonic() - pending_drawn_at
    finally:
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to read bg->fg settlement"):
            reading = cast("dict[str, object]", page.evaluate(_BG_FG_READING))
        print(
            "AC5_BG_FG_SETTLEMENT " + json.dumps(reading, sort_keys=True),
            flush=True,
        )
        pending_count = int(cast("int", reading["pending"]))
        delivered_count = int(cast("int", reading["delivered"]))
        retryable_count = int(cast("int", reading["retryable"]))
        stranded_count = int(cast("int", reading["stranded"]))
        settled_count = delivered_count + retryable_count + stranded_count
        gate.measured.update(
            reading=reading,
            budget_s=30.0,
            settled_after_pending_s=settled_after_pending_s,
        )
        gate.record(
            {
                "pending_witness_before_hide": pending_before_hide >= 1,
                "acked_before_hide": acked_before_hide,
                "turn_stored_before_show": turn_stored_before_show,
                "hidden_and_visible_cycle_observed": hidden_observed
                and visible_restored,
                "no_placeholder_survives_foreground": pending_count == 0,
                "settled_user_turn_present": settled_count >= 1,
            }
        )

    assert pending_count == 0, (
        f"a placeholder survived the background->foreground cycle: {reading}"
    )
    assert settled_count >= 1, (
        f"no settled user turn appeared after background->foreground: {reading}"
    )
    if delivered_count:
        delivered_text = cast("list[str]", reading["deliveredText"])
        gate.record({"delivered_turn_has_words": all(delivered_text)})
        assert all(delivered_text), f"a delivered turn has no content: {reading}"
    if retryable_count:
        retryable_text = cast("list[str]", reading["retryableText"])
        gate.record({"retryable_note_has_text": all(retryable_text)})
        assert all(retryable_text), f"a retryable note says nothing: {reading}"
    if stranded_count:
        stranded_text = cast("list[str]", reading["strandedText"])
        stranded_retries = int(cast("int", reading["strandedRetries"]))
        gate.record(
            {
                "stranded_note_has_text": all(stranded_text),
                "stranded_note_has_retry": stranded_retries == stranded_count,
            }
        )
        assert all(stranded_text), f"a stranded note says nothing: {reading}"
        assert stranded_retries == stranded_count, (
            f"a stranded note has no retry control: {reading}"
        )
    assert settled_after_pending_s is not None
    print(
        f"AC5_BG_FG_SETTLED_AFTER_PENDING_S {settled_after_pending_s:.3f} (budget<=30.0)",
        flush=True,
    )
    gate.record({"settled_within_30s_budget": settled_after_pending_s <= 30.0})
    assert settled_after_pending_s <= 30.0, (
        f"the turn took {settled_after_pending_s:.1f}s to settle after "
        f"background->foreground, past AC-5's 30s budget: {reading}"
    )
    gate.emit()


_RETRYABLE_SEEN_FROM_NOW = """
() => {
  window.__ac5RetryableSeen = [];
  const chat = document.getElementById('chat');
  const look = () => {
    for (const el of chat.querySelectorAll('.msg.user[data-voice-retryable="true"]')) {
      window.__ac5RetryableSeen.push((el.textContent || '').trim());
    }
  };
  new MutationObserver(look).observe(chat, {
    subtree: true, childList: true, attributes: true, characterData: true,
  });
  look();
}
"""
_TURN_WORDS_STORED = """async ([turnId, sessionId]) => {
    const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
    if (!response.ok) return false;
    const detail = await response.json();
    return (detail.turns || []).some(
        (turn) => turn.role === "user" && turn.client_turn_id === turnId,
    );
}"""


def test_a_return_while_my_message_is_answered_shows_it_once_and_never_unanswered(
    speaking_page: Page,
    real_voice_server: str,
) -> None:
    """AC-5 with AC-8: a return from the background while my message is still being
    transcribed leaves it one bubble, its words, and never tells me it was not
    answered; the answer then arrives.

    Precondition: the durable ACK landed before backgrounding, and the server has not
    stored the turn's words when the page returns (else a precondition void).
    Observation window (G-17): every DOM change from just before the return until the
    turn settles to its words (AC5_OBSERVATION_MS) and the answer is drawn
    (TURN_BUDGET_MS). Positive witness: the turn's words and the answer drawn.
    Reddening values: a bubble left pending or retryable beside the turn's words
    (`pending` or `retryable` > 0 at the end, D1); `retryable_seen` non-empty, "reached
    me, but I couldn't answer it" drawn while the server was still answering (D2).
    """
    page = speaking_page
    open_empty_conversation(page, real_voice_server)
    say_one_utterance(page)
    page.wait_for_function(
        "() => document.querySelector("
        "'.msg.user[data-voice-pending][data-voice-transcribing=\"true\"]') !== null",
        timeout=TURN_BUDGET_MS,
    )
    pending_turn = cast(
        "list[str]",
        page.evaluate("() => [[...pendingDurableAudioTurns.keys()][0], openSessionId]"),
    )
    visibility_session = None
    try:
        visibility_session, hidden_mechanism = hide_page(page)
        hidden_observed = bool(page.evaluate("() => document.hidden === true"))
        assert hidden_observed, (
            f"the page did not observe document.hidden=true via {hidden_mechanism}"
        )
        stored_before_return = bool(page.evaluate(_TURN_WORDS_STORED, pending_turn))
        if stored_before_return:
            declare_void(
                "precondition",
                "the turn's words were stored before the page returned",
                {"turn": pending_turn},
                pending={},
                explains={},
            )
        page.evaluate(_RETRYABLE_SEEN_FROM_NOW)
    finally:
        show_page(page, visibility_session)
    visible_restored = bool(page.evaluate("() => document.hidden === false"))
    assert visible_restored, "the page did not return to document.hidden=false"

    gate = GateMarker(
        "AC-5",
        "a-return-while-my-message-is-answered-shows-it-once-and-never-unanswered",
        start="just before the foreground return, the turn's words not yet stored",
        end="the turn settles to its words and its answer is drawn",
        server=real_voice_server,
        hidden_mechanism=hidden_mechanism,
    )
    words_settled = False
    answered = False
    try:
        try:
            page.wait_for_function(
                "() => { const r = ("
                + _BG_FG_READING
                + ")(); return r.pending === 0 && r.retryable === 0 && r.delivered > 0; }",
                timeout=AC5_OBSERVATION_MS,
            )
            words_settled = True
        except PlaywrightTimeoutError:
            words_settled = False
        page.wait_for_function(
            "() => [...document.querySelectorAll('#chat .msg.assistant')]"
            ".some((el) => (el.textContent || '').trim().length > 0)",
            timeout=TURN_BUDGET_MS,
        )
        answered = True
    finally:
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to read the return"):
            reading = cast("dict[str, object]", page.evaluate(_BG_FG_READING))
            retryable_seen = cast(
                "list[str]", page.evaluate("() => window.__ac5RetryableSeen || []")
            )
        print(
            "AC5_RETURN_WHILE_ANSWERED "
            + json.dumps({"reading": reading, "retryable_seen": retryable_seen}),
            flush=True,
        )
        gate.measured.update(reading=reading, retryable_seen=retryable_seen)
        gate.record(
            {
                "words_not_stored_before_return": not stored_before_return,
                "hidden_and_visible_cycle_observed": hidden_observed
                and visible_restored,
                "no_unanswered_note_while_answered": not retryable_seen,
                "turn_settled_to_its_words": words_settled,
                "answer_drawn": answered,
            }
        )

    assert words_settled, (
        f"my message did not settle to one bubble of its words after the return: {reading}"
    )
    assert reading["delivered"] == 1, f"my message was drawn more than once: {reading}"
    assert not retryable_seen, (
        f"my message was called unanswered while it was still being answered: {retryable_seen}"
    )
    gate.emit()
