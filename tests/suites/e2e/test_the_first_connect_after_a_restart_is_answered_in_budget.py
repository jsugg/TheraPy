"""AC-13 / AC-1 — the connect the owner actually makes is the first one.

The spec gates `offer_post -> offer_answer` at a HARD 500ms. One test enforces
that today, and it enforces it against `real_voice_server` — a server the lane
has already waited for (`wait_for_warm_models=True`), so by the time an offer
reaches it the voice stack has long been imported and the offer's own dependency
costs single-digit milliseconds. The recorded control arm is
`0.0 / 6.8 / 15.3 / 16.7 ms`.

Nobody connects to that server. The owner restarts the process and opens the
app, and their offer lands while the startup warm-up still holds the
`therapy.integrations.pipecat.pipeline` module lock. `get_voice_gateway`
(`app.py:581`) is a sync FastAPI dependency that builds the gateway lazily, on
the first offer, inside the request — so that offer blocks on the import behind
the warm-up. Recorded on exactly that server shape:
`919.6 ms` idle and `1573.5 / 1809.7 / 2703.2 / 3292.8 / 3437.2 ms` loaded.

That is AC-13's binding sentence — *no call on any thread may hold the GIL long
enough to prevent the event loop from servicing an ICE, DTLS, or SCTP callback*
— and it breaches AC-1's answer-leg budget the same way the synchronous
migration did. It is also what the owner sees after every restart, because the
browser abandons the POST at its own `OFFER_BUDGET_MS` and draws
"Connection failed. Check your network and try again." for something that was
never about the network.

So this test asserts the contract the server owes whatever state it is in:
**every** `/api/offer` is answered inside the budget. A server that is ready
answers with an SDP; a server that is still starting says so, quickly. What it
may not do is accept the request and hold it for seconds.

Real e2e: `speaking_page` drives the shipped app in a real browser with a real
getUserMedia fed a real WAV, against a real server process reached over real
HTTP, negotiating over the real TURN relay. Nothing on the connect path is
stubbed — the stand-ins `THERAPY_TEST_MODE` ships are for hearing, thinking and
speaking, none of which this test reaches, and the cold cost being measured is
the voice stack's import, which test mode pays in full (`_import_the_voice_stack`
is warmed in every mode, deliberately).

The production variant (C2 S12) makes the same connect to the shipped stack,
`production_cold_server`: real models, one real worker, admitted at `/health`.
Its offers are refused `warming` by main until its warm-up ends, then by the
dispatcher's rule 5 until a worker is warm; the worker that serves the connect
must have been warm when main reserved it, by the worker's own word.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.e2e.inference_fault import records
from tests.utils.gate_marker import print_gate_assertion
from tests.utils.gate_void import declare_void
from tests.utils.server_events import ServerEventCursor

pytestmark = pytest.mark.e2e

# The spec's segment table, `offer_post -> offer_answer`, HARD. Not a ceiling
# invented here: the same constant the warm-server test gates on.
OFFER_ANSWER_BUDGET_MS = 500

# How long either cold connect may take to read 'listening' before it counts as
# hung; a hang bound, not a latency budget. Derived from the production cold
# variant, the longer path (C2 S12, one worker, 2026-11-09): startup to
# 'listening' was 14.6-18.1 s loaded (CPUs 0-1, n=5; inference 9.4-12.7 s, the
# worker's warm-up 3.6-3.9 s, 0.6 s between them, <1 s to reservation) and
# 16.8-19.8 s quiet (n=5), with a 27.5 s tail on a cold page cache. Twice that
# tail, rounded up. It stays inside the client's 90 s warming patience
# (`WARMING_PATIENCE_MS`, app.js), so a connect the owner would still wait
# through is the only kind this reports as hung.
CONNECT_CEILING_MS = 60_000

# The warming refusals' messages tell their gates apart (C2 §4): the dispatcher's
# rule 5, no warm worker (`_refusal` in `therapy/voice/workers/dispatcher.py`, the
# only raiser of `VoiceWarming`), and main's two gates in front of it, prewarm
# unfinished or gateway absent (`_require_prewarm_done`, `get_voice_gateway`).
NO_WARM_WORKER = "No conversation worker is warm yet"
STILL_STARTING = "The voice stack is still starting."

# How far the log may trail the page once it reads 'listening': a bound on a wait
# for the answered peer's first worker record, not a pause.
LOG_SETTLE_S = 10.0

# What the app tells the owner when it has decided the network is at fault. A
# server that is merely still starting must never produce it.
NETWORK_DIAGNOSIS = (
    "Connection failed. Check your network and try again.",
    "La conexión falló. Revisa tu red e inténtalo de nuevo.",
    "A conexão falhou. Verifique sua rede e tente novamente.",
)

# Installed before app JS. It records every `/api/offer` round trip — not just
# the one that succeeded — because a fix that lets the client retry would make a
# last-attempt-only measurement pass while the owner waited exactly as long. The
# fetch wrapper passes the call straight through and returns the real response.
_INSTRUMENT = """
(() => {
  window.__offers = [];
  const origFetch = window.fetch;
  window.fetch = function (...a) {
    const url = (a[0] && a[0].url) || a[0] || '';
    if (typeof url !== 'string' || url.indexOf('/api/offer') === -1) {
      return origFetch.apply(this, a);
    }
    const started = performance.now();
    return origFetch.apply(this, a).then(
      (r) => {
        const offer = { ms: performance.now() - started, status: r.status, at: started };
        // Which gate refused it, and the peer an answer named, read off a clone
        // so the app's own read of the body is untouched and never waited on.
        offer.retry_after = r.headers.get('Retry-After');
        offer.body = 'pending';
        window.__offers.push(offer);
        r.clone().json().then(
          (body) => {
            const detail = body && typeof body.detail === 'object' ? body.detail : null;
            offer.reason = detail ? (detail.reason ?? null) : null;
            offer.message = detail ? (detail.message ?? null) : null;
            offer.pc_id = body && typeof body.pc_id === 'string' ? body.pc_id : null;
            offer.body = 'read';
          },
          () => { offer.body = 'unreadable'; },
        );
        return r;
      },
      (e) => {
        window.__offers.push({ ms: performance.now() - started, status: 'threw', at: started });
        throw e;
      },
    );
  };

  // A slow offer is either a held request or a browser too busy to send or
  // read it. Resource Timing splits the round trip and a 10 ms main-thread
  // heartbeat says how free the page was meanwhile; both are kept, not judged.
  performance.setResourceTimingBufferSize(2000);
  window.__beats = [];
  const beat = () => {
    window.__beats.push(performance.now());
    if (window.__beats.length < 20000) setTimeout(beat, 10);
  };
  setTimeout(beat, 10);

  // A point-in-time read would miss a diagnosis that flickered while the app
  // retried, so every sighting is kept for the whole run.
  const WRONG = %WRONG%;
  window.__networkDiagnosisSeen = [];
  // The wall-clock instant the ring first reads 'listening', to set against the
  // server log's own startup stamp.
  window.__listeningAt = null;
  const scan = () => {
    const text = document.body ? (document.body.textContent || '') : '';
    if (WRONG.some((w) => text.includes(w))) {
      window.__networkDiagnosisSeen.push(performance.now());
    }
    const ring = document.getElementById('status');
    if (window.__listeningAt === null && ring && ring.textContent === 'listening') {
      window.__listeningAt = { epoch_ms: Date.now(), perf_ms: performance.now() };
    }
  };
  const start = () => {
    new MutationObserver(scan).observe(
      document.body, { childList: true, subtree: true, characterData: true },
    );
    scan();
  };
  if (document.body) start();
  else document.addEventListener('DOMContentLoaded', start);
})();
""".replace("%WRONG%", str(list(NETWORK_DIAGNOSIS)))

# Per offer: where its round trip went, and how much of it the page's own main
# thread was free. Matched to Resource Timing by start time, since every offer
# goes to the same URL.
_OFFER_TIMING = """() => {
  const entries = performance.getEntriesByType('resource')
    .filter((e) => e.name.includes('/api/offer'));
  const beats = window.__beats || [];
  const round = (value) => (value === null ? null : Math.round(value * 10) / 10);
  return window.__offers.map((o) => {
    const end = o.at + o.ms;
    let entry = null;
    for (const e of entries) {
      if (entry === null || Math.abs(e.startTime - o.at) < Math.abs(entry.startTime - o.at)) {
        entry = e;
      }
    }
    const inside = beats.filter((t) => t > o.at && t <= end);
    let longest = 0;
    let previous = o.at;
    for (const t of inside) {
      longest = Math.max(longest, t - previous);
      previous = t;
    }
    longest = Math.max(longest, end - previous);
    return {
      status: o.status,
      ms: round(o.ms),
      fetch_to_request: entry ? round(entry.requestStart - entry.fetchStart) : null,
      request_to_response: entry ? round(entry.responseStart - entry.requestStart) : null,
      response_to_end: entry ? round(entry.responseEnd - entry.responseStart) : null,
      beats_served: inside.length,
      beats_expected: Math.floor(o.ms / 10),
      longest_main_thread_gap: round(longest),
    };
  });
}"""


# One marker per binding assert, printed ahead of it: no `finally` to print from.
_print_gate_assertion = partial(
    print_gate_assertion,
    "AC-13",
    "every-offer-to-a-starting-server-is-answered-inside-500ms",
    start="init script runs, before any app JS",
    end="the ring reads 'listening'",
)


def test_a_server_that_is_still_starting_answers_the_offer_inside_its_budget(
    speaking_page: Page, cold_server: str, record_property: object
) -> None:
    """The first offer after a restart is answered in budget, and the app connects.

    Observation window (G-17): opens when the init script runs, before any app
    JS, and closes when the ring reads 'listening'. Every `/api/offer` round
    trip the page makes inside that window is recorded and gated; there is no
    sampling and no last-attempt-only read, so an attempt that took seconds
    cannot hide behind a later one that did not. Nothing outside the window is
    measured — in particular the warm-up's own duration, which is the server's
    business and is not what this asserts.

    What reds this (stated before running, G-8): any single `/api/offer`
    response later than 500ms. Today's cold measurements of that same span are
    919.6ms idle and 1573.5-3437.2ms loaded, so the expected red is one offer at
    roughly one and a half to three and a half seconds.

    The connect assertion is the positive witness the budget assertion needs
    (G-8/r13): `__offers` can be empty because the app never got as far as
    posting, and an empty collection satisfies "every entry was fast" without
    observing anything. Reaching 'listening' proves the page really connected
    over this server, so the recorded offers are the offers of a real connect.
    """
    page = speaking_page
    page.add_init_script(_INSTRUMENT)

    page.goto(f"{cold_server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()

    expect(page.locator("#status")).to_have_text(
        "listening", timeout=CONNECT_CEILING_MS
    )

    offers = page.evaluate("() => window.__offers")
    diagnoses = page.evaluate("() => window.__networkDiagnosisSeen")

    line = "AC-13[cold] offers: " + " ".join(
        f"{o['status']}@{o['ms']:.0f}ms" for o in offers
    )
    timing = "AC-13[cold] offer timing: " + json.dumps(
        page.evaluate(_OFFER_TIMING), separators=(",", ":")
    )
    print(line)
    print(timing)
    if callable(record_property):
        record_property("ac13_cold_offer_answers", line)

    gate_measured: dict[str, object] = {
        "offers": [{"status": o["status"], "ms": o["ms"]} for o in offers],
        "budget_ms": OFFER_ANSWER_BUDGET_MS,
        "network_diagnosis_sightings": len(diagnoses),
    }
    gate_witness: dict[str, object] = {
        "server": cold_server,
        "offer_attempts": len(offers),
    }
    # Liveness of the run is not liveness of the capture: without this the two
    # assertions below are both satisfiable by a page that posted nothing.
    _print_gate_assertion(
        {"instrument_saw_an_offer": bool(offers)},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert offers, (
        "the app reached 'listening' without this instrument seeing a single "
        "/api/offer, so the wrapper is not installed and the budget below was "
        "never measured on anything"
    )

    slow = [o for o in offers if o["ms"] > OFFER_ANSWER_BUDGET_MS]
    _print_gate_assertion(
        {"no_offer_over_budget": not slow},
        measured={**gate_measured, "slow_offers": len(slow)},
        witness=gate_witness,
    )
    assert not slow, (
        f"the server held {len(slow)} of {len(offers)} offer(s) past the "
        f"{OFFER_ANSWER_BUDGET_MS}ms HARD budget for answering one — "
        + ", ".join(f"{o['status']} after {o['ms']:.0f}ms" for o in slow)
        + ". A server that is still starting owes a fast answer saying so, not a "
        "held request; every one of these was time the owner spent looking at "
        f"'connecting…' after a restart. {timing}"
    )

    _print_gate_assertion(
        {"no_network_diagnosis_shown": not diagnoses},
        measured=gate_measured,
        witness=gate_witness,
    )
    assert not diagnoses, (
        "the app told the owner to check their network while the server was "
        f"merely still starting — {len(diagnoses)} sighting(s), offers: {line}"
    )


# The production cold variant (C2 S12): the same first connect, against the
# shipped stack. Its offers meet the dispatcher's rule 5 until a worker is warm,
# and the worker that serves the connect must have been warm when main chose it.

_PRODUCTION_CLAIM = "the-first-connect-to-a-starting-production-server-is-served-warm"

#: The record main writes as T1 reserves an attempt on a worker (C2 §4).
_RESERVATION = ("voice.dispatch", "reserve")

#: Each conjunct's assert, in the order they are checked: assignment first, so a
#: worker chosen cold reads as that, not as whatever its cold answer broke later.
_PRODUCTION_ORDER: tuple[tuple[str, str], ...] = (
    ("instrument_saw_an_offer", "the instrument saw no /api/offer at all"),
    ("every_offer_body_read", "an offer's response body could not be read as JSON"),
    ("reservation_witnessed", "main wrote no reservation record for any offer"),
    ("every_reservation_warm_at_decision", "main assigned a worker while it was cold"),
    (
        "every_reservation_after_its_workers_warm_record",
        "main assigned a worker while it was cold: the reservation precedes that "
        "incarnation's own successful `worker.warm`",
    ),
    ("reached_listening", "the ring never read 'listening'"),
    (
        "answered_peer_runs_in_a_reserved_warm_worker",
        "the answered peer does not join to a warm worker main reserved",
    ),
    ("dispatcher_refused_an_offer", "no offer met the dispatcher's rule 5"),
    ("dispatcher_refusals_ask_a_retry", "a rule-5 refusal named no Retry-After"),
    (
        "connected_after_a_dispatcher_refusal",
        "no offer was answered after a rule-5 refusal",
    ),
    ("no_offer_over_budget", "an offer was answered past the 500ms HARD budget"),
    ("no_network_diagnosis_shown", "the app blamed the network while starting"),
)

#: The input that reds each conjunct, stated before running (G-8) and printed.
_PRODUCTION_REDS_IF: Mapping[str, str] = {
    "instrument_saw_an_offer": "zero captured offers",
    "every_offer_body_read": "any offer body not parsed as JSON",
    "reservation_witnessed": "zero voice.dispatch operation=reserve records",
    "every_reservation_warm_at_decision": "any reserve record with outcome != 'warm'",
    "every_reservation_after_its_workers_warm_record": (
        "any reserve record with no earlier worker.warm[success] of its index+incarnation"
    ),
    "reached_listening": f"no 'listening' within CONNECT_CEILING_MS={CONNECT_CEILING_MS}",
    "answered_peer_runs_in_a_reserved_warm_worker": (
        "the 200's pc_id has no voice.peer_promotion, or its process logged no single "
        "worker.warm[success], or that index+incarnation was never reserved"
    ),
    "dispatcher_refused_an_offer": f"no 503 warming offer saying {NO_WARM_WORKER!r} (VOID)",
    "dispatcher_refusals_ask_a_retry": "a rule-5 503 without a positive Retry-After",
    "connected_after_a_dispatcher_refusal": "no 200 started after a rule-5 503",
    "no_offer_over_budget": f"any offer round trip > {OFFER_ANSWER_BUDGET_MS}ms",
    "no_network_diagnosis_shown": "any sighting of the network-failure text",
}

#: False only because the stimulus never formed: a worker was warm before any
#: offer passed main's gates, so rule 5 was never met (ruling 2 of the S12 brief).
_NO_RULE_5: Mapping[str, str] = {
    "dispatcher_refused_an_offer": (
        "a worker was warm before any offer passed main's own gates, so the "
        "dispatcher's rule 5 was never met"
    ),
    "connected_after_a_dispatcher_refusal": "there was no rule-5 refusal to follow",
}

type _Record = dict[str, Any]
type _Ordered = tuple[int, _Record]


def _gate_of(offer: Mapping[str, Any]) -> str:
    """Which gate answered an offer, from its status and nested warming body."""
    if offer["status"] == 200:
        return "answered"
    if offer["status"] == 503 and offer.get("reason") == "warming":
        if offer.get("message") == NO_WARM_WORKER:
            return "dispatcher"
        if offer.get("message") == STILL_STARTING:
            return "main"
        return "warming_unnamed"
    return f"other_{offer['status']}"


def _named(log: Sequence[_Record], name: str, **fields: object) -> list[_Ordered]:
    """`name`'s records carrying each of `fields`, with their place in the log."""
    return [
        (ordinal, record)
        for ordinal, record in enumerate(log)
        if record.get("event.name") == name
        and all(record.get(key) == value for key, value in fields.items())
    ]


def _identity(record: Mapping[str, object]) -> tuple[object, object]:
    return record.get("index"), record.get("incarnation")


def _epoch_ms(record: Mapping[str, object]) -> float:
    return datetime.fromisoformat(str(record["timestamp"])).timestamp() * 1000


def _since(origin: Mapping[str, object] | None, later: float | None) -> float | None:
    if origin is None or later is None:
        return None
    return round(later - _epoch_ms(origin), 1)


@dataclass(frozen=True)
class _ColdConnect:
    """What one production cold connect showed the page and wrote to the log."""

    offers: list[dict[str, Any]]
    diagnoses: list[float]
    listening_at: Mapping[str, float] | None
    log: list[_Record]
    answered_pc_id: str | None

    def reservations(self) -> list[_Ordered]:
        name, operation = _RESERVATION
        return _named(self.log, name, operation=operation)

    def serving_warm(self) -> _Record | None:
        """The answered peer's process's one successful `worker.warm`, if any."""
        if self.answered_pc_id is None:
            return None
        promotions = _named(self.log, "voice.peer_promotion", pc_id=self.answered_pc_id)
        if not promotions:
            return None
        instance = promotions[0][1].get("service.instance.id")
        warm = [
            record
            for _, record in _named(self.log, "worker.warm", outcome="success")
            if record.get("service.instance.id") == instance
        ]
        return warm[0] if len(warm) == 1 else None

    def conjuncts(self) -> dict[str, bool]:
        offers = self.offers
        refusals = [offer for offer in offers if _gate_of(offer) == "dispatcher"]
        warm_at = {
            _identity(record): ordinal
            for ordinal, record in _named(self.log, "worker.warm", outcome="success")
        }
        reservations = self.reservations()
        serving = self.serving_warm()
        return {
            "instrument_saw_an_offer": bool(offers),
            "every_offer_body_read": all(
                offer.get("body") == "read" for offer in offers
            ),
            "reservation_witnessed": bool(reservations),
            "every_reservation_warm_at_decision": all(
                record.get("outcome") == "warm" for _, record in reservations
            ),
            "every_reservation_after_its_workers_warm_record": all(
                warm_at.get(_identity(record), ordinal) < ordinal
                for ordinal, record in reservations
            ),
            "reached_listening": self.listening_at is not None,
            "answered_peer_runs_in_a_reserved_warm_worker": serving is not None
            and any(
                _identity(record) == _identity(serving) for _, record in reservations
            ),
            "dispatcher_refused_an_offer": bool(refusals),
            "dispatcher_refusals_ask_a_retry": all(
                str(offer.get("retry_after") or "").isdigit()
                and int(str(offer["retry_after"])) > 0
                for offer in refusals
            ),
            "connected_after_a_dispatcher_refusal": any(
                offer["status"] == 200 and offer["at"] > refusal["at"]
                for refusal in refusals
                for offer in offers
            ),
            "no_offer_over_budget": all(
                offer["ms"] <= OFFER_ANSWER_BUDGET_MS for offer in offers
            ),
            "no_network_diagnosis_shown": not self.diagnoses,
        }

    def timeline(self) -> dict[str, object]:
        """Startup to `listening`, split where the ceiling derivation needs it (ruling 5).

        Server spans are on the container's clock; the `listening` ones subtract it
        from the browser's, which the run tools hold within 0.5 s of it.
        """
        starting = next(
            iter(_named(self.log, "app.starting", operation="lifecycle")), (0, None)
        )[1]
        inference = next(
            iter(_named(self.log, "models.serving", component="inference")), (0, None)
        )[1]
        reservations = self.reservations()
        reserved = reservations[0][1] if reservations else None
        warm = self.serving_warm()
        warm_ms = None if warm is None else float(warm["duration_ms"])
        warm_end = None if warm is None else _epoch_ms(warm)
        listening = None if self.listening_at is None else self.listening_at["epoch_ms"]
        first_offer_at = min((offer["at"] for offer in self.offers), default=None)
        return {
            "startup_to_inference_serving_ms": _since(
                starting, None if inference is None else _epoch_ms(inference)
            ),
            "serving_worker_warm_ms": warm_ms,
            "serving_worker_phase_ms": None if warm is None else warm.get("phase_ms"),
            "inference_serving_to_worker_warm_start_ms": _since(
                inference,
                None if warm_end is None or warm_ms is None else warm_end - warm_ms,
            ),
            "worker_warm_to_reservation_ms": _since(
                warm, None if reserved is None else _epoch_ms(reserved)
            ),
            "reservation_to_listening_ms": _since(reserved, listening),
            "startup_to_listening_ms": _since(starting, listening),
            "first_offer_to_listening_ms": (
                None
                if self.listening_at is None or first_offer_at is None
                else round(self.listening_at["perf_ms"] - first_offer_at, 1)
            ),
        }

    def measured(self, timeline: Mapping[str, object]) -> dict[str, object]:
        gates = [_gate_of(offer) for offer in self.offers]
        serving = self.serving_warm()
        return {
            "offers": [
                {"gate": gate, "status": offer["status"], "ms": round(offer["ms"], 1)}
                for gate, offer in zip(gates, self.offers, strict=True)
            ],
            "offers_by_gate": {
                gate: gates.count(gate) for gate in dict.fromkeys(gates)
            },
            "reservations": [
                {
                    "ordinal": ordinal,
                    "outcome": record.get("outcome"),
                    "slot": record.get("slot"),
                    "index": record.get("index"),
                    "incarnation": record.get("incarnation"),
                }
                for ordinal, record in self.reservations()
            ],
            "answered_pc_id": self.answered_pc_id,
            "serving_worker": None if serving is None else list(_identity(serving)),
            "network_diagnosis_sightings": len(self.diagnoses),
            "budget_ms": OFFER_ANSWER_BUDGET_MS,
            "timeline": dict(timeline),
            "reds_if": dict(_PRODUCTION_REDS_IF),
        }


def test_a_starting_production_server_serves_my_first_connect_from_a_warm_worker(
    speaking_page: Page,
    production_cold_server: str,
    production_cold_server_log_path: Path,
    record_property: object,
) -> None:
    """Rule 5 at boot: "warming" until a worker is warm, then that worker serves me.

    Observation windows (G-17). Browser: opens when the init script runs, before
    any app JS, and closes when the ring reads 'listening' (or at
    CONNECT_CEILING_MS); every `/api/offer` inside it is captured with its gate,
    Retry-After and answered `pc_id`. Server: this fresh server's whole log, from
    byte zero (its startup records are evidence) to the first record of the
    answered peer, waited for at most LOG_SETTLE_S past 'listening'.

    What reds this (G-8, printed as `reds_if`): at HEAD, zero reservation records
    (main writes none); with an incarnation assignable from a `warm=false` hello,
    a reservation whose outcome is 'cold' and that precedes the worker's own
    `worker.warm[success]`; any offer slower than 500ms; any network diagnosis.
    A run whose offers never met rule 5 is a precondition VOID, never a pass.
    """
    page = speaking_page
    page.add_init_script(_INSTRUMENT)
    with ServerEventCursor(production_cold_server_log_path) as cursor:
        page.goto(f"{production_cold_server}/")
        history = page.locator("#history")
        if history.is_visible():
            history.click()
        page.locator("#session-new").click()
        try:
            expect(page.locator("#status")).to_have_text(
                "listening", timeout=CONNECT_CEILING_MS
            )
        except AssertionError:
            pass  # judged below, after what assignment did is read
        offers = cast("list[dict[str, Any]]", page.evaluate("() => window.__offers"))
        answered = [
            offer["pc_id"]
            for offer in offers
            if offer["status"] == 200 and isinstance(offer.get("pc_id"), str)
        ]
        answered_pc_id = answered[-1] if answered else None
        if answered_pc_id is not None:
            try:
                cursor.wait_for_fields(
                    {"event.name": "voice.peer_promotion", "pc_id": answered_pc_id},
                    timeout=LOG_SETTLE_S,
                )
            except TimeoutError:
                pass  # the join conjunct reports it
        connect = _ColdConnect(
            offers=offers,
            diagnoses=cast(
                "list[float]", page.evaluate("() => window.__networkDiagnosisSeen")
            ),
            listening_at=cast(
                "Mapping[str, float] | None",
                page.evaluate("() => window.__listeningAt"),
            ),
            log=records(production_cold_server_log_path),
            answered_pc_id=answered_pc_id,
        )

    conjuncts = connect.conjuncts()
    timeline = connect.timeline()
    measured = connect.measured(timeline)
    timing = "AC-13[production-cold] offer timing: " + json.dumps(
        page.evaluate(_OFFER_TIMING), separators=(",", ":")
    )
    print("AC-13[production-cold] timeline: " + json.dumps(timeline))
    print(timing)
    if callable(record_property):
        record_property("ac13_production_cold_timeline", json.dumps(timeline))

    stimulus_only = {
        name: holds for name, holds in conjuncts.items() if name not in _NO_RULE_5
    }
    if not conjuncts["dispatcher_refused_an_offer"] and all(stimulus_only.values()):
        declare_void(
            "precondition",
            "no offer met the dispatcher's rule 5 (a worker was warm first)",
            {"offers_by_gate": measured["offers_by_gate"], **timeline},
            pending=conjuncts,
            explains=_NO_RULE_5,
        )
    print_gate_assertion(
        "AC-13",
        _PRODUCTION_CLAIM,
        conjuncts,
        start="init script runs, before any app JS; server log from byte zero",
        end="the ring reads 'listening'; the answered peer's first worker record",
        measured=measured,
        witness={
            "server": production_cold_server,
            "log": str(production_cold_server_log_path),
            "offer_attempts": len(offers),
        },
    )
    for name, failure in _PRODUCTION_ORDER:
        assert conjuncts[name], (
            f"{failure} ({name}); measured: "
            + json.dumps(measured, default=str, separators=(",", ":"))
            + f"; {timing}"
        )
