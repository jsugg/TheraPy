"""Asking for a blank conversation wins against the one still being resolved.

Coming back to the app opens whatever conversation was left open. Deciding
which one that is costs a round trip, and the owner can tap *New* inside it —
on a phone over a slow link, routinely. What they must never get is the new
conversation they asked for with yesterday's words already in it.

Real server, real store, real WebRTC, the shipped browser app. The only thing
standing in for anything is the seeded turn, which is written through the
server's own test endpoint rather than by speaking — the conversation that has
to already exist here is a precondition, not the subject.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import cast

import pytest
from playwright.sync_api import Page, Response, Route, expect

pytestmark = pytest.mark.e2e

_SEEDED = "A late meeting drained me and I want to talk it through."
_CONNECT_CEILING_MS = 60_000
_ARRIVAL_CEILING_MS = 15_000


def _seed_one_open_conversation(page: Page, server: str) -> None:
    """Leave exactly one unfinalised conversation for arrival to find."""
    response = page.request.post(
        f"{server}/api/testing/agent/turn",
        data={"text": _SEEDED, "language": "en", "finalize": False},
    )
    assert response.ok, response.text()


def _the_conversation_arrival_will_offer(page: Page, server: str) -> str:
    """Assert there IS something to wrongly draw, and say which conversation.

    Without this the test could go green because arrival had nothing to open,
    which proves nothing about what happens when it does.
    """
    probe = page.request.get(f"{server}/api/resumable")
    assert probe.ok, probe.text()
    payload: object = probe.json()
    assert isinstance(payload, dict)
    named = cast("dict[str, object]", payload).get("session_id")
    assert isinstance(named, str), (
        "the seeded conversation is not resumable, so arrival has nothing to "
        f"open and this test cannot observe its subject: {payload!r}"
    )
    assert named, "the probe named an empty conversation, which arrival ignores"
    return named


@contextmanager
def _hold_resumable_probe(page: Page) -> Generator[list[Route]]:
    """Hold `**/api/resumable` requests for the race window, then unroute."""
    held: list[Route] = []

    def _capture(route: Route) -> None:
        held.append(route)

    page.route("**/api/resumable", _capture)
    try:
        yield held
    finally:
        page.unroute("**/api/resumable", _capture)


def test_a_conversation_asked_for_while_arrival_is_still_resolving_is_blank(
    webrtc_page: Page, full_user_journey_server: str
) -> None:
    """Tapping New before arrival lands opens a blank conversation, not the old one."""
    page = webrtc_page
    server = full_user_journey_server
    _seed_one_open_conversation(page, server)
    resumable = _the_conversation_arrival_will_offer(page, server)

    # The probe is HELD, not faked: the request is made, the server answers it,
    # and the answer is simply not delivered until the owner has asked for a
    # blank conversation. That is the field condition -- a phone on a slow link
    # -- expressed without a sleep and without anything standing in for the
    # server. Loopback resolves this probe in single-digit milliseconds, which
    # is why an unheld run cannot enter the window at all; the first attempt at
    # this test reported exactly that and refused to pass.
    answered: list[str] = []
    with _hold_resumable_probe(page) as held:
        page.goto(f"{server}/")
        history = page.locator("#history")
        if history.is_visible():
            history.click()
        page.locator("#session-new").click()
        assert held, (
            "arrival never asked where it was landing, so this run never entered "
            "the window it is about; it is inconclusive, not green"
        )

        page.on("response", lambda response: _note_arrival_probe(response, answered))
        with page.expect_response("**/api/resumable"):
            held[0].continue_()

    # Observation window: opens where the probe is released above, closes here.
    # Arrival decides in the continuation of that very response and reads over
    # one local round trip; negotiating a peer takes seconds. So anything
    # arrival was going to draw is on screen before this settles.
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=_CONNECT_CEILING_MS
    )
    assert answered, (
        "the arrival probe never answered at all, so the app never decided "
        "which conversation to open and there was nothing to race"
    )

    try:
        expect(page.locator(".msg")).to_have_count(0, timeout=_ARRIVAL_CEILING_MS)
    except AssertionError:
        # Which conversation leaked, not merely that one did. Printed, then the
        # original assertion is re-raised unchanged.
        leaked = page.evaluate(
            """() => [...document.querySelectorAll(".msg")].map((el) => ({
                audio: el.dataset.audioUrl || "",
                text: (el.textContent || "").trim().slice(0, 200),
            }))"""
        )
        print(f"[arrival] the blank conversation should have been {resumable!r}-free")
        print(f"[arrival] drawn: {leaked}")
        raise


def _note_arrival_probe(response: Response, answered: list[str]) -> None:
    """Record every answer to the probe that decides where arrival lands."""
    if "/api/resumable" in response.url:
        answered.append(response.url)
