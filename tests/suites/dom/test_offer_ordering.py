"""The page orders its offers even when the network delivers them out of order."""

from __future__ import annotations

import json
from urllib.parse import parse_qs, urlsplit

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def test_offer_retries_keep_one_page_id_and_attempt_sequence(
    app: AppHarness,
) -> None:
    urls: list[str] = []

    def answer_offer(route: Route) -> None:
        urls.append(route.request.url)
        if len(urls) == 1:
            route.fulfill(
                status=503,
                headers={"Retry-After": "0.001"},
                content_type="application/json",
                body=json.dumps({"detail": {"reason": "warming"}}),
            )
            return
        route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {
                    **app.api["/api/offer"],
                    "pc_id": f"ordered-peer-{len(urls)}",
                }
            ),
        )

    app.page.route("**/api/offer*", answer_offer)
    app.start_conversation()
    app.page.evaluate("() => disconnectConversation()")
    app.start_conversation()

    queries = [parse_qs(urlsplit(url).query) for url in urls]
    assert len(queries) == 3
    assert len({query["client_id"][0] for query in queries}) == 1
    sequences = [int(query["seq"][0]) for query in queries]
    assert sequences[0] == sequences[1]
    assert sequences[2] == sequences[1] + 1


def test_a_late_stale_conflict_is_still_an_aborted_attempt(
    app: AppHarness,
) -> None:
    console_errors: list[str] = []
    app.page.on(
        "console",
        lambda message: (
            console_errors.append(message.text) if message.type == "error" else None
        ),
    )
    app.page.evaluate(
        """() => {
            const nativeFetch = window.fetch.bind(window);
            let firstOffer = true;
            window.fetch = (input, init = {}) => {
                if (firstOffer && String(input).includes("/api/offer")) {
                    firstOffer = false;
                    const {signal: _ignored, ...unabortableInit} = init;
                    return nativeFetch(input, unabortableInit);
                }
                return nativeFetch(input, init);
            };
        }"""
    )
    app.hang("/api/offer")

    with app.page.expect_request(
        lambda request: (
            "/api/offer" in request.url and "session=conversation-A" in request.url
        )
    ):
        app.page.evaluate(
            """() => {
                window.__staleAttemptResult = null;
                startConversation({sessionId: "conversation-A"}).then(
                    () => { window.__staleAttemptResult = "resolved"; },
                    (error) => {
                        window.__staleAttemptResult = error?.name || "unknown";
                        observeConnectionRejection(error);
                    },
                );
            }"""
        )
    app.page.wait_for_function("() => connectionAttempt?.id === 1")
    assert len(app.held.get("/api/offer", [])) == 1

    with app.page.expect_request(
        lambda request: "/api/offer" in request.url and "new_session=1" in request.url
    ):
        app.page.evaluate(
            """() => {
                startConversation({newSession: true}).catch(observeConnectionRejection);
            }"""
        )
    app.page.wait_for_function("() => connectionAttempt?.id === 2")
    assert len(app.held.get("/api/offer", [])) == 2

    waiting = app.held.pop("/api/offer")
    app.hung.discard("/api/offer")
    assert len(waiting) == 2
    stale_route, current_route = waiting
    current_route.fulfill(
        status=200,
        content_type="application/json",
        body=json.dumps({**app.api["/api/offer"], "pc_id": "current-peer"}),
    )
    app.await_connection_attempt()
    stale_route.fulfill(
        status=409,
        content_type="application/json",
        body=json.dumps({"detail": "Offer belongs to an older connection attempt"}),
    )
    app.page.wait_for_function("() => window.__staleAttemptResult !== null")

    assert app.page.evaluate("() => window.__staleAttemptResult") == "AbortError"
    assert not [
        message for message in console_errors if "connection rejection" in message
    ]
