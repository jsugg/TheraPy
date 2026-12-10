from typing import TypedDict, cast

import pytest
from playwright.sync_api import Route, expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_crisis_geo_display import dom_browser as dom_browser
from tests.utils.type_contracts import HttpTestClient
from therapy.dialogue.responder import Message, system_text
from therapy.dialogue.styles import ConversationStyle
from therapy.knowledge.context import TurnContext
from therapy.server import app as server

HEADER = "x-therapy-confirmed-crisis-country"


class PromptSnapshot(TypedDict):
    location: str | None
    status: int
    numbers: list[str]


@pytest.mark.parametrize("kind", ["timezone", "override-reset"])
def test_a_superseded_cookie_changes_neither_prompt(
    app: AppHarness, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.delenv("THERAPY_CRISIS_CONTACTS", raising=False)
    monkeypatch.delenv("THERAPY_CRISIS_RESOURCES", raising=False)
    prompts: list[str] = []

    class Recorder:
        async def respond(
            self, text: str, context: TurnContext, *, history: list[Message],
            language: str, persona: str | None = None, style: ConversationStyle = "standard",
        ) -> str:
            prompts.append(system_text(context, persona, language=language, style=style))
            return "I am here with you."

    monkeypatch.setattr(server._text_turn_service(), "responder", Recorder())  # pyright: ignore[reportPrivateUsage]
    page = app.page
    held: list[tuple[Route, int, bytes, dict[str, str]]] = []
    turns: list[dict[str, str]] = []
    armed = False

    def bridge(route: Route) -> None:
        request = route.request
        endpoint = request.url.split("/api/", 1)[1]
        headers = request.all_headers()
        incoming = {name: headers[name] for name in ("content-type", HEADER) if name in headers}
        incoming["cookie"] = headers.get("cookie", "")
        if endpoint == "turn":
            turns.append(incoming)
        result = client.request(
            request.method, f"/api/{endpoint}", content=request.post_data_buffer, headers=incoming
        )
        outgoing = {key: value for key, value in result.headers.items() if key in (
            "content-type", "set-cookie", "x-therapy-crisis-country",
        )}
        if endpoint == "timezone" and outgoing.get("x-therapy-crisis-country") == "GB":
            outgoing.pop("set-cookie", None)
        if armed and not held and (
            (kind == "timezone" and endpoint == "timezone")
            or (kind == "override-reset" and endpoint == "crisis-resources" and request.method == "PUT")
        ):
            held.append((route, result.status_code, result.content, outgoing))
        else:
            route.fulfill(status=result.status_code, body=result.content, headers=outgoing)

    for endpoint in ("timezone", "crisis-resources", "turn"):
        page.route(f"**/api/{endpoint}", bridge)
    page.expose_function("crisisResponseHeld", lambda: bool(held))  # pyright: ignore[reportUnknownMemberType]
    page.evaluate(
        """async reset => {
            window.reportCrisisTimezone = zone => fetch("/api/timezone", {
                method:"POST", headers:{"Content-Type":"application/json"},
                body:JSON.stringify({timezone:zone})
            });
            await CrisisResources.reportTimezone(() => reportCrisisTimezone("America/Manaus"));
            if (reset) await fetch("/api/crisis-resources", {
                method:"PUT", headers:{"Content-Type":"application/json"},
                body:JSON.stringify({country:"US"})
            });
            await CrisisResources.open();
        }""",
        kind == "override-reset",
    )
    initial = "US" if kind == "override-reset" else "BR"
    initial_number = "tel:988" if initial == "US" else "tel:188"
    markers = {"BR": "CVV crisis support: 188", "US": ": 988", "GB": ": 116 123"}

    def sample() -> tuple[PromptSnapshot, list[str]]:
        facts = page.evaluate(
            """async () => {
                let location;
                CrisisResources.announce({
                    readyState:"open", send: raw => { location = JSON.parse(raw).country; }
                });
                const send = CrisisResources.fetchWithConfirmedCountry ?? window.fetch.bind(window);
                const turn = await send("/api/turn", {
                    method:"POST", headers:{"Content-Type":"application/json"},
                    body:JSON.stringify({text:"Hello", language:"en"})
                });
                return {location, status:turn.status, numbers:[
                    ...document.querySelectorAll("#crisis-contacts a")
                ].map(a => a.getAttribute("href"))};
            }"""
        )
        assert facts["status"] == 200
        return cast(PromptSnapshot, facts), [code for code, marker in markers.items() if marker in prompts[-1]]

    before, text = sample()
    assert before["location"] == initial
    assert text == [initial]
    assert initial_number in before["numbers"]
    armed = True
    page.evaluate(
        """kind => {
            if (kind === "timezone") {
                void CrisisResources.reportTimezone(() => reportCrisisTimezone("America/New_York"));
            } else {
                const picker = document.querySelector("#crisis-country");
                picker.value = "";
                picker.dispatchEvent(new Event("change"));
            }
            window.newest = CrisisResources.reportTimezone(async () => {
                await new Promise(resolve => { window.releaseNewest = resolve; });
                return reportCrisisTimezone("Europe/London");
            });
        }""",
        kind,
    )
    page.wait_for_function("async () => await window.crisisResponseHeld()")
    route, status, body, headers = held[0]
    route.fulfill(status=status, body=body, headers=headers)
    page.wait_for_function("typeof window.releaseNewest === 'function'")
    waiting, waiting_text = sample()
    if kind == "timezone":
        assert "therapy_crisis_detected=US" in turns[-1]["cookie"]
    else:
        assert "therapy_crisis_override=US" in turns[0]["cookie"]
        assert "therapy_crisis_override=" not in turns[-1]["cookie"]
    assert waiting["location"] == initial
    assert waiting["numbers"] == before["numbers"]
    assert waiting_text == [initial], "superseded response changed the text prompt while voice was confirmed"
    assert [request.get(HEADER) for request in turns] == [initial, initial]

    page.evaluate("async () => { releaseNewest(); await newest; }")
    expect(page.get_by_role("link", name="116 123")).to_be_visible()
    final, final_text = sample()
    assert final["location"] == "GB"
    assert final_text == ["GB"]
    assert turns[-1][HEADER] == "GB"
    assert turns[-1]["cookie"] == turns[-2]["cookie"]


def test_fresh_retry_and_reconnect_offers_send_the_confirmed_snapshot(app: AppHarness) -> None:
    page = app.page
    received: list[str | None] = []

    def answer(route: Route) -> None:
        received.append(route.request.all_headers().get(HEADER))
        if len(received) == 1:
            route.fulfill(status=503, json={"detail": {"reason": "busy"}})
        else:
            route.fulfill(json=app.api["/api/offer"])

    page.route("**/api/offer*", answer)
    messages = page.evaluate(
        """async () => {
            const original = { channel, activeChannel, connectionAttempt };
            const ordered = [];
            const peer = {
                readyState:"open",
                send: raw => {
                    const message = JSON.parse(raw);
                    if (["crisis_country", "user_text"].includes(message.type)) {
                        ordered.push([message.type, message.country ?? null]);
                    }
                }
            };
            const negotiate = async (url, id) => {
                const attempt = {id, controller:new AbortController()};
                connectionAttempt = attempt;
                await postOfferUntilTheServerIsUp(url, {sdp:"sample", type:"offer"}, attempt, () => {});
            };
            try {
                CrisisResources.setCountry("BR");
                await negotiate("/api/offer?new_session=1", 1);
                channel = activeChannel = peer;
                CrisisResources.announce(peer);
                sendText("Before changing countries.");
                CrisisResources.setCountry("GB");
                sendText("After changing countries.");
                await negotiate("/api/offer?session=existing-conversation", 2);
                return ordered;
            } finally {
                ({channel, activeChannel, connectionAttempt} = original);
            }
        }"""
    )
    assert messages == [
        ["crisis_country", "BR"], ["user_text", None],
        ["crisis_country", "GB"], ["user_text", None],
    ]
    assert received == ["BR", "BR", "GB"], "a fresh, retry, or reconnect offer omitted its crisis snapshot"
