"""Leaving the page may only talk to the page's own server.

A request to `localhost` from a public page makes desktop Chrome ask for "Access
other apps and services on this device" when the person comes back to the tab.
"""

from typing import cast
from urllib.parse import urlsplit

import pytest

from tests.suites.dom.harness import ORIGIN, AppHarness

pytestmark = pytest.mark.dom


@pytest.fixture(params=["v62", "v61"])
def shell(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    name = cast("str", request.param)
    if name == "v61":
        monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    else:
        monkeypatch.delenv("THERAPY_DOM_CAPTURE_V61", raising=False)
    return name


@pytest.fixture
def client(shell: str, request: pytest.FixtureRequest) -> AppHarness:
    return cast("AppHarness", request.getfixturevalue("app"))


@pytest.mark.parametrize("leaving", ["another tab", "frozen", "closed"])
def test_leaving_talks_only_to_the_pages_own_server(
    shell: str, client: AppHarness, leaving: str
) -> None:
    client.start_conversation()
    client.open_channel()
    client.drive("connected")
    asked: list[str] = []
    client.page.on("request", lambda request: asked.append(request.url))

    def leave() -> None:
        client.page.evaluate(
            """leaving => {
                if (leaving === "closed") {
                    dispatchEvent(new PageTransitionEvent("pagehide"));
                    return;
                }
                if (leaving === "frozen") {
                    document.dispatchEvent(new Event("freeze"));
                    return;
                }
                Object.defineProperty(document, "hidden", {configurable: true, value: true});
                Object.defineProperty(document, "visibilityState", {configurable: true, value: "hidden"});
                document.dispatchEvent(new Event("visibilitychange"));
            }""",
            leaving,
        )

    # In v62, benign tab hide keeps the voice conversation alive (no disconnect POST),
    # while `pagehide` and `freeze` depart via `/api/voice/disconnect`.
    expects_disconnect = (leaving == "closed") or (shell == "v62" and leaving == "frozen") or (
        shell == "v61" and leaving == "another tab"
    )
    if expects_disconnect:
        with client.page.expect_request("**/api/voice/disconnect?*", timeout=8000):
            leave()
    else:
        leave()
    client.page.wait_for_timeout(500)

    own = urlsplit(ORIGIN).netloc
    assert [url for url in asked if urlsplit(url).netloc != own] == []
    if shell == "v62" and leaving == "another tab":
        assert [url for url in asked if urlsplit(url).path == "/api/voice/disconnect"] == []
