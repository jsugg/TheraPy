from time import monotonic
from typing import cast

import httpx
import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_crisis_geo_display import dom_browser as dom_browser
from tests.suites.dom.test_crisis_prompt_protocol import HEADER, PromptSnapshot
from tests.suites.integration.test_offer_api import FakeVoiceGateway
from tests.suites.integration.test_offer_api import gateway_client as gateway_client
from tests.utils.type_contracts import HttpTestClient
from therapy.dialogue.responder import Message, system_text
from therapy.dialogue.styles import ConversationStyle
from therapy.knowledge.context import TurnContext
from therapy.server import app as server
from therapy.voice.contracts import VoiceWarming

BR = "CVV crisis support: 188"
US = ": 988"


@pytest.fixture
def crisis_prompts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(server, "_prewarm_done", True)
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
    return prompts


def _forward(route: Route, client: HttpTestClient) -> httpx.Response:
    request = route.request
    headers = request.all_headers()
    return client.request(
        request.method, "/api/" + request.url.split("/api/", 1)[1],
        content=request.post_data_buffer,
        headers={name: headers[name] for name in ("content-type", "cookie", HEADER) if name in headers},
    )


def _fulfill(route: Route, response: httpx.Response) -> None:
    route.fulfill(
        status=response.status_code, body=response.content,
        headers={name: value for name, value in response.headers.items() if name in (
            "content-type", "set-cookie", "x-therapy-crisis-country", "retry-after",
        )},
    )


def _wait_for_request(page: Page, pending: list[tuple[Route, httpx.Response]]) -> None:
    deadline = monotonic() + 5
    while not pending:
        assert monotonic() < deadline, "request did not reach the browser route"
        page.wait_for_timeout(20)


def _open_on_brazil(page: Page) -> None:
    page.evaluate(
        """async () => {
            I18n.setLocale("en");
            await reportTimezone("detect", "America/Manaus");
            await CrisisResources.open();
        }"""
    )
    expect(page.get_by_role("link", name="188")).to_be_visible()


def _sample_prompts(page: Page) -> PromptSnapshot:
    return cast(PromptSnapshot, page.evaluate(
        """async () => {
            let location;
            CrisisResources.announce({
                readyState:"open", send: raw => { location = JSON.parse(raw).country; }
            });
            const turn = await CrisisResources.fetchWithConfirmedCountry("/api/turn", {
                method:"POST", headers:{"Content-Type":"application/json"},
                body:JSON.stringify({text:"Hello", language:"en"})
            });
            const previous = connectionAttempt;
            const attempt = {id:1, controller:new AbortController()};
            connectionAttempt = attempt;
            try {
                const offer = await postOffer("/api/offer?new_session=1", {sdp:"sample", type:"offer"},
                    attempt, performance.now() + 5000);
                if (!offer.response.ok) throw new Error("offer failed: " + offer.response.status);
            } finally {
                connectionAttempt = previous;
            }
            return {location, status:turn.status, numbers:[
                ...document.querySelectorAll("#crisis-contacts a")
            ].map(a => a.getAttribute("href"))};
        }"""
    ))


def test_failed_timezone_report_publishes_acknowledged_save_before_get(
    app: AppHarness, gateway_client: tuple[HttpTestClient, FakeVoiceGateway], crisis_prompts: list[str],
) -> None:
    client, gateway = gateway_client
    page = app.page
    puts: list[tuple[Route, httpx.Response]] = []
    reads: list[tuple[Route, httpx.Response]] = []
    armed = False

    def bridge(route: Route) -> None:
        if armed and route.request.url.endswith("/api/timezone"):
            route.abort()
            return
        response = _forward(route, client)
        if armed and route.request.url.endswith("/api/crisis-resources"):
            (puts if route.request.method == "PUT" else reads).append((route, response))
            return
        _fulfill(route, response)

    for endpoint in ("crisis-resources", "timezone", "turn", "offer*"):
        page.route(f"**/api/{endpoint}", bridge)
    _open_on_brazil(page)
    armed = True
    page.locator("#crisis-country").select_option("US")
    _wait_for_request(page, puts)
    page.evaluate(
        """() => { window.failedReport = reportTimezone("detect", "America/New_York"); }"""
    )
    assert puts[0][1].status_code == 200
    _fulfill(*puts[0])
    page.evaluate("async () => await failedReport")
    _wait_for_request(page, reads)
    try:
        sample = _sample_prompts(page)
        assert sample["status"] == 200
        assert (sample["location"], gateway.calls[-1][1].crisis_country) == ("US", "US"), (
            "the prompts waited on GET after the country save was acknowledged"
        )
        assert "tel:988" in sample["numbers"]
        assert US in crisis_prompts[-1]
        assert BR not in crisis_prompts[-1]
    finally:
        _fulfill(*reads[0])
    expect(page.get_by_role("link", name="988")).to_be_visible()


def test_503_country_save_publishes_safe_contacts_and_shows_save_error(
    app: AppHarness, gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
    crisis_prompts: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, gateway = gateway_client
    page = app.page
    saves: list[httpx.Response] = []

    def bridge(route: Route) -> None:
        response = _forward(route, client)
        if route.request.method == "PUT":
            saves.append(response)
        _fulfill(route, response)

    for endpoint in ("crisis-resources", "timezone", "turn", "offer*"):
        page.route(f"**/api/{endpoint}", bridge)
    _open_on_brazil(page)
    monkeypatch.setenv("THERAPY_CRISIS_CONTACTS", "[invalid")
    page.locator("#crisis-country").select_option("US")
    expect(page.locator("#crisis-country")).to_be_enabled()

    assert len(saves) == 1
    assert saves[0].status_code == 503
    assert "therapy_crisis_override=US" in saves[0].headers["set-cookie"]
    sample = _sample_prompts(page)
    assert sample["status"] == 200
    assert (sample["location"], gateway.calls[-1][1].crisis_country) == ("US", "US")
    assert "tel:988" in sample["numbers"]
    assert US in crisis_prompts[-1]
    assert BR not in crisis_prompts[-1]
    assert page.locator("#crisis-country-status").inner_text() == "Could not save the country."


def test_shell_without_crisis_helper_sends_unknown_on_offers_and_http_turn(
    app: AppHarness, gateway_client: tuple[HttpTestClient, FakeVoiceGateway], crisis_prompts: list[str],
) -> None:
    client, gateway = gateway_client
    page = app.page
    offers: list[str | None] = []
    turns: list[str | None] = []
    gateway.error = VoiceWarming("warming")

    def bridge(route: Route) -> None:
        headers = route.request.all_headers()
        assert "therapy_crisis_detected=BR" in headers["cookie"]
        if "/api/offer" in route.request.url:
            offers.append(headers.get(HEADER))
        else:
            turns.append(headers.get(HEADER))
        response = _forward(route, client)
        gateway.error = None
        _fulfill(route, response)

    page.context.add_cookies([{"name": "therapy_crisis_detected", "value": "BR", "url": "http://localhost/"}])
    page.route("**/ui/crisis-resources.js", lambda route: route.abort())
    for endpoint in ("turn", "offer*"):
        page.route(f"**/api/{endpoint}", bridge)
    page.reload()
    wait_for_client(page)
    assert page.evaluate("typeof window.CrisisResources") == "undefined"
    page.evaluate(
        """async () => {
            const previous = connectionAttempt;
            try {
                for (const [id, url] of [
                    [1, "/api/offer?new_session=1"],
                    [2, "/api/offer?session=11111111-1111-4111-8111-111111111111"]
                ]) {
                    const attempt = {id, controller:new AbortController()};
                    connectionAttempt = attempt;
                    await postOfferUntilTheServerIsUp(url, {sdp:"sample", type:"offer"}, attempt, () => {});
                }
                await api("/api/turn", {
                    method:"POST", headers:{"Content-Type":"application/json"},
                    body:JSON.stringify({text:"Hello", language:"en"})
                });
            } finally {
                connectionAttempt = previous;
            }
        }"""
    )
    assert (offers, turns) == (["unknown"] * 3, ["unknown"]), "the shell omitted a crisis header without its helper"
    assert [call[1].crisis_country for call in gateway.calls] == [None, None, None]
    assert "your local emergency number" in crisis_prompts[-1].lower()
    assert BR not in crisis_prompts[-1]


@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        pytest.param("text/html", "<html>Upstream fallback</html>", id="html"),
        pytest.param("application/json", '{"crisis":{"country":"GB"}}', id="invalid-snapshot"),
    ],
)
def test_invalid_timezone_response_recovers_acknowledged_save_before_get(
    app: AppHarness, gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
    crisis_prompts: list[str], content_type: str, body: str,
) -> None:
    client, gateway = gateway_client
    page = app.page
    puts: list[tuple[Route, httpx.Response]] = []
    reads: list[tuple[Route, httpx.Response]] = []
    armed = False

    def bridge(route: Route) -> None:
        if armed and route.request.url.endswith("/api/timezone"):
            route.fulfill(status=200, content_type=content_type, body=body)
            return
        response = _forward(route, client)
        if armed and route.request.url.endswith("/api/crisis-resources"):
            (puts if route.request.method == "PUT" else reads).append((route, response))
            return
        _fulfill(route, response)

    for endpoint in ("crisis-resources", "timezone", "turn", "offer*"):
        page.route(f"**/api/{endpoint}", bridge)
    _open_on_brazil(page)
    armed = True
    page.locator("#crisis-country").select_option("US")
    _wait_for_request(page, puts)
    page.evaluate(
        """() => { window.invalidReport = reportTimezone("detect", "Europe/London"); }"""
    )
    assert puts[0][1].status_code == 200
    assert puts[0][1].json()["location"] == "US"
    _fulfill(*puts[0])
    page.evaluate("async () => await invalidReport")
    _wait_for_request(page, reads)
    try:
        sample = _sample_prompts(page)
        assert sample["status"] == 200
        assert (sample["location"], gateway.calls[-1][1].crisis_country) == ("US", "US"), (
            "an invalid timezone response left the acknowledged country waiting on GET"
        )
        assert sample["numbers"] == ["tel:988", "tel:911"]
        assert US in crisis_prompts[-1]
        assert BR not in crisis_prompts[-1]
    finally:
        _fulfill(*reads[0])
    expect(page.get_by_role("link", name="988")).to_be_visible()


def test_crisis_menu_opens_inline_guidance_offline_and_recovers_after_navigation(
    app: AppHarness, gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    client, _ = gateway_client
    page = app.page
    contacts_requests: list[str] = []

    def contacts(route: Route) -> None:
        contacts_requests.append(route.request.method)
        _fulfill(route, _forward(route, client))

    def open_from_menu() -> None:
        page.locator("#more").click()
        page.locator('.sheet.show button[data-id="crisis"]').click(timeout=3000)

    page.context.add_cookies([{"name": "therapy_crisis_override", "value": "BR", "url": "http://localhost/"}])
    module = "**/ui/crisis-resources.js"
    page.route(module, lambda route: route.abort())
    page.route("**/api/crisis-resources", contacts)
    page.reload()
    wait_for_client(page)
    assert page.evaluate("typeof window.CrisisResources") == "undefined"

    dialog = page.locator("#crisis-resources")
    page.context.set_offline(True)
    try:
        for locale, emergency in (
            ("en", "For immediate danger, call your local emergency number."),
            ("es", "En caso de peligro inmediato, llama al número de emergencias local."),
            ("pt", "Em caso de perigo imediato, ligue para o número de emergência local."),
        ):
            page.evaluate("locale => I18n.setLocale(locale)", locale)
            open_from_menu()
            assert dialog.evaluate("(el) => el.open"), "the crisis menu left the offline guidance closed"
            expect(dialog.locator("#crisis-local-emergency")).to_have_text(emergency)
            expect(dialog.locator("#crisis-local-emergency")).to_be_visible()
            expect(dialog.get_by_role("link", name="Find a Helpline")).to_have_attribute(
                "href", "https://findahelpline.com/",
            )
            expect(dialog.locator('a[href^="tel:"]')).to_have_count(0)
            expect(dialog.locator("#crisis-country")).to_be_hidden()
            dialog.locator(".dialog-close").click()
        assert contacts_requests == []
    finally:
        page.context.set_offline(False)

    page.unroute(module)
    page.reload()
    wait_for_client(page)
    assert page.evaluate("typeof window.CrisisResources") == "object"
    open_from_menu()
    expect(dialog.get_by_role("link", name="188")).to_be_visible()
    expect(dialog.get_by_role("combobox")).to_be_enabled()
    assert contacts_requests == ["GET"]


def open_crisis_from_menu(page: Page) -> None:
    page.locator("#more").click()
    page.locator('.sheet.show button[data-id="crisis"]').click(timeout=3000)


def expect_inline_crisis_guidance(page: Page) -> None:
    dialog = page.locator("#crisis-resources")
    assert dialog.evaluate("(el) => el.open"), "the inline crisis dialog did not open"
    expect(dialog.locator("#crisis-local-emergency")).to_be_visible()
    expect(dialog.get_by_role("link", name="Find a Helpline")).to_have_attribute(
        "href", "https://findahelpline.com/",
    )
    expect(dialog.locator('a[href^="tel:"]')).to_have_count(0)


def test_crisis_menu_opens_while_helper_request_is_pending(app: AppHarness) -> None:
    page = app.page
    pending: list[Route] = []
    page.route("**/ui/crisis-resources.js", lambda route: pending.append(route))
    page.reload(wait_until="commit")
    try:
        page.locator("#more").wait_for(state="visible", timeout=4000)
        deadline = monotonic() + 4
        while not (pending and page.evaluate("typeof startConversation === 'function'")):
            assert monotonic() < deadline, "the crisis helper held up the More menu"
            page.wait_for_timeout(20)
        open_crisis_from_menu(page)
        expect_inline_crisis_guidance(page)
        assert len(pending) == 1
        assert page.evaluate("typeof window.CrisisResources") == "undefined"
    finally:
        for route in pending:
            route.abort()


@pytest.mark.parametrize(
    "open_body",
    [
        pytest.param("throw Error('partial crisis helper');", id="throws"),
        pytest.param("return new Promise(() => {});", id="never-opens"),
    ],
)
def test_crisis_menu_uses_inline_dialog_when_helper_cannot_open_it(
    app: AppHarness, open_body: str,
) -> None:
    page = app.page
    page.route("**/ui/crisis-resources.js", lambda route: route.fulfill(
        content_type="text/javascript", body=f"window.CrisisResources = {{open() {{{open_body}}}}};",
    ))
    page.reload()
    wait_for_client(page)
    assert page.evaluate("typeof window.CrisisResources.open") == "function"
    open_crisis_from_menu(page)
    expect_inline_crisis_guidance(page)
    expect(page.locator("#crisis-country")).to_be_hidden()


def test_inline_crisis_guidance_hides_country_fields_from_stale_index(app: AppHarness) -> None:
    page = app.page
    page.route("**/ui/crisis-resources.js", lambda route: route.abort())
    page.reload()
    wait_for_client(page)
    page.evaluate(
        """() => {
            const settings = document.querySelector("#crisis-country-settings");
            settings.replaceWith(...settings.childNodes);
            document.querySelector("#crisis-country-status").textContent = "Stale country status";
        }"""
    )
    open_crisis_from_menu(page)
    expect_inline_crisis_guidance(page)
    for selector in ("#crisis-country", '[for="crisis-country"]', "#crisis-country-status"):
        assert page.locator(selector).is_hidden(), f"stale crisis control remained visible: {selector}"


@pytest.mark.parametrize("location", ["ZZ", "CH"])
def test_timezone_snapshot_never_dials_an_uncovered_location(
    app: AppHarness, gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
    crisis_prompts: list[str], location: str,
) -> None:
    client, gateway = gateway_client
    page = app.page
    reads: list[tuple[Route, httpx.Response]] = []
    armed = False

    def bridge(route: Route) -> None:
        response = _forward(route, client)
        if armed and route.request.url.endswith("/api/timezone"):
            result = response.json()
            snapshot = result["crisis"]
            assert snapshot["location"] == "CH"
            assert snapshot["contacts"] == []
            snapshot.update(
                location=location, country=location,
                contacts=[{"label": "Probe number", "value": "00000"}],
            )
            route.fulfill(status=200, json=result)
        elif armed and route.request.url.endswith("/api/crisis-resources"):
            reads.append((route, response))
        else:
            _fulfill(route, response)

    for endpoint in ("crisis-resources", "timezone", "turn", "offer*"):
        page.route(f"**/api/{endpoint}", bridge)
    _open_on_brazil(page)
    page.evaluate("reportTimezone('detect', 'America/New_York')")
    expect(page.locator('#crisis-contacts a[href="tel:988"]')).to_be_visible()
    armed = True
    page.evaluate("reportTimezone('detect', 'Europe/Zurich')")
    try:
        sample = _sample_prompts(page)
        assert "tel:00000" not in sample["numbers"], f"the dialog offered a dial link for {location}"
        if location == "ZZ":
            assert sample["numbers"] == ["tel:988", "tel:911"]
            assert (sample["location"], gateway.calls[-1][1].crisis_country) == ("US", "US")
            assert US in crisis_prompts[-1]
            _wait_for_request(page, reads)
        else:
            assert sample["location"] == gateway.calls[-1][1].crisis_country == "CH"
            assert sample["numbers"] == []
            assert "your local emergency number" in crisis_prompts[-1].lower()
            expect_inline_crisis_guidance(page)
            assert reads == []
    finally:
        for request in reads:
            _fulfill(*request)


def test_uncovered_location_keeps_deployment_contacts_as_text(app: AppHarness) -> None:
    page = app.page
    page.route("**/api/crisis-resources", lambda route: route.fulfill(json={
        "country": "CH", "location": "CH", "countries": ["CH"], "directory": None,
        "contacts": [{"label": "Deployment support", "value": "12345"}],
        "resources": "Deployment support: 12345", "editing": "environment-only",
    }))
    open_crisis_from_menu(page)
    expect(page.locator("#crisis-contacts")).to_have_text("Deployment support · 12345")
    expect(page.locator('#crisis-contacts a[href^="tel:"]')).to_have_count(0)


def test_late_helper_open_rejection_preserves_newer_open(
    app: AppHarness, gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    client, _ = gateway_client
    page = app.page
    module = "**/ui/crisis-resources.js"
    page.context.add_cookies([{"name": "therapy_crisis_override", "value": "BR", "url": "http://localhost/"}])
    page.route("**/api/crisis-resources", lambda route: _fulfill(route, _forward(route, client)))
    page.route(module, lambda route: route.fulfill(
        content_type="text/javascript", body="""window.CrisisResources = {open() {
          return new Promise((_, reject) => { window.rejectOldCrisisOpen = reject; });
        }};""",
    ))
    page.reload()
    wait_for_client(page)
    page.wait_for_function("typeof window.CrisisResources?.open === 'function'")
    open_crisis_from_menu(page)
    expect_inline_crisis_guidance(page)
    page.keyboard.press("Escape")
    expect(page.locator("#crisis-resources")).to_be_hidden()

    page.unroute(module)
    page.add_script_tag(url="/ui/crisis-resources.js")
    open_crisis_from_menu(page)
    expect(page.get_by_role("link", name="188")).to_be_visible()
    page.evaluate("""async () => {
      rejectOldCrisisOpen(Error('old open rejected'));
      await new Promise(resolve => setTimeout(resolve, 0));
    }""")
    assert page.get_by_role("link", name="188").is_visible(), "an old open rejection cleared the newer contacts"
    assert page.locator("#crisis-country").is_visible()


@pytest.mark.parametrize(
    ("zone", "bad_number"),
    [pytest.param("America/Iqaluit", "911", id="Nunavut"), pytest.param("Europe/London", "988", id="Britain")],
)
def test_out_of_catalog_number_keeps_acknowledgment_before_get(
    app: AppHarness, gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
    crisis_prompts: list[str], zone: str, bad_number: str,
) -> None:
    client, gateway = gateway_client
    page = app.page
    reads: list[tuple[Route, httpx.Response]] = []
    armed = False

    def bridge(route: Route) -> None:
        response = _forward(route, client)
        if armed and route.request.url.endswith("/api/timezone"):
            result = response.json()
            snapshot = result["crisis"]
            assert snapshot["location"] in {"CA-NU", "GB"}
            assert bad_number not in [contact["value"] for contact in snapshot["contacts"]]
            snapshot["contacts"].append({"label": "Out-of-scope number", "value": bad_number})
            route.fulfill(status=200, json=result)
        elif armed and route.request.url.endswith("/api/crisis-resources"):
            reads.append((route, response))
        else:
            _fulfill(route, response)

    for endpoint in ("crisis-resources", "timezone", "turn", "offer*"):
        page.route(f"**/api/{endpoint}", bridge)
    _open_on_brazil(page)
    armed = True
    page.evaluate("zone => reportTimezone('detect', zone)", zone)
    try:
        sample = _sample_prompts(page)
        assert f"tel:{bad_number}" not in sample["numbers"], "an out-of-catalog number became dialable"
        assert sample["numbers"] == ["tel:188", "tel:192"]
        assert (sample["location"], gateway.calls[-1][1].crisis_country) == ("BR", "BR")
        assert BR in crisis_prompts[-1]
        _wait_for_request(page, reads)
    finally:
        for request in reads:
            _fulfill(*request)


def test_configured_nunavut_contacts_only_link_the_vetted_number(app: AppHarness) -> None:
    page = app.page
    page.route("**/api/crisis-resources", lambda route: route.fulfill(json={
        "country": "CA", "location": "CA-NU", "countries": ["CA"], "directory": None,
        "contacts": [{"label": "Crisis line", "value": "988"}, {"label": "Deployment support", "value": "911"}],
        "resources": "Crisis line: 988; Deployment support: 911", "editing": "environment-only",
    }))
    open_crisis_from_menu(page)
    expect(page.get_by_role("link", name="988")).to_be_visible()
    expect(page.locator("#crisis-contacts")).to_contain_text("Deployment support · 911")
    assert page.locator('a[href="tel:911"]').count() == 0, "configured 911 became dialable in Nunavut"


def test_inline_crisis_dialog_wraps_tab_and_returns_focus_on_escape(app: AppHarness) -> None:
    page = app.page
    page.route("**/ui/crisis-resources.js", lambda route: route.abort())
    page.reload()
    wait_for_client(page)
    open_crisis_from_menu(page)
    expect_inline_crisis_guidance(page)
    dialog = page.locator("#crisis-resources")
    back = dialog.locator("[data-more-back]")
    close = dialog.locator(".dialog-close")
    directory = dialog.get_by_role("link", name="Find a Helpline")
    expect(close).to_be_focused()
    directory.focus()
    page.keyboard.press("Tab")
    forward = back.evaluate("(el) => el === document.activeElement")
    back.focus()
    page.keyboard.press("Shift+Tab")
    backward = directory.evaluate("(el) => el === document.activeElement")
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()
    expect(page.locator("#more")).to_be_focused()
    assert (forward, backward) == (True, True), "Tab or Shift+Tab left the inline crisis focus cycle"


@pytest.mark.parametrize("settlement", ["snapshot", "failure", "same-task-reopen"])
def test_closed_dialog_never_applies_its_open_read(app: AppHarness, settlement: str) -> None:
    page = app.page
    page.evaluate("""() => {
        const fetch = window.fetch.bind(window);
        window.openReads = [];
        window.fetch = (path, options) => {
            if (path !== "/api/crisis-resources") return fetch(path, options);
            return new Promise((resolve, reject) => openReads.push({resolve, reject}));
        };
        window.openReadState = () => {
            let location = null;
            CrisisResources.announce({
                readyState: "open", send: raw => { location = JSON.parse(raw).country; }
            });
            return {
                location,
                contacts: document.querySelector("#crisis-contacts").innerHTML,
                fallbackHidden: document.querySelector("#crisis-fallback").hidden,
                status: document.querySelector("#crisis-country-status").textContent,
            };
        };
    }""")
    open_crisis_from_menu(page)
    page.wait_for_function("openReads.length === 1")
    dialog = page.locator("#crisis-resources")
    before = page.evaluate("openReadState()")
    if settlement != "same-task-reopen":
        page.keyboard.press("Escape")
        expect(dialog).to_be_hidden()
    after = page.evaluate("""async settlement => {
        if (settlement === "same-task-reopen") {
            const dialog = document.querySelector("#crisis-resources");
            dialog.close();
            dialog.showModal();
        }
        if (settlement === "failure") {
            openReads[0].reject(new TypeError("held read failed"));
        } else {
            openReads[0].resolve(new Response(JSON.stringify({
                location: "US", country: "US", countries: ["BR", "US"], directory: null,
                contacts: [{label: "Crisis line", value: "988"}, {label: "Emergency", value: "911"}],
                resources: "Crisis line: 988; Emergency: 911"
            })));
        }
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        return openReadState();
    }""", settlement)
    assert after == before, "a completed read changed guidance after its dialog lifetime ended"


@pytest.mark.parametrize(
    "number",
    [
        pytest.param(" 116-123 ", id="spaces-and-dash"),
        pytest.param("\t116-123\t", id="tabs-and-dash"),
        pytest.param("+116123", id="significant-plus"),
    ],
)
def test_vetted_number_formatting_uses_the_catalog_link(
    app: AppHarness, gateway_client: tuple[HttpTestClient, FakeVoiceGateway], number: str,
) -> None:
    client, _ = gateway_client
    page = app.page
    reads: list[tuple[Route, httpx.Response]] = []
    armed = False

    def bridge(route: Route) -> None:
        response = _forward(route, client)
        if armed and route.request.url.endswith("/api/timezone"):
            result = response.json()
            snapshot = result["crisis"]
            assert snapshot["location"] == "GB"
            snapshot["contacts"] = [{"label": "Samaritans", "value": number}]
            route.fulfill(status=200, json=result)
        elif armed:
            reads.append((route, response))
        else:
            _fulfill(route, response)

    for endpoint in ("crisis-resources", "timezone"):
        page.route(f"**/api/{endpoint}", bridge)
    _open_on_brazil(page)
    armed = True
    page.evaluate("reportTimezone('detect', 'Europe/London')")
    state = page.evaluate("""() => {
        let location;
        CrisisResources.announce({readyState:"open", send:raw => {location=JSON.parse(raw).country;}});
        return [location, [...document.querySelectorAll("#crisis-contacts a")].map(a => a.getAttribute("href"))];
    }""")
    try:
        if number.startswith("+"):
            _wait_for_request(page, reads)
            assert state == ["BR", ["tel:188", "tel:192"]]
        else:
            assert state == ["GB", ["tel:116123"]], "a formatting variant lost its vetted dial link"
            assert reads == []
    finally:
        for request in reads:
            _fulfill(*request)


def test_inline_crisis_dialog_without_controls_keeps_keyboard_focus(app: AppHarness) -> None:
    page = app.page
    page.route("**/ui/crisis-resources.js", lambda route: route.abort())
    page.reload()
    wait_for_client(page)
    dialog = page.locator("#crisis-resources")
    dialog.locator(".dialog-close").evaluate("button => { button.disabled = true; }")
    dialog.locator("#crisis-fallback a").evaluate("link => link.removeAttribute('href')")
    open_crisis_from_menu(page)
    dialog.locator("[data-more-back]").evaluate("button => { button.disabled = true; }")
    observed: list[bool] = []
    for key in ("Tab", "Shift+Tab"):
        page.keyboard.press(key)
        observed.append(dialog.evaluate("(el) => el === document.activeElement"))
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()
    expect(page.locator("#more")).to_be_focused()
    assert observed == [True, True], "Tab or Shift+Tab left the crisis dialog without controls"


def test_configured_international_contact_preserves_the_plus(app: AppHarness) -> None:
    page = app.page
    page.route("**/api/crisis-resources", lambda route: route.fulfill(json={
        "country": "GB", "location": "GB", "countries": ["GB"], "directory": None,
        "contacts": [{"label": "Deployment support", "value": "+44 555-0100"}],
        "resources": "Deployment support: +44 555-0100", "editing": "environment-only",
    }))
    open_crisis_from_menu(page)
    expect(page.get_by_role("link", name="+44 555-0100")).to_have_attribute(
        "href", "tel:+445550100",
    )


def test_replacing_a_focused_crisis_contact_repairs_focus(app: AppHarness, client: HttpTestClient) -> None:
    page = app.page
    for endpoint in ("crisis-resources", "timezone"):
        page.route(f"**/api/{endpoint}", lambda route: _fulfill(route, _forward(route, client)))
    page.evaluate("async () => { await reportTimezone('detect', 'America/Manaus'); }")
    open_crisis_from_menu(page)
    original = page.locator('#crisis-contacts a[href="tel:188"]')
    expect(original).to_be_visible()
    original.focus()
    expect(original).to_be_focused()

    page.evaluate("async () => { await reportTimezone('detect', 'Europe/London'); }")
    expect(page.locator('#crisis-contacts a[href="tel:116123"]')).to_be_visible()
    dialog = page.locator("#crisis-resources")
    assert dialog.evaluate("(el) => el === document.activeElement"), "replacing the focused contact lost dialog focus"
    page.keyboard.press("Escape")
    expect(page.locator("#more")).to_be_focused()


def _open_inline_without_helper(app: AppHarness) -> Page:
    page = app.page
    page.route("**/ui/crisis-resources.js", lambda route: route.abort())
    page.reload()
    wait_for_client(page)
    open_crisis_from_menu(page)
    expect_inline_crisis_guidance(page)
    return page


def test_disabling_the_last_crisis_control_repairs_focus_before_a_keypress(app: AppHarness) -> None:
    page = _open_inline_without_helper(app)
    dialog = page.locator("#crisis-resources")
    dialog.locator("[data-more-back]").evaluate("button => { button.disabled = true; }")
    dialog.locator("#crisis-fallback a").evaluate("link => link.removeAttribute('href')")
    close = dialog.locator(".dialog-close")
    close.focus()
    expect(close).to_be_focused()
    close.evaluate("""async button => {
        button.disabled = true;
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    }""")
    assert dialog.evaluate("(el) => el === document.activeElement"), "disabling the last control lost dialog focus"
    page.keyboard.press("Escape")
    expect(page.locator("#more")).to_be_focused()


def test_reverse_tab_reaches_the_sole_crisis_control_added_to_the_dialog(app: AppHarness) -> None:
    page = _open_inline_without_helper(app)
    dialog = page.locator("#crisis-resources")
    directory = dialog.locator("#crisis-fallback a")
    directory.evaluate("link => link.removeAttribute('href')")
    dialog.locator("[data-more-back]").evaluate("button => { button.disabled = true; }")
    dialog.locator(".dialog-close").evaluate("button => { button.disabled = true; }")
    page.keyboard.press("Tab")
    expect(dialog).to_be_focused()

    directory.evaluate("link => { link.href = '#directory'; }")
    page.keyboard.press("Shift+Tab")
    assert directory.evaluate("(el) => el === document.activeElement"), "reverse Tab missed the added sole control"
    page.keyboard.press("Escape")
    expect(page.locator("#more")).to_be_focused()


def test_crisis_focus_order_tracks_controls_added_and_removed_between_keys(app: AppHarness) -> None:
    page = _open_inline_without_helper(app)
    dialog = page.locator("#crisis-resources")
    back = dialog.locator("[data-more-back]")
    close = dialog.locator(".dialog-close")
    directory = dialog.locator("#crisis-fallback a").first
    expect(close).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(back).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(directory).to_be_focused()

    directory.evaluate("""link => link.insertAdjacentHTML(
        'afterend', '<a id="added-directory" href="#local-directory">Local directory</a>'
    )""")
    expect(directory).to_be_focused()
    added = page.locator("#added-directory")
    page.keyboard.press("Tab")
    expect(added).to_be_focused()
    added.evaluate("""async link => {
        link.remove();
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    }""")
    assert dialog.evaluate("(el) => el === document.activeElement"), "removing the focused control lost dialog focus"
    page.keyboard.press("Shift+Tab")
    expect(directory).to_be_focused()
    directory.evaluate("link => link.removeAttribute('href')")
    expect(dialog).to_be_focused()
    page.keyboard.press("Tab")
    expect(back).to_be_focused()
    page.keyboard.press("Tab")
    expect(close).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator("#more")).to_be_focused()
