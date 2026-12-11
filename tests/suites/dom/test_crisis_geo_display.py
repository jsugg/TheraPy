import json
from collections.abc import Generator
from os import getenv
from typing import Any, cast
from unittest.mock import patch
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, BrowserContext, Route, expect, sync_playwright

from tests.suites.dom.harness import AppHarness


@pytest.fixture(scope="module")
def dom_browser(request: pytest.FixtureRequest) -> Generator[Browser]:
    if getenv("THERAPY_CRISIS_TEST_BROWSER") != "firefox":
        yield cast(Browser, request.getfixturevalue("dom_browser"))
        return

    with sync_playwright() as playwright:
        browser = playwright.firefox.launch()
        original_new_context = browser.new_context

        def new_context(**options: Any) -> BrowserContext:
            options.pop("permissions", None)
            return original_new_context(**options)

        try:
            with patch.object(browser, "new_context", side_effect=new_context):
                yield browser
        finally:
            browser.close()


@pytest.mark.parametrize("width", [320, 414, 1280])
def test_crisis_contacts_and_override_are_visible(app: AppHarness, width: int) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 720})
    page.evaluate("window.I18n.setLocale('en')")

    override: str | None = None

    def respond(route: Route) -> None:
        nonlocal override
        if route.request.method == "PUT":
            override = json.loads(route.request.post_data or "{}")["country"]
        route.fulfill(
            json={
                "country": override or "BR",
                "country_override": override,
                "countries": ["BR", "CH"],
                "contacts": (
                    []
                    if override == "CH"
                    else [
                        {"label": "CVV", "value": "188"},
                        {"label": "SAMU", "value": "192"},
                    ]
                ),
                "resources": "your local emergency number",
                "directory": "https://findahelpline.com/" if override == "CH" else None,
            }
        )

    page.route("**/api/crisis-resources", respond)
    page.locator("#more").click()
    page.locator('.sheet.show button[data-id="crisis"]').click(timeout=3000)
    dialog = page.get_by_role("dialog", name="Crisis resources")
    expect(dialog).to_be_visible()
    expect(dialog.get_by_role("link", name="188")).to_have_attribute("href", "tel:188")
    expect(dialog.get_by_role("link", name="192")).to_have_attribute("href", "tel:192")
    expect(dialog).not_to_contain_text("190")
    assert dialog.evaluate("(el) => el.scrollWidth <= el.clientWidth")

    selector = dialog.get_by_role("combobox")
    selector.select_option("CH")
    expect(dialog.get_by_role("link", name="Find a Helpline")).to_be_visible()
    expect(dialog).to_contain_text("your local emergency number")
    assert dialog.locator('a[href^="tel:"]').count() == 0
    link = dialog.get_by_role("link", name="Find a Helpline")
    assert urlsplit(link.get_attribute("href") or "").hostname == "findahelpline.com"
    expect(link).to_have_attribute("rel", "noreferrer")

    selector.select_option("")
    expect(dialog.get_by_role("link", name="188")).to_be_visible()


def test_crisis_directory_is_visible_when_the_server_cannot_answer(
    app: AppHarness,
) -> None:
    page = app.page
    page.evaluate("window.I18n.setLocale('en')")
    page.route("**/api/crisis-resources", lambda route: route.abort())
    page.locator("#more").click()
    page.locator('.sheet.show button[data-id="crisis"]').click(timeout=3000)
    dialog = page.get_by_role("dialog", name="Crisis resources")
    expect(dialog.get_by_role("status")).to_have_text(
        "Country settings are unavailable."
    )
    expect(dialog).to_contain_text("your local emergency number")
    expect(dialog.get_by_role("link", name="Find a Helpline")).to_have_attribute(
        "href", "https://findahelpline.com/"
    )
    assert dialog.locator('a[href^="tel:"]').count() == 0


def _country_contacts(country: str) -> dict[str, object]:
    numbers = {"BR": ["188", "192"], "US": ["988", "911"]}[country]
    return {
        "country": country,
        "detected_country": country,
        "country_override": None,
        "countries": ["BR", "US"],
        "contacts": [{"label": "Help", "value": number} for number in numbers],
        "resources": "Call for help",
        "directory": None,
    }


@pytest.mark.parametrize("delay_first_get", [False, True], ids=["open-dialog", "delayed-get"])
def test_focus_country_change_synchronizes_the_open_dialog(
    app: AppHarness, delay_first_get: bool,
) -> None:
    page = app.page
    page.evaluate(
        """() => {
            window.I18n.setLocale("en");
            window.crisisCountries = [];
            window.crisisReads = [];
            const originalFetch = window.fetch.bind(window);
            window.fetch = async (input, options) => {
                const response = await originalFetch(input, options);
                if (input === "/api/crisis-resources") {
                    const originalJson = response.json.bind(response);
                    response.json = async () => {
                        const data = await originalJson();
                        setTimeout(() => window.crisisReads.push(data.country), 0);
                        return data;
                    };
                }
                return response;
            };
            document.addEventListener("therapy:crisis-country", () => {
                window.CrisisResources.announce({
                    readyState: "open",
                    send: body => window.crisisCountries.push(JSON.parse(body).country)
                });
            });
        }"""
    )
    current = "BR"
    pending: list[Route] = []

    def contacts(route: Route) -> None:
        if delay_first_get and not pending:
            pending.append(route)
            return
        route.fulfill(json=_country_contacts(current))

    page.route("**/api/crisis-resources", contacts)
    page.route("**/api/timezone", lambda route: route.fulfill(
        json={}, headers={"X-Therapy-Crisis-Country": current}
    ))
    page.locator("#more").click()
    with page.expect_request("**/api/crisis-resources"):
        page.locator('.sheet.show button[data-id="crisis"]').click()
    dialog = page.get_by_role("dialog", name="Crisis resources")
    if not delay_first_get:
        expect(dialog.get_by_role("link", name="188")).to_be_visible()

    current = "US"
    with page.expect_request("**/api/crisis-resources") as fallback:
        page.evaluate("window.dispatchEvent(new Event('focus'))")
    assert fallback.value.method == "GET"
    page.wait_for_function("window.crisisCountries.at(-1) === 'US'")
    if delay_first_get:
        assert len(pending) == 1
        pending[0].fulfill(json=_country_contacts("BR"))
        page.wait_for_function("window.crisisReads.includes('BR')")
    expect(dialog.get_by_role("link", name="911")).to_be_visible(timeout=4000)
    expect(dialog.get_by_role("link", name="188")).to_have_count(0)
    assert page.evaluate("window.crisisCountries.at(-1)") == "US"


def test_focus_waits_for_a_country_override_to_finish(app: AppHarness) -> None:
    page = app.page
    page.evaluate("window.I18n.setLocale('en')")
    current = "BR"
    pending: list[Route] = []

    def contacts(route: Route) -> None:
        if route.request.method == "PUT":
            pending.append(route)
        else:
            route.fulfill(json=_country_contacts(current))

    page.route("**/api/crisis-resources", contacts)
    page.route("**/api/timezone", lambda route: route.fulfill(
        json={}, headers={"X-Therapy-Crisis-Country": current}
    ))
    page.locator("#more").click()
    page.locator('.sheet.show button[data-id="crisis"]').click()
    dialog = page.get_by_role("dialog", name="Crisis resources")
    expect(dialog.get_by_role("link", name="188")).to_be_visible()
    with page.expect_request("**/api/crisis-resources"):
        dialog.get_by_role("combobox").select_option("US")
    assert page.evaluate(
        """() => {
            const originalFetch = window.fetch.bind(window);
            window.crisisDetections = 0;
            window.fetch = (input, options) => {
                if (input === "/api/timezone") window.crisisDetections++;
                return originalFetch(input, options);
            };
            window.dispatchEvent(new Event("focus"));
            return window.crisisDetections;
        }"""
    ) == 0

    assert len(pending) == 1
    current = "US"
    with page.expect_request("**/api/crisis-resources") as fallback:
        pending.pop().fulfill(json=_country_contacts(current))
    assert fallback.value.method == "GET"
    page.wait_for_function("window.crisisDetections === 1")
    expect(dialog.get_by_role("link", name="911")).to_be_visible()
    expect(dialog.get_by_role("link", name="188")).to_have_count(0)


def test_nunavut_shows_emergency_guidance_with_the_crisis_line(app: AppHarness) -> None:
    page = app.page
    page.evaluate("window.I18n.setLocale('en')")
    page.route("**/api/crisis-resources", lambda route: route.fulfill(json={
        "country": "CA",
        "location": "CA-NU",
        "detected_country": "CA",
        "countries": ["CA"],
        "contacts": [{"label": "Canada crisis line", "value": "988"}],
        "directory": "https://findahelpline.com/",
        "emergency_guidance": "Emergency numbers differ by community. Call your local emergency number.",
    }))
    page.locator("#more").click()
    page.locator('.sheet.show button[data-id="crisis"]').click()
    dialog = page.get_by_role("dialog", name="Crisis resources")
    expect(dialog.get_by_role("link", name="988")).to_be_visible()
    expect(dialog.get_by_text("Emergency numbers differ by community.", exact=False)).to_be_visible()
    expect(dialog.get_by_role("link", name="911")).to_have_count(0)


def test_failed_country_save_keeps_confirmed_contacts_and_error(app: AppHarness) -> None:
    page = app.page
    page.evaluate("window.I18n.setLocale('en')")
    pending: list[Route] = []

    def contacts(route: Route) -> None:
        if route.request.method == "PUT":
            pending.append(route)
        else:
            route.fulfill(json=_country_contacts("BR"))

    page.route("**/api/crisis-resources", contacts)
    page.locator("#more").click()
    page.locator('.sheet.show button[data-id="crisis"]').click()
    dialog = page.get_by_role("dialog", name="Crisis resources")
    expect(dialog.get_by_role("link", name="188")).to_be_visible()

    picker = dialog.get_by_role("combobox")
    with page.expect_request("**/api/crisis-resources"):
        picker.select_option("US")
    while_saving = dialog.locator('a[href="tel:188"]').count()
    assert len(pending) == 1
    pending.pop().fulfill(status=500, json={"detail": "save failed"})

    error = dialog.get_by_role("status")
    expect(error).to_have_text("Could not save the country.")
    expect(picker).to_have_value("")
    expect(
        dialog.get_by_role("link", name="188"),
        "failed PUT emptied the confirmed contacts",
    ).to_be_visible(timeout=2500)
    assert while_saving == 1, "pending PUT hid the confirmed contacts"
    expect(error).to_have_text("Could not save the country.")


@pytest.mark.parametrize("older_kind", ["timezone", "put"])
def test_superseded_country_response_keeps_prompt_and_dialog_confirmed(
    app: AppHarness, older_kind: str,
) -> None:
    page = app.page
    page.evaluate("window.I18n.setLocale('en')")
    confirmed = "US" if older_kind == "put" else "BR"
    snapshot = _country_contacts(confirmed)
    if older_kind == "put":
        snapshot.update(country_override="US", detected_country="BR")
    page.route("**/api/crisis-resources", lambda route: route.fulfill(json=snapshot))
    page.locator("#more").click()
    page.locator('.sheet.show button[data-id="crisis"]').click()
    dialog = page.get_by_role("dialog", name="Crisis resources")
    number = "988" if older_kind == "put" else "188"
    expect(dialog.get_by_role("link", name=number)).to_be_visible()

    stale = _country_contacts("BR" if older_kind == "put" else "US")
    newest = {**snapshot, "country": "GB", "country_override": None, "detected_country": "GB",
              "contacts": [{"label": "Samaritans", "value": "116 123"}]}
    result = page.evaluate(
        """async ({ olderKind, stale, newest }) => {
            const deferred = () => {
                let resolve;
                const promise = new Promise(done => { resolve = done; });
                return { promise, resolve };
            };
            const body = data => new Response(JSON.stringify(data));
            const timezone = data => body({ crisis: data });
            const voice = () => {
                let country;
                CrisisResources.announce({
                    readyState: "open",
                    send: raw => { country = JSON.parse(raw).country; }
                });
                return country;
            };
            const older = deferred();
            const olderStarted = deferred();
            const newer = deferred();
            const newerStarted = deferred();
            const originalFetch = window.fetch.bind(window);
            let finalRead = false;
            window.fetch = (input, options) => {
                if (input === "/api/crisis-resources" && options?.method === "PUT") {
                    olderStarted.resolve();
                    return older.promise;
                }
                if (input === "/api/crisis-resources" && finalRead) {
                    return Promise.resolve(body(newest));
                }
                return originalFetch(input, options);
            };
            window.crisisPublications = [];
            document.addEventListener("therapy:crisis-country", () => {
                window.crisisPublications.push(voice());
            });
            if (olderKind === "put") {
                const picker = document.getElementById("crisis-country");
                picker.value = "";
                picker.dispatchEvent(new Event("change"));
            } else {
                void CrisisResources.reportTimezone(() => {
                    olderStarted.resolve();
                    return older.promise;
                });
            }
            await olderStarted.promise;
            const latest = CrisisResources.reportTimezone(() => {
                newerStarted.resolve();
                return newer.promise;
            });
            older.resolve(olderKind === "put" ? body(stale) : timezone(stale));
            await newerStarted.promise;
            const result = {
                country: voice(),
                published: [...window.crisisPublications],
                numbers: [...document.querySelectorAll("#crisis-contacts a")].map(a => a.href)
            };
            finalRead = true;
            newer.resolve(timezone(newest));
            await latest;
            return result;
        }""",
        {"olderKind": older_kind, "stale": stale, "newest": newest},
    )
    assert result["country"] == confirmed, (
        f"superseded {older_kind} published while a newer request was pending"
    )
    assert result["published"] == []
    assert f"tel:{number}" in result["numbers"]
    expect(dialog.get_by_role("link", name="116 123")).to_be_visible()
    assert page.evaluate("window.crisisPublications") == ["GB"]


@pytest.mark.parametrize(
    "case", ["save-error", "failed-second-save", "failed-read", "failed-report-closed"],
)
def test_crisis_recovers_the_acknowledged_selection(app: AppHarness, case: str) -> None:
    page = app.page
    page.evaluate("window.I18n.setLocale('en')")
    page.route("**/api/crisis-resources", lambda route: route.fulfill(json={
        **_country_contacts("BR"), "countries": ["BR", "US", "GB"],
    }))
    page.locator("#more").click()
    page.locator('.sheet.show button[data-id="crisis"]').click()
    dialog = page.get_by_role("dialog", name="Crisis resources")
    expect(dialog.get_by_role("link", name="188")).to_be_visible()

    observed = page.evaluate(
        """async scenario => {
            const picker = document.querySelector("#crisis-country");
            const status = document.querySelector("#crisis-country-status");
            const contacts = document.querySelector("#crisis-contacts");
            const deferred = () => {
                let resolve;
                const promise = new Promise(done => { resolve = done; });
                return { promise, resolve };
            };
            const until = async predicate => {
                const deadline = performance.now() + 3000;
                while (!predicate()) {
                    if (performance.now() > deadline) throw new Error("crisis action did not settle");
                    await new Promise(resolve => setTimeout(resolve, 0));
                }
            };
            const snapshot = location => ({
                country: location, location, detected_country: "BR",
                country_override: location, countries: ["BR", "US", "GB"],
                contacts: [{ label: location, value: {BR:"188", US:"988", GB:"116 123"}[location] }],
                directory: null
            });
            const response = value => new Response(JSON.stringify(value));
            const rejected = () => new Response('{"detail":"save failed"}', {status:500});
            const pending = [], frames = [];
            const readCountry = () => {
                let location;
                CrisisResources.announce({
                    readyState: "open", send: body => { location = JSON.parse(body).country; }
                });
                return location;
            };
            const state = () => ({
                location: readCountry(), value: picker.value, status: status.textContent,
                numbers: [...contacts.querySelectorAll("a")].map(a => a.getAttribute("href"))
            });
            const observer = new MutationObserver(() => frames.push(state()));
            observer.observe(contacts, {childList:true, subtree:true});
            let data = snapshot("BR"), failRead = false, readAttempted = false;
            window.fetch = async (_url, options) => {
                if (options?.method === "PUT") {
                    const held = deferred();
                    pending.push(held);
                    return held.promise;
                }
                readAttempted = true;
                if (failRead) throw new TypeError("contacts GET failed");
                return response(data);
            };
            const select = location => {
                picker.value = location;
                picker.dispatchEvent(new Event("change"));
            };
            select("US");
            await until(() => pending.length === 1);
            let waiting;
            if (scenario === "failed-second-save") {
                select("GB");
                if (pending.length !== 1) throw new Error("country saves overlapped");
                pending[0].resolve(response(snapshot("US")));
                await until(() => pending.length === 2);
                waiting = state();
                pending[1].resolve(rejected());
                await until(() => !picker.disabled);
            } else {
                const started = deferred(), report = deferred();
                const update = CrisisResources.reportTimezone(() => {
                    started.resolve();
                    return report.promise;
                });
                if (scenario === "save-error") {
                    pending[0].resolve(rejected());
                    data = snapshot("GB");
                } else {
                    pending[0].resolve(response(snapshot("US")));
                    failRead = true;
                    data = snapshot("US");
                }
                await started.promise;
                waiting = state();
                if (scenario === "failed-report-closed") {
                    document.querySelector("#crisis-resources").close();
                    report.resolve(Promise.reject(new TypeError("timezone report failed")));
                    await update.catch(() => {});
                } else {
                    report.resolve(new Response(null, {
                        headers: {"X-Therapy-Crisis-Country":data.location}
                    }));
                    await update;
                    await until(() => readAttempted && (
                        scenario === "save-error" ? !picker.disabled : status.textContent.length > 0
                    ));
                }
            }
            observer.disconnect();
            return {waiting, final:state(), neverEmpty:frames.every(frame => frame.numbers.length > 0)};
        }""",
        case,
    )
    waiting, final = observed["waiting"], observed["final"]
    assert waiting["location"] == "BR"
    assert waiting["numbers"] == ["tel:188", "tel:192"]
    if case == "save-error":
        assert waiting["status"] == "Could not save the country.", "newer timezone swallowed the save error"
        assert final["status"] == waiting["status"]
        assert final["location"] == "GB"
        assert final["numbers"] == ["tel:116123"]
    else:
        assert (final["location"], final["numbers"]) == ("US", ["tel:988"]), (
            "recovery fell back to contacts older than the acknowledged save"
        )
        assert final["value"] == "US"
        assert final["status"] == {
            "failed-second-save": "Could not save the country.",
            "failed-read": "Country settings are unavailable.",
            "failed-report-closed": "",
        }[case]
    assert observed["neverEmpty"]
