"""Check-ins is where the app asks to break the silence, so it is the section
that can least afford to read like a settings dump — and it used to be one.

The panel was a raw per-channel form (enabled, timezone, quiet-from, quiet-until,
delivery time, day, frequency, topic) with a bare "Enable push" button and no
word of what any of it was for. Two of the four channel headings rendered as
their raw constant — ``channel_push`` and ``channel_check_in`` had no
translation, so ``t()`` returned the key — and the ledger of what was actually
sent, which the server already keeps and serves at ``/api/proactivity/jobs``,
was not shown at all. For a feature where the app initiates contact, that was
the wrong amount of clarity.

The honest rebuild frames it: a permanent line saying what check-ins are, every
channel named in words, the push toggle stated as a consequence, and a real
history of what was sent — grouped by the same recency rule every dated list in
the app shares. These pin that page now that it exists.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import ORIGIN, AppHarness, wait_for_client

pytestmark = pytest.mark.dom

OUTREACH_PANEL = "[data-memory-panel='outreach']"
# The workspace scrolls inside its own box, so these cards sit below the fold; a
# shot has to be scoped to them or it frames the panel top instead of the block.
_CHANNEL_CARD = f"{OUTREACH_PANEL} .channel-settings"
_UPCOMING_CARD = (
    f"{OUTREACH_PANEL} section[aria-labelledby='upcoming-check-in-heading']"
)
_PAST_CARD = f"{OUTREACH_PANEL} section[aria-labelledby='past-check-ins-heading']"

# A snake_case identifier of the kind a constant leaks: two lowercase runs
# joined by an underscore. `channel_check_in`, `never_store`, `delivered_at` all
# match; an ordinary hyphenated or spaced phrase does not.
SNAKE_CASE = re.compile(r"[a-z]+_[a-z]+")


def _channel(**overrides: object) -> dict[str, object]:
    """One channel's settings, complete enough that `renderProactivity` renders.

    The form reads every field; a missing one throws mid-render and the failure
    reads as a fixture bug rather than the finding under test.
    """
    base: dict[str, object] = {
        "channel": "check_in",
        "enabled": False,
        "timezone": "UTC",
        "timezone_source": "auto",
        "timezone_declined": None,
        "quiet_start": "22:00",
        "quiet_end": "07:00",
        "schedule_time": "18:00",
        "schedule_day": 3,
        "frequency": "weekly",
        "topic": None,
        "updated_at": "2026-07-20T00:00",
    }
    base.update(overrides)
    return base


def _job(**overrides: object) -> dict[str, object]:
    """One decoded job ledger record, as `/api/proactivity/jobs` returns it."""
    base: dict[str, object] = {
        "id": "j1",
        "channel": "check_in",
        "due_at": "2026-07-20T18:00",
        "idempotency_key": "k1",
        "topic": None,
        "payload": {},
        "state": "delivered",
        "attempt_count": 1,
        "next_attempt_at": None,
        "result": {"in_app": 1, "push_subscriptions": 1},
        "created_at": "2026-07-20T18:00",
        "updated_at": "2026-07-20T18:00",
        "delivered_at": "2026-07-20T18:00",
        "opened_at": None,
    }
    base.update(overrides)
    reached = "opened" if base["opened_at"] else "sent"
    base.setdefault("about", base["topic"])
    base.setdefault("reach", reached if base["state"] == "delivered" else None)
    return base


def stub_check_ins(
    app: AppHarness,
    *,
    channels: list[dict[str, object]] | None = None,
    jobs: list[dict[str, object]] | None = None,
    reflections: list[dict[str, object]] | None = None,
    messages: list[dict[str, object]] | None = None,
    suppressed_topics: list[str] | None = None,
    devices: int = 0,
) -> None:
    """Answer every endpoint the workspace loads, so the panel reaches render.

    `loadWorkspace` fans out across the graph, the corpus, the sessions and
    proactivity; proactivity itself now fans out across settings, in-app
    messages, digests and the job ledger. Any one unanswered is a 404 that
    aborts the render before the assertion is reached.
    """
    app.api["/api/graph"] = {
        "nodes": [],
        "edges": [],
        "boundaries": [],
        "pending_insights": [],
    }
    app.api["/api/research"] = {"documents": []}
    app.api["/api/sessions"] = {"sessions": []}
    app.api["/api/push/public-key"] = {"public_key": "B" + "A" * 86}
    app.api["/api/push/subscriptions"] = {"subscription_id": "registered"}
    app.api["/api/proactivity"] = {
        "channels": channels if channels is not None else [_channel()],
    }
    app.api["/api/proactivity/in-app"] = {"messages": messages or [], "devices": devices}
    for message in messages or []:
        path = f"/api/proactivity/in-app/{message['id']}/seen"
        app.api[path] = {"seen": message["id"]}
    app.api["/api/proactivity/digests"] = {"digests": []}
    app.api["/api/proactivity/topics/suppressed"] = {"topics": suppressed_topics or []}
    jobs_payload: dict[str, object] = {"jobs": jobs or []}
    if reflections is not None:
        jobs_payload["reflections"] = reflections
    app.api["/api/proactivity/jobs"] = jobs_payload


def open_check_ins(app: AppHarness) -> None:
    """Open the workspace and show its check-ins tab, settled enough to read.

    `setWorkspaceVisible` fires `loadWorkspace` and forgets it. Unhiding the
    panel is synchronous, so waiting only on that returns while the fan-out is
    still in flight, and everything the fan-out draws — the channel forms, the
    upcoming block, the history — is absent for as long as the slowest of four
    parallel requests takes. `locator.count()` does not wait, so every count
    read after this helper was reading a mid-render DOM and passing only because
    a stubbed request usually answers faster than the next statement runs.

    The second wait is on the app's own readiness signal rather than on any one
    element: `loadWorkspace` marks the model lists `aria-busy` before its first
    `await` and clears it in `finally` when the last load in flight is done, and
    `renderProactivity` has run by then. Waiting on the presence of a specific
    element would be the wrong window — the tests that assert something is
    *absent* would pass while the render that would have produced it was still
    on its way.
    """
    app.page.evaluate("() => setWorkspaceVisible(true)")
    app.page.evaluate("() => window.MemorySurface.select('outreach')")
    app.page.wait_for_selector(f"{OUTREACH_PANEL}:not([hidden])")
    # The settings have a screen of their own. These tests read the lists and the schedule
    # forms together, so the card is shown in the tab, the way a failed load shows it.
    app.page.evaluate("() => document.querySelector('.notification-settings')?.setAttribute('data-open', '')")
    # `state="attached"`: the model lists carry the signal but belong to another
    # tab, so on the check-ins tab they are present and hidden. The default
    # `state="visible"` waits for a visibility this panel never grants.
    app.page.wait_for_selector(
        "#model-nodes:not([aria-busy])", state="attached", timeout=6000
    )


def _panel_text(app: AppHarness) -> str:
    """Everything the check-ins panel says, whether or not it is on screen."""
    return app.page.locator(OUTREACH_PANEL).text_content() or ""


def test_check_ins_open_with_a_permanent_definition(app: AppHarness) -> None:
    """A pin: the page says what a check-in is and who starts it.

    The one thing this section owes a person, before any control, is what it
    does — that the app sometimes reaches out first, and that they decide the
    terms. Present even with no channels configured, since it is chrome.
    """
    stub_check_ins(app, channels=[])
    open_check_ins(app)

    intro = app.page.locator("#check-ins-intro")
    assert intro.count() == 1, "the check-ins page has no definition line"
    text = intro.text_content() or ""
    assert len(text.strip()) > 30, f"the definition line says too little: {text!r}"
    app.screenshot("check-ins-overview")


def test_every_channel_is_named_in_words_not_a_raw_key(app: AppHarness) -> None:
    """A pin: channel headings read as words, not the raw ``channel_*`` key.

    `t()` returns the key when a string is missing, and those two are missing, so
    the constant reaches the surface. A person reading their check-in settings
    should never see the column the server files them under.
    """
    stub_check_ins(
        app,
        channels=[_channel(channel="push"), _channel(channel="check_in")],
    )
    open_check_ins(app)

    headings = app.page.evaluate(
        """() => [...document.querySelectorAll(
            "[data-memory-panel='outreach'] .channel-settings h4")]
            .map((h) => h.textContent || "")""",
    )
    assert headings, "the channels rendered no headings"
    for heading in headings:
        assert "channel_" not in heading, f"a raw key reached the page: {heading!r}"
        assert not SNAKE_CASE.search(heading), (
            f"a raw key reached the page: {heading!r}"
        )


def test_push_reads_as_a_consequence_not_a_bare_toggle(app: AppHarness) -> None:
    """A pin: push states what it changes, not a bare "Enable push" toggle.

    A toggle with no consequence is the reason people leave notifications off:
    they cannot tell what turning it on, or leaving it off, will do. Off, the
    page must say that check-ins wait until the app is opened.
    """
    stub_check_ins(app)
    open_check_ins(app)

    consequence = app.page.locator("#push-consequence")
    assert consequence.count() == 1, "push has no stated consequence"
    text = consequence.text_content() or ""
    assert len(text.strip()) > 20, f"the push consequence says too little: {text!r}"
    # A sentence, not a label: more than two words.
    assert len(text.split()) > 2, f"the push consequence is not a sentence: {text!r}"


def _fake_push_subscription(app: AppHarness, *, subscribed: bool) -> None:
    """Put a live (or absent) push subscription behind the service worker, so the
    push state paints without a real Push service. Set before the panel opens —
    the load-time render reads `getSubscription` once."""
    app.page.evaluate(
        """(subscribed) => {
            navigator.serviceWorker.getRegistration = async () => ({
                active: { state: "activated" },
                pushManager: {
                    getSubscription: async () =>
                        subscribed ? { toJSON: () => ({
                            endpoint: "https://example.test/x", keys: { p256dh: "x", auth: "y" },
                        }) } : null,
                },
            });
        }""",
        subscribed,
    )


def _push_labels(app: AppHarness) -> dict[str, object]:
    """The push button and its consequence line, each resolved to on/off by the
    words actually on screen — the two the owner watched disagree."""
    return app.page.evaluate(
        """() => {
            const t = (k) => window.I18n.t(k);
            const button = (document.getElementById("push-subscribe").textContent || "").trim();
            const caption = (document.getElementById("push-consequence").textContent || "").trim();
            return {
                button, caption,
                buttonOn: button === t("pushEnabled"),
                buttonOff: button === t("enablePush"),
                captionOn: caption === t("pushOnConsequence"),
                captionOff: caption === t("pushOffConsequence"),
            };
        }"""
    )


def test_push_button_and_caption_agree_when_a_subscription_exists(
    app: AppHarness,
) -> None:
    """A pin: the push button and its caption agree on one on/off state.

    The button and its consequence line are one state. With a live subscription
    both must say on; the bug painted the caption on load and the button only on
    click, so opening check-ins with push already granted showed "Enable push"
    over "Push is on" (and, just after granting, "enabled" over "Push is off").
    """
    stub_check_ins(app)
    _fake_push_subscription(app, subscribed=True)
    open_check_ins(app)

    # The caption reaches "on" in either version; the button is what regressed.
    app.page.wait_for_function(
        """() => (document.getElementById("push-consequence").textContent || "").trim()
            === window.I18n.t("pushOnConsequence")"""
    )
    labels = _push_labels(app)
    assert labels["buttonOn"], (
        f"push is subscribed and the caption says on, but the button still reads "
        f"{labels['button']!r} — control and caption disagree"
    )
    assert labels["captionOn"], labels
    assert labels["buttonOn"], labels
    app.screenshot("push-on-button-and-caption-agree")


def test_push_button_and_caption_agree_when_no_subscription_exists(
    app: AppHarness,
) -> None:
    """The off polarity: with no subscription both the button and the caption read
    off, so the two never contradict each other."""
    stub_check_ins(app)
    _fake_push_subscription(app, subscribed=False)
    open_check_ins(app)

    app.page.wait_for_function(
        """() => (document.getElementById("push-consequence").textContent || "").trim()
            === window.I18n.t("pushOffConsequence")"""
    )
    labels = _push_labels(app)
    assert labels["buttonOff"], (
        f"with no push subscription the button should read off, got {labels!r}"
    )
    assert labels["captionOff"], (
        f"with no push subscription the caption should read off, got {labels!r}"
    )
    app.screenshot("push-off-button-and-caption-agree")


def test_turn_off_deletes_the_subscription_and_says_push_is_off(
    app: AppHarness,
) -> None:
    """With push on, Turn off removes the server's row for this endpoint (filed
    under the SHA-256 of the endpoint), unsubscribes the browser, and repaints off."""
    endpoint = "https://example.test/x"
    subscription_id = hashlib.sha256(endpoint.encode()).hexdigest()
    stub_check_ins(app)
    app.api[f"/api/push/subscriptions/{subscription_id}"] = {"deleted": subscription_id}
    app.page.evaluate(
        """(endpoint) => {
            window.__subscribed = true;
            const subscription = {
                endpoint, toJSON: () => ({ endpoint, keys: { p256dh: "x", auth: "y" } }),
                unsubscribe: async () => { window.__subscribed = false; return true; },
            };
            navigator.serviceWorker.getRegistration = async () => ({
                active: { state: "activated" },
                pushManager: { getSubscription: async () => (window.__subscribed ? subscription : null) },
            });
        }""",
        endpoint,
    )
    open_check_ins(app)
    turn_off = app.page.locator("#push-unsubscribe")
    expect(turn_off).to_be_visible()

    with app.page.expect_request(
        lambda request: (
            request.method == "DELETE"
            and request.url.endswith(f"/api/push/subscriptions/{subscription_id}")
        )
    ):
        turn_off.click()

    expect(turn_off).to_be_hidden()
    assert app.page.evaluate("() => window.__subscribed") is False
    labels = _push_labels(app)
    assert labels["buttonOff"], labels
    assert labels["captionOff"], labels


def test_past_check_ins_are_grouped_by_recency_and_name_what_was_sent(
    app: AppHarness,
) -> None:
    """A pin: the ledger the server keeps is shown, grouped by recency.

    ``/api/proactivity/jobs`` already records every delivered contact; the page
    ignores it. A person deciding whether the companion reaches out too much has
    nothing to look at. The history groups by the shared recency rule and names
    the topic of each.
    """
    stub_check_ins(
        app,
        jobs=[
            _job(id="a", topic="work stress", delivered_at="2026-07-20T18:00"),
            _job(id="b", topic="sleep", delivered_at="2026-07-13T18:00"),
            # A job that never landed is not part of the history of what was sent.
            _job(id="c", topic="ignored", state="pending", delivered_at=None),
        ],
    )
    open_check_ins(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#past-check-ins .check-in-entry').length >= 2",
    )

    history = app.page.locator("#past-check-ins").text_content() or ""
    assert "work stress" in history, f"a sent check-in's topic is missing: {history!r}"
    assert "sleep" in history, f"a sent check-in's topic is missing: {history!r}"
    assert "ignored" not in history, "an undelivered job leaked into the history"

    # Grouped, not a flat dump: at least one recency heading is present.
    groups = app.page.locator("#past-check-ins .check-in-group h4")
    assert groups.count() >= 1, "the history is not grouped by recency"


def test_a_delivered_check_in_shows_its_topic_not_its_state_enum(
    app: AppHarness,
) -> None:
    """The inverse: the history speaks in words, not the job's state machine.

    This is what fails if the rebuild renders the job dict raw — the `delivered`
    / `pending` states and the `snake_case` fields would ride along with the
    topic they were meant to replace.
    """
    stub_check_ins(
        app,
        jobs=[_job(topic="my week", delivered_at="2026-07-20T18:00")],
    )
    open_check_ins(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#past-check-ins .check-in-entry').length >= 1",
    )

    history = app.page.locator("#past-check-ins").text_content() or ""
    assert "my week" in history, f"the topic is missing: {history!r}"
    assert "delivered" not in history, "the raw job state leaked into the history"
    leak = SNAKE_CASE.search(history)
    assert leak is None, f"the history leaked a schema token: {leak.group(0)!r}"


def test_the_check_ins_page_speaks_in_sentences_not_raw_schema(
    app: AppHarness,
) -> None:
    """A pin: the panel speaks in sentences, never a raw ``channel_check_in`` key.

    The contract for the whole surface in one assertion: no raw key, no
    snake_case anywhere a person deciding how the app contacts them can read it.
    Guards the once-leaking channel heading and any future leak.
    """
    stub_check_ins(
        app,
        channels=[_channel(channel="push"), _channel(channel="check_in")],
        jobs=[_job(topic="a plain topic", delivered_at="2026-07-20T18:00")],
    )
    open_check_ins(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#past-check-ins .check-in-entry').length >= 1",
    )

    app.screenshot("check-ins-populated", _PAST_CARD)

    text = _panel_text(app)
    leak = SNAKE_CASE.search(text)
    assert leak is None, f"the check-ins page leaked a schema token: {leak.group(0)!r}"


_CADENCE_CHIPS = f"{OUTREACH_PANEL} .channel-settings .filter-chip[data-cadence]"


def test_cadence_is_one_three_state_control_not_a_checkbox_and_a_dropdown(
    app: AppHarness,
) -> None:
    """A pin: cadence is one Off/Weekly/Daily chip group, not checkbox + dropdown.

    Two disconnected controls can say "off, but daily" — a state that means
    nothing, since a disabled channel has no cadence. The honest control is one
    Off / Weekly / Daily chip group; the stored state selects the chip, and the
    two controls it replaces are gone.
    """
    stub_check_ins(
        app,
        channels=[_channel(channel="check_in", enabled=True, frequency="weekly")],
    )
    open_check_ins(app)

    chips = app.page.locator(_CADENCE_CHIPS)
    assert chips.count() == 3, "the cadence control is not a three-chip group"
    pressed = app.page.locator(f"{_CADENCE_CHIPS}[aria-pressed='true']")
    assert pressed.count() == 1, "exactly one cadence chip is the current state"
    assert pressed.get_attribute("data-cadence") == "weekly", (
        "the stored cadence did not select its chip"
    )

    settings = f"{OUTREACH_PANEL} .channel-settings"
    assert app.page.locator(f"{settings} input[type='checkbox']").count() == 0, (
        "the enabled checkbox the chips replace is still on the form"
    )
    # Updated for the timezone select: the form now holds exactly two selects,
    # the day and the timezone, and neither offers a frequency.
    selects = app.page.eval_on_selector_all(
        f"{settings} select",
        "els => els.map((el) => [...el.options].map((o) => o.value))",
    )
    assert len(selects) == 2, (
        "the frequency dropdown is gone; only the day and timezone selects stay, "
        f"found {len(selects)}"
    )
    for values in selects:
        assert not {"daily", "weekly"} & set(values), (
            "a frequency dropdown is back beside the cadence chips"
        )
    app.screenshot("check-ins-cadence-chips", _CHANNEL_CARD)


@pytest.mark.parametrize(
    ("cadence", "enabled", "frequency"),
    [("off", False, "weekly"), ("weekly", True, "weekly"), ("daily", True, "daily")],
)
def test_a_chosen_cadence_persists_as_enabled_and_frequency(
    app: AppHarness, cadence: str, enabled: bool, frequency: str
) -> None:
    """A pin: the cadence chip maps its choice onto ``enabled`` and ``frequency``.

    Off clears ``enabled`` and keeps the last frequency rather than fabricating
    one; Weekly and Daily enable the channel at that cadence. No nonsense state
    can leave the form.
    """
    stub_check_ins(
        app,
        channels=[_channel(channel="check_in", enabled=True, frequency="weekly")],
    )
    app.api["/api/proactivity/check_in"] = {"ok": True}
    open_check_ins(app)

    # Updated for autosave: the chip tap itself sends the save; there is no
    # Save channel button to press.
    with app.page.expect_request("**/api/proactivity/check_in") as captured:
        app.page.locator(f"{_CADENCE_CHIPS}[data-cadence='{cadence}']").click()

    body = captured.value.post_data_json
    assert body is not None, "the save sent no JSON body"
    assert body["enabled"] is enabled, body
    assert body["frequency"] == frequency, body


@pytest.mark.parametrize("width", [360, 390, 768, 1024])
def test_a_channel_form_fits_its_card_at_every_width(
    app: AppHarness, width: int
) -> None:
    """A pin: the channel fields shrink to the card at every width, no overflow.

    Native inputs and selects keep an intrinsic min width, so a two-up grid on a
    narrow screen cannot shrink them: the timezone spills past the card edge and
    Save is drawn over the topic. Every control has to shrink to its own cell.
    Checked wide and narrow so a fix for the phone cannot break the desktop grid.
    """
    app.page.set_viewport_size({"width": width, "height": 900})
    stub_check_ins(
        app,
        channels=[
            _channel(channel="check_in", enabled=True, timezone="America/Sao_Paulo"),
        ],
    )
    open_check_ins(app)

    overflow = app.page.eval_on_selector(
        f"{OUTREACH_PANEL} .channel-settings",
        "el => el.scrollWidth - el.clientWidth",
    )
    app.screenshot(f"check-ins-form-{width}px", _CHANNEL_CARD)
    assert overflow <= 1, (
        f"the channel form overflows its card by {overflow}px at {width}px"
    )


@pytest.mark.parametrize("width", [360, 390, 768, 1024])
def test_all_three_cadence_chips_stay_visible_at_every_width(
    app: AppHarness, width: int
) -> None:
    """A pin: all three cadence chips stay visible at every width, none clipped.

    A pick-one-of-three control whose third option is clipped is a control that
    hides a choice. The chip row must fit without a scroll at any width.
    """
    app.page.set_viewport_size({"width": width, "height": 900})
    stub_check_ins(
        app,
        channels=[_channel(channel="check_in", enabled=True)],
    )
    open_check_ins(app)

    clipped = app.page.eval_on_selector(
        f"{OUTREACH_PANEL} .cadence-field .filter-chips",
        "el => el.scrollWidth - el.clientWidth",
    )
    assert clipped <= 1, f"a cadence chip is clipped by {clipped}px at {width}px"


def test_each_channel_keeps_its_own_quiet_hours(app: AppHarness) -> None:
    """The four channels are presented separately, each with its own quiet window.

    Quiet hours are stored per channel, and the decision is to show them that
    way rather than collapse four windows into one global control. Four distinct
    values, each bound to its own channel form, are what a single shared control
    could not produce.
    """
    stub_check_ins(
        app,
        channels=[
            _channel(channel="push", quiet_start="21:00"),
            _channel(channel="greeting", quiet_start="22:00"),
            _channel(channel="check_in", quiet_start="23:00"),
            _channel(channel="digest", quiet_start="20:00"),
        ],
    )
    open_check_ins(app)

    forms = app.page.locator(f"{OUTREACH_PANEL} .channel-settings")
    assert forms.count() == 4, "the four channels are not each presented separately"
    quiet_starts = app.page.eval_on_selector_all(
        f"{OUTREACH_PANEL} .channel-settings",
        "forms => forms.map((f) => f.querySelector(\"input[type='time']\").value)",
    )
    assert sorted(quiet_starts) == ["20:00", "21:00", "22:00", "23:00"], quiet_starts


_UPCOMING = f"{OUTREACH_PANEL} #upcoming-check-in"
# Noon keeps the weekday stable across timezones, so the assertion does not turn
# on where the test runs; the app humanizes in the stored zone.
_SOON = "2026-07-23T12:00"


def test_the_next_check_in_is_shown_in_words_with_its_controls(
    app: AppHarness,
) -> None:
    """A pin: the next scheduled check-in renders in words, with its controls.

    The section promises an Upcoming line that says *when* in words, with Skip
    and Not-this-topic beside it. Without it a person can see what was sent but
    has no way to see — or steer — what is coming. Only the nearest pending job
    is the next one; a later one must not be shown in its place.
    """
    stub_check_ins(
        app,
        channels=[_channel(channel="check_in", enabled=True)],
        jobs=[
            _job(
                id="soon",
                state="pending",
                topic="work stress",
                due_at=_SOON,
                delivered_at=None,
            ),
            _job(
                id="later",
                state="pending",
                topic="sleep",
                due_at="2026-07-30T12:00",
                delivered_at=None,
            ),
        ],
    )
    open_check_ins(app)
    app.page.wait_for_selector(f"{_UPCOMING} .upcoming-when", timeout=6000)

    text = app.page.locator(_UPCOMING).text_content() or ""
    expected_day = datetime.fromisoformat(_SOON).strftime("%A")
    assert _SOON not in text, f"a raw timestamp reached the page: {text!r}"
    assert expected_day in text, f"the next check-in is not named in words: {text!r}"
    assert "work stress" in text, f"the next check-in's topic is missing: {text!r}"
    assert "sleep" not in text, "a later job was shown instead of the next one"

    skip = app.page.locator(f"{OUTREACH_PANEL} .upcoming-skip")
    mute = app.page.locator(f"{OUTREACH_PANEL} .upcoming-mute")
    assert skip.count() == 1, "the Skip control is missing"
    assert mute.count() == 1, "the Not-this-topic control is missing"
    app.screenshot("check-ins-upcoming", _UPCOMING_CARD)


def test_skip_this_one_posts_a_job_suppress(app: AppHarness) -> None:
    """A pin: Skip posts a job-suppress; the control exists and calls it."""
    stub_check_ins(
        app,
        channels=[_channel(channel="check_in", enabled=True)],
        jobs=[
            _job(
                id="soon",
                state="pending",
                topic="work stress",
                due_at=_SOON,
                delivered_at=None,
            )
        ],
    )
    app.api["/api/proactivity/jobs/soon/suppress"] = {
        "job": _job(id="soon", state="suppressed"),
    }
    open_check_ins(app)
    app.page.wait_for_selector(f"{OUTREACH_PANEL} .upcoming-skip", timeout=6000)

    with app.page.expect_request("**/api/proactivity/jobs/soon/suppress") as captured:
        app.page.locator(f"{OUTREACH_PANEL} .upcoming-skip").click()
    assert captured.value.method == "POST", captured.value.method


def test_not_this_topic_posts_a_topic_suppress(app: AppHarness) -> None:
    """A pin: Not-this-topic posts a topic-suppress; the control calls it."""
    stub_check_ins(
        app,
        channels=[_channel(channel="check_in", enabled=True)],
        jobs=[
            _job(
                id="soon",
                state="pending",
                topic="work stress",
                due_at=_SOON,
                delivered_at=None,
            )
        ],
    )
    app.api["/api/proactivity/topics/suppress"] = {
        "topic": "work stress",
        "cancelled": 1,
    }
    open_check_ins(app)
    app.page.wait_for_selector(f"{OUTREACH_PANEL} .upcoming-mute", timeout=6000)

    with app.page.expect_request("**/api/proactivity/topics/suppress") as captured:
        app.page.locator(f"{OUTREACH_PANEL} .upcoming-mute").click()
    body = captured.value.post_data_json
    assert body is not None, "the mute sent no JSON body"
    assert body["topic"] == "work stress", body


@pytest.mark.parametrize("width", [360, 390, 768, 1024])
def test_the_upcoming_block_fits_every_width(app: AppHarness, width: int) -> None:
    """A pin: a long topic plus its two buttons fit the card at every width.

    The next-check-in line and its controls have to shrink to the card at every
    width the app supports, the same bar the channel form is held to.
    """
    app.page.set_viewport_size({"width": width, "height": 900})
    stub_check_ins(
        app,
        channels=[_channel(channel="check_in", enabled=True)],
        jobs=[
            _job(
                id="soon",
                state="pending",
                topic="a fairly long standing topic about work stress and sleep",
                due_at=_SOON,
                delivered_at=None,
            )
        ],
    )
    open_check_ins(app)
    app.page.wait_for_selector(f"{_UPCOMING} .upcoming-when", timeout=6000)

    overflow = app.page.eval_on_selector(
        _UPCOMING,
        "el => el.scrollWidth - el.clientWidth",
    )
    app.screenshot(f"check-ins-upcoming-{width}px", _UPCOMING_CARD)
    assert overflow <= 1, f"the upcoming block overflows by {overflow}px at {width}px"


_PAST_STATUS = "#past-check-ins .check-in-status"


def test_a_past_check_in_shows_whether_it_was_opened(app: AppHarness) -> None:
    """A pin: history shows whether each contact was opened, not just that it was sent.

    An opened contact and one still unopened are indistinguishable on the one
    screen meant to tell the owner how the companion is landing. Each entry now
    carries an honest opened/sent marker driven by a real open signal, never a
    guessed ``seen``.
    """
    stub_check_ins(
        app,
        jobs=[
            _job(
                id="seen",
                topic="work stress",
                delivered_at="2026-07-20T18:00",
                opened_at="2026-07-20T19:30",
            ),
            _job(
                id="unseen",
                topic="sleep",
                delivered_at="2026-07-20T17:00",
                opened_at=None,
            ),
        ],
    )
    open_check_ins(app)
    app.page.wait_for_function(
        "() => document.querySelectorAll('#past-check-ins .check-in-entry').length >= 2",
        timeout=6000,
    )

    opened = app.page.locator(f"{_PAST_STATUS}[data-opened='true']")
    sent = app.page.locator(f"{_PAST_STATUS}[data-opened='false']")
    assert opened.count() == 1, "the opened contact has no opened marker"
    assert sent.count() == 1, "the unopened contact has no sent marker"

    # The marker reads in words, never the raw field the SNAKE_CASE guard forbids.
    history = app.page.locator("#past-check-ins").text_content() or ""
    leak = SNAKE_CASE.search(history)
    assert leak is None, f"the history leaked a schema token: {history!r}"
    app.screenshot("check-ins-opened", _PAST_CARD)


@pytest.mark.parametrize("width", [360, 390, 768, 1024])
def test_the_past_check_in_markers_fit_every_width(app: AppHarness, width: int) -> None:
    """A pin: a long topic plus its opened marker fits the card at every width."""
    app.page.set_viewport_size({"width": width, "height": 844})
    stub_check_ins(
        app,
        jobs=[
            _job(
                id="seen",
                topic="a fairly long standing topic about work stress and sleep",
                delivered_at="2026-07-20T18:00",
                opened_at="2026-07-20T19:30",
            )
        ],
    )
    open_check_ins(app)
    app.page.wait_for_selector(f"{_PAST_STATUS}[data-opened='true']", timeout=6000)

    overflow = app.page.eval_on_selector(
        "#past-check-ins",
        "el => el.scrollWidth - el.clientWidth",
    )
    app.screenshot(f"check-ins-opened-{width}px", _PAST_CARD)
    assert overflow <= 1, f"past check-ins overflow by {overflow}px at {width}px"


def test_clicking_the_cadence_caption_does_not_turn_check_ins_off(
    app: AppHarness,
) -> None:
    """The caption names the chip group; a click on it must not pick a chip."""
    stub_check_ins(
        app,
        channels=[_channel(channel="check_in", enabled=True, frequency="weekly")],
    )
    open_check_ins(app)

    caption = app.page.locator(f"{OUTREACH_PANEL} .cadence-field").get_by_text(
        "How often", exact=True
    )
    caption.click()
    pressed = app.page.locator(f"{_CADENCE_CHIPS}[aria-pressed='true']")
    assert pressed.get_attribute("data-cadence") == "weekly", (
        "a click on the caption switched check-ins off"
    )
    assert app.page.get_by_role("group", name="How often").count() == 1, (
        "the chip group lost its name"
    )


@pytest.mark.parametrize("width", [320, 360, 414, 1280])
def test_quiet_hours_and_delivery_read_as_pairs(app: AppHarness, width: int) -> None:
    """From and until sit side by side, as do the delivery time and its day."""
    app.page.set_viewport_size({"width": width, "height": 900})
    stub_check_ins(app, channels=[_channel(channel="check_in", enabled=True)])
    open_check_ins(app)

    tops = app.page.eval_on_selector(
        f"{OUTREACH_PANEL} .channel-settings",
        """form => Object.fromEntries([...form.querySelectorAll(':scope > label')].map((l) =>
            [l.querySelector('span').textContent, Math.round(l.getBoundingClientRect().top)]))""",
    )
    assert tops["Quiet from"] == tops["Quiet until"], tops
    assert tops["Delivery time"] == tops["Day"], tops


def test_a_push_button_that_cannot_act_looks_it(app: AppHarness) -> None:
    stub_check_ins(app, channels=[_channel(channel="check_in", enabled=True)])
    open_check_ins(app)
    app.page.evaluate(
        """async () => { Object.defineProperty(Notification, 'permission', { get: () => 'denied' });
          await renderPushState(); }"""
    )
    button = app.page.locator("#push-subscribe")
    expect(button).to_be_disabled()
    app.page.wait_for_timeout(600)
    found = button.evaluate(
        "el => [parseFloat(getComputedStyle(el).opacity), getComputedStyle(el).cursor]"
    )
    assert found[0] <= 0.6, f"a dead button looks live: {found}"
    assert found[1] == "not-allowed", f"a dead button looks live: {found}"


def _waiting(**overrides: object) -> dict[str, object]:
    """One waiting message, as `/api/proactivity/in-app` returns it."""
    base: dict[str, object] = {
        "id": "m1",
        "job_id": "j1",
        "channel": "check_in",
        "message": "A gentle check-in is here whenever it would be useful.",
        "state": "queued",
        "created_at": "2026-07-20T18:00",
        "seen_at": None,
        "about": None,
        "statement": None,
        "notified": False,
    }
    base.update(overrides)
    return base


_WORDS = {
    "en": {
        "card": "Just checking in — how are you doing today?",
        "about": "Just checking in to see how you are. Want to talk about Sono?",
        "no_device": "No device has notifications on, so this waited for you here.",
        "kept": "12 messages stayed in the app and were not sent to any device.",
        "empty": "No check-ins have gone out yet.",
        "statuses": ["Opened", "Sent", "Seen in the app"],
        "name": "Check-in",
    },
    "es": {
        "card": "Paso a saludarte. ¿Cómo estás hoy?",
        "about": "Paso a ver cómo estás. ¿Quieres hablar sobre Sono?",
        "no_device": "Ningún dispositivo tiene activadas las notificaciones, "
        "así que este mensaje te esperó aquí.",
        "kept": "12 mensajes se quedaron en la app y no se enviaron a ningún dispositivo.",
        "empty": "Todavía no se ha enviado ningún mensaje.",
        "statuses": ["Abierto", "Enviado", "Visto en la app"],
        "name": "Seguimiento",
    },
    "pt": {
        "card": "Passei para saber de você. Como você está hoje?",
        "about": "Passando para saber como você está. Quer falar sobre Sono?",
        "no_device": "Nenhum aparelho está com as notificações ativadas, "
        "então esta mensagem esperou por você aqui.",
        "kept": "12 mensagens ficaram só no app e não foram enviadas a nenhum aparelho.",
        "empty": "Nenhuma mensagem foi enviada ainda.",
        "statuses": ["Aberto", "Enviado", "Visto no app"],
        "name": "Acompanhamento",
    },
}
_CARDS = "#in-app-outreach .outreach-message"
_PHONES = [320, 360, 390, 414]


def _speak(app: AppHarness, locale: str, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 844})
    app.page.evaluate("lang => I18n.setLocale(lang)", locale)


def _assert_each_part_fits(app: AppHarness, *containers: str) -> None:
    """Every child stays inside its own container, not only inside the viewport."""
    spills = app.page.evaluate(
        """(selectors) => selectors.flatMap((selector) =>
            [...document.querySelectorAll(selector)].flatMap((box) => {
              const outer = box.getBoundingClientRect();
              return [...box.querySelectorAll("*")]
                .filter((el) => {
                  const inner = el.getBoundingClientRect();
                  return inner.left < outer.left - 1 || inner.right > outer.right + 1
                    || inner.top < outer.top - 1 || inner.bottom > outer.bottom + 1
                    || el.scrollWidth > el.clientWidth + 1 && getComputedStyle(el).display !== "inline";
                }).map((el) => `${selector}: ${el.className || el.tagName} ${el.textContent}`);
            }))""",
        list(containers),
    )
    assert spills == [], spills


@pytest.mark.parametrize("width", _PHONES)
@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_records_that_never_left_the_server_are_not_listed_as_sent(
    app: AppHarness, locale: str, width: int
) -> None:
    """Twelve old in-app rows and one card: nothing on the page may say "Sent"."""
    words = _WORDS[locale]
    _speak(app, locale, width)
    stub_check_ins(
        app,
        jobs=[
            _job(id=f"old-{day}", topic="Acompanhamento", about=None, reach="app_only",
                 result={"in_app": 1}, delivered_at=f"2026-07-{day:02}T18:00")
            for day in range(1, 13)
        ],
        messages=[_waiting()],
    )
    open_check_ins(app)

    cards = app.page.locator(_CARDS)
    expect(cards).to_have_count(1)
    expect(cards.locator("p").first).to_have_text(str(words["card"]))
    expect(cards.locator(".outreach-note")).to_have_text(str(words["no_device"]))
    expect(app.page.locator(_PAST_STATUS)).to_have_count(0)
    expect(app.page.locator("#past-check-ins > p").first).to_have_text(str(words["empty"]))
    expect(app.page.locator(".check-ins-kept")).to_have_text(str(words["kept"]))
    _assert_each_part_fits(app, "#in-app-outreach", _CARDS, "#past-check-ins")
    app.screenshot(f"check-ins-waiting-{locale}-{width}px", OUTREACH_PANEL)


@pytest.mark.parametrize("width", _PHONES)
@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_history_says_how_each_check_in_reached_the_person(
    app: AppHarness, locale: str, width: int
) -> None:
    words = _WORDS[locale]
    _speak(app, locale, width)
    stub_check_ins(
        app,
        jobs=[
            _job(id="a", topic="Acompanhamento", about=None, reach="opened",
                 message="Voltar a correr essa semana",
                 delivered_at="2026-07-20T18:00", opened_at="2026-07-20T18:05"),
            _job(id="b", topic="Sleep", about="Sleep", reach="sent", delivered_at="2026-07-19T18:00"),
            _job(id="c", topic=None, reach="seen", state="failed", delivered_at=None,
                 message="Conversa sobre trabalho",
                 opened_at="2026-07-18T09:00"),
            # Legacy contentless row: omitted from content-only history.
            _job(id="legacy-empty", topic=None, about=None, reach="sent",
                 delivered_at="2026-07-17T18:00", message=None),
        ],
        messages=[_waiting(about="Sono", notified=True)],
        devices=1,
    )
    open_check_ins(app)

    expect(app.page.locator(f"{_CARDS} p:first-child")).to_have_text(str(words["about"]))
    expect(app.page.locator(_PAST_STATUS)).to_have_text(list(words["statuses"]))
    snippets = app.page.locator("#past-check-ins .check-in-snippet").all_text_contents()
    assert snippets == ["Voltar a correr essa semana", "Sleep", "Conversa sobre trabalho"]
    expect(app.page.locator("#past-check-ins .check-in-entry")).to_have_count(3)
    expect(app.page.locator(".check-ins-kept")).to_have_count(0)
    _assert_each_part_fits(app, "#in-app-outreach", _CARDS, "#past-check-ins")
    app.screenshot(f"check-ins-history-{locale}-{width}px", _PAST_CARD)


def test_a_waiting_card_is_seen_only_once_it_is_on_screen(app: AppHarness) -> None:
    """The old page marked it seen from any tab, before the person could read it."""
    seen: list[str] = []
    app.page.on(
        "request",
        lambda request: seen.append(request.url) if request.url.endswith("/seen") else None,
    )
    app.page.set_viewport_size({"width": 390, "height": 844})
    stub_check_ins(app, messages=[_waiting()])
    with app.page.expect_request("**/api/proactivity/in-app*") as loaded:
        app.page.evaluate("() => setWorkspaceVisible(true)")
    assert "consume=true" not in loaded.value.url
    app.page.wait_for_selector(_CARDS, state="attached")
    app.page.wait_for_selector("#model-nodes:not([aria-busy])", state="attached")
    app.page.wait_for_timeout(300)
    assert seen == []

    app.page.evaluate("() => document.documentElement.classList.add('therapy-covered')")
    app.page.evaluate("() => window.MemorySurface.select('outreach')")
    app.page.wait_for_timeout(300)
    assert seen == [], "a card behind the lock counted as seen"

    # A brief scroll-past (uncovered < 1.5s then covered again) must NOT mark seen.
    app.page.evaluate(
        """() => {
          document.documentElement.classList.remove("therapy-covered");
          document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    app.page.wait_for_timeout(400)
    app.page.evaluate(
        """() => {
          document.documentElement.classList.add("therapy-covered");
          document.dispatchEvent(new Event("therapy:covered"));
        }"""
    )
    app.page.wait_for_timeout(1600)
    assert seen == [], "a fleeting glance (< 1.5s dwell) falsely marked the card seen"

    with app.page.expect_request("**/api/proactivity/in-app/m1/seen"):
        app.page.evaluate(
            """() => {
              document.documentElement.classList.remove("therapy-covered");
              document.dispatchEvent(new Event("therapy:uncovered"));
            }"""
        )
    assert len(seen) == 1


@pytest.mark.parametrize("arrival", ["launch", "open_app"])
def test_a_tapped_check_in_lands_on_its_card(app: AppHarness, arrival: str) -> None:
    app.page.set_viewport_size({"width": 390, "height": 844})
    if arrival == "launch":
        app.page.goto("about:blank")
    stub_check_ins(app, messages=[_waiting(notified=True)])
    if arrival == "launch":
        app.page.goto(ORIGIN + "#check-ins")
        wait_for_client(app.page)
    else:
        app.page.evaluate("() => { location.hash = '#check-ins'; }")
    expect(app.page.locator(_CARDS)).to_be_in_viewport()

    app.page.evaluate("() => setWorkspaceVisible(false)")
    expect(app.page.locator(_CARDS)).to_be_hidden()
    app.page.evaluate("() => { location.hash = '#check-ins'; }")
    expect(app.page.locator(_CARDS)).to_be_in_viewport()


def test_greeting_and_digest_speak_the_app_language(app: AppHarness) -> None:
    _speak(app, "pt", 390)
    stub_check_ins(
        app,
        messages=[
            _waiting(id="g", channel="greeting", statement="Reuniões tarde cansam."),
            _waiting(id="d", channel="digest"),
        ],
    )
    app.api["/api/proactivity/digests"] = {"digests": [{
        "period_start": "2026-07-13", "period_end": "2026-07-20",
        "content": "Reflection digest\n• Reuniões tarde cansam.\n\nSuggested reading\n• Livro, p. 3",
    }]}
    open_check_ins(app)

    expect(app.page.locator(f"{_CARDS} p:first-child")).to_have_text([
        "Uma observação espera a sua opinião: Reuniões tarde cansam.",
        "Seu resumo escrito está pronto, mais abaixo nesta página.",
    ])
    digest = app.page.locator("#digest-list .digest-body")
    expect(digest.locator("h4")).to_have_text(["Resumo das reflexões", "Sugestões de leitura"])
    expect(digest.locator("li")).to_have_text(["Reuniões tarde cansam.", "Livro, p. 3"])


@pytest.mark.parametrize("width", _PHONES)
def test_past_check_in_shows_message_snippet_hides_boilerplate_and_fits_phone_widths(
    app: AppHarness, width: int
) -> None:
    """Content-only history omits empty/boilerplate rows, shows grounded phrases, and fits 320-414 px."""
    _speak(app, "en", width)
    stub_check_ins(
        app,
        jobs=[
            _job(
                id="ref-1",
                topic=None,
                about=None,
                reach="seen",
                delivered_at="2026-07-20T18:00",
                opened_at=None,
                seen_at="2026-07-20T18:30",
                message="Saudade de voltar ao esporte",
            ),
            _job(
                id="legacy-boilerplate",
                topic=None,
                about=None,
                reach="seen",
                delivered_at="2026-07-19T18:00",
                opened_at=None,
                seen_at="2026-07-19T19:00",
                message="A gentle check-in is here whenever it would be useful.",
            ),
            _job(
                id="topic-1",
                topic="Sleep",
                about="Sleep",
                reach="sent",
                delivered_at="2026-07-18T18:00",
                opened_at=None,
                seen_at=None,
                message="A gentle check-in about Sleep is here whenever useful.",
            ),
        ],
    )
    open_check_ins(app)

    entries = app.page.locator("#past-check-ins .check-in-entry")
    expect(entries).to_have_count(2)
    snippets = app.page.locator("#past-check-ins .check-in-snippet")
    expect(snippets).to_have_count(2)
    expect(snippets.nth(0)).to_have_text("Saudade de voltar ao esporte")
    expect(snippets.nth(1)).to_have_text("Sleep")
    history = app.page.locator("#past-check-ins").text_content() or ""
    assert "whenever it would be useful" not in history
    assert "whenever useful" not in history
    expect(app.page.locator(_PAST_STATUS).nth(0)).to_have_text("Seen in the app")
    expect(app.page.locator(_PAST_STATUS).nth(1)).to_have_text("Sent")
    _assert_each_part_fits(app, "#past-check-ins")


@pytest.mark.parametrize("width", [320, 414])
def test_past_check_in_history_shows_recent_7_and_pages_full_history_by_14(
    app: AppHarness, width: int
) -> None:
    """History caps initial view at 7 recent content items and pages full history 14/page."""
    _speak(app, "en", width)
    jobs = [
        _job(
            id=f"c-{idx:02d}",
            topic=None,
            about=None,
            reach="sent",
            delivered_at=f"2026-07-{idx:02d}T10:00:00Z",
            message=f"Check-in topic number {idx}",
        )
        for idx in range(1, 21)  # 20 grounded items
    ] + [
        _job(
            id=f"empty-{idx}",
            topic=None,
            about=None,
            reach="sent",
            delivered_at=f"2026-07-2{idx}T10:00:00Z",
            message=None,
        )
        for idx in range(1, 4)  # 3 legacy boilerplate/empty rows must be omitted
    ]
    stub_check_ins(app, jobs=jobs)
    open_check_ins(app)

    entries = app.page.locator("#past-check-ins .check-in-entry")
    expect(entries).to_have_count(7)
    expect(app.page.locator("#past-check-ins .check-in-snippet").first).to_have_text("Check-in topic number 20")
    expect(app.page.locator("#past-check-ins .check-in-snippet").last).to_have_text("Check-in topic number 14")
    toggle = app.page.locator("#past-check-ins .check-in-history-toggle")
    expect(toggle).to_have_text("See full history (20)")
    _assert_each_part_fits(app, "#past-check-ins")

    # Open full history: page 1 shows 14 items (20..7).
    toggle.click()
    expect(entries).to_have_count(14)
    expect(app.page.locator("#past-check-ins .check-in-snippet").first).to_have_text("Check-in topic number 20")
    expect(app.page.locator("#past-check-ins .check-in-snippet").last).to_have_text("Check-in topic number 7")
    expect(app.page.locator("#past-check-ins .check-in-page-indicator")).to_have_text("Page 1 of 2")
    expect(app.page.locator('#past-check-ins .check-in-page-btn[data-dir="prev"]')).to_be_disabled()
    expect(app.page.locator('#past-check-ins .check-in-page-btn[data-dir="next"]')).to_be_enabled()
    _assert_each_part_fits(app, "#past-check-ins")

    # Page 2 shows remaining 6 items (6..1).
    app.page.locator('#past-check-ins .check-in-page-btn[data-dir="next"]').click()
    expect(entries).to_have_count(6)
    expect(app.page.locator("#past-check-ins .check-in-snippet").first).to_have_text("Check-in topic number 6")
    expect(app.page.locator("#past-check-ins .check-in-snippet").last).to_have_text("Check-in topic number 1")
    expect(app.page.locator("#past-check-ins .check-in-page-indicator")).to_have_text("Page 2 of 2")
    expect(app.page.locator('#past-check-ins .check-in-page-btn[data-dir="next"]')).to_be_disabled()
    _assert_each_part_fits(app, "#past-check-ins")

    # Back to recent 7 collapses again.
    app.page.locator("#past-check-ins .check-in-history-toggle").click()
    expect(entries).to_have_count(7)


def test_tapping_a_past_check_in_starts_a_conversation_about_its_topic(app: AppHarness) -> None:
    """Each content-carrying past check-in is actionable and opens a conversation on tap."""
    _speak(app, "pt", 390)
    stub_check_ins(
        app,
        jobs=[
            _job(
                id="job-run",
                topic=None,
                about=None,
                reach="sent",
                delivered_at="2026-07-20T10:00:00Z",
                message="Saudade de voltar ao esporte",
            ),
        ],
    )
    app.api["/api/proactivity/jobs/job-run/discuss"] = {
        "session_id": "sess-check-in-1",
        "opening_turn": {
            "id": 1,
            "session_id": "sess-check-in-1",
            "role": "assistant",
            "modality": "text",
            "language": "pt",
            "text": "Sobre o acompanhamento de Saudade de voltar ao esporte: como você está com isso?",
        },
    }
    app.api["/api/sessions/sess-check-in-1"] = {
        "session": {"id": "sess-check-in-1", "persona": "luna", "title": "Saudade de voltar ao esporte"},
        "turns": [
            {
                "id": 1,
                "session_id": "sess-check-in-1",
                "role": "assistant",
                "modality": "text",
                "language": "pt",
                "text": "Sobre o acompanhamento de Saudade de voltar ao esporte: como você está com isso?",
            },
        ],
    }
    open_check_ins(app)
    entry = app.page.locator('#past-check-ins .check-in-entry-action[data-job-id="job-run"]')
    expect(entry).to_be_visible()
    entry.click()
    sheet = app.page.locator(".sheet.show")
    expect(sheet).to_contain_text("Saudade de voltar ao esporte")
    sheet.get_by_role("button", name="Fechar").click()
    expect(app.page.locator("#model-workspace")).to_be_visible()
    entry.click()
    with app.page.expect_request("**/api/proactivity/jobs/job-run/discuss") as req:
        sheet.get_by_role("button", name="Falar sobre isso").click()
    assert req.value.method == "POST"
    expect(app.page.locator("#model-workspace")).to_be_hidden()
    expect(app.page.locator("#chat")).to_contain_text("Saudade de voltar ao esporte")


@pytest.mark.parametrize(
    ("locale", "expected_fragment", "forbidden_fragment"),
    [
        ("es", "Probablemente el martes por la", "el Martes"),
        ("pt", "Provavelmente terça-feira", "Terça-feira"),
        ("en", "Probably Tuesday", "tuesday"),
    ],
)
def test_upcoming_weekday_casing_follows_language_rules(
    app: AppHarness, locale: str, expected_fragment: str, forbidden_fragment: str
) -> None:
    """Spanish and Portuguese weekdays stay lowercase mid-sentence; English stays capitalized."""
    _speak(app, locale, 390)
    stub_check_ins(app, jobs=[])
    # 2026-12-29 is a Tuesday.
    app.api["/api/proactivity/jobs"] = {
        "jobs": [],
        "upcoming": {
            "channel": "check_in",
            "due_at": "2026-12-29T12:00:00+00:00",
            "topic": None,
            "about": None,
            "scheduled": True,
        },
    }
    open_check_ins(app)
    when = app.page.locator(f"{_UPCOMING} .upcoming-when")
    expect(when).to_be_visible()
    text = when.text_content() or ""
    assert expected_fragment in text, f"expected {expected_fragment!r} in {text!r}"
    assert forbidden_fragment not in text, f"unexpected {forbidden_fragment!r} in {text!r}"


@pytest.mark.parametrize("width", _PHONES)
def test_upcoming_shows_next_scheduled_window_without_pending_job(
    app: AppHarness, width: int
) -> None:
    """When a schedule is enabled with no pending row yet, Coming up names the next window."""
    _speak(app, "en", width)
    stub_check_ins(
        app,
        channels=[_channel(channel="check_in", enabled=True, frequency="daily", schedule_time="08:30")],
        jobs=[],
    )
    app.api["/api/proactivity/jobs"] = {
        "jobs": [],
        "upcoming": {
            "channel": "check_in",
            "due_at": _SOON,
            "topic": None,
            "about": None,
            "scheduled": True,
        },
    }
    open_check_ins(app)
    app.page.wait_for_selector(f"{_UPCOMING} .upcoming-when", timeout=6000)

    text = app.page.locator(_UPCOMING).text_content() or ""
    expected_day = datetime.fromisoformat(_SOON).strftime("%A")
    assert expected_day in text, text
    assert "Check-in" in text, text
    assert "Nothing is scheduled" not in text, text
    assert app.page.locator(f"{OUTREACH_PANEL} .upcoming-skip").count() == 0
    _assert_each_part_fits(app, _UPCOMING)


def test_grounded_waiting_check_in_uses_context_phrase_in_app_language(
    app: AppHarness,
) -> None:
    """A grounded check-in waiting card renders its context phrase in the UI language."""
    _speak(app, "pt", 390)
    stub_check_ins(
        app,
        messages=[
            {
                "id": "m-ctx",
                "job_id": "j-ctx",
                "channel": "check_in",
                "message": "Saudade de voltar ao esporte",
                "about": None,
                "context": "Saudade de voltar ao esporte",
                "notified": True,
                "statement": None,
                "state": "queued",
                "created_at": "2026-07-20T18:00",
                "seen_at": None,
            }
        ],
        devices=1,
    )
    open_check_ins(app)
    expect(app.page.locator(f"{_CARDS} p:first-child")).to_have_text(
        "Passando para saber como você está. Quer falar sobre Saudade de voltar ao esporte?"
    )


def _reflection(**overrides: object) -> dict[str, object]:
    """One offered reflection record, as `/api/proactivity/jobs` returns it."""
    base: dict[str, object] = {
        "id": "ins-1",
        "claim_kind": "node",
        "claim_id": 4,
        "state": "confirmed",
        "statement_snapshot": "Unstructured rest and guitar time.",
        "rendered_text": "You mentioned missing a quiet weekend resting and playing guitar.",
        "quotes": ["I miss a little me time, playing the guitar"],
        "snoozed_until": None,
        "delivered_at": "2026-07-20T12:00:00Z",
        "priority_kind": "struggle",
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    ("locale", "width", "expected_label", "expected_confirmed", "expected_offered", "expected_snoozed"),
    [
        ("en", 320, "Reflection", "Confirmed", "Offered", "Snoozed"),
        ("es", 390, "Reflexión", "Confirmada", "Mostrada", "Pospuesta"),
        ("pt", 414, "Reflexão", "Confirmada", "Mostrada", "Adiada"),
    ],
)
def test_past_check_ins_merges_offered_reflections_dedupes_and_opens_discussion(
    app: AppHarness,
    locale: str,
    width: int,
    expected_label: str,
    expected_confirmed: str,
    expected_offered: str,
    expected_snoozed: str,
) -> None:
    """Offered reflections merge into What's been sent, dedupe linked jobs, and open discussion on tap."""
    _speak(app, locale, width)
    stub_check_ins(
        app,
        jobs=[
            _job(
                id="job-dup",
                topic=None,
                about=None,
                reach="seen",
                delivered_at="2026-07-19T10:00:00Z",
                seen_at="2026-07-19T12:00:00Z",
                message="Should be deduped against ins-shown",
                insight_id="ins-shown",
            ),
            _job(
                id="job-mid",
                topic=None,
                about=None,
                reach="sent",
                delivered_at="2026-07-18T10:00:00Z",
                message="Saudade de voltar ao esporte",
            ),
        ],
        reflections=[
            _reflection(
                id="ins-confirmed",
                state="confirmed",
                delivered_at="2026-07-20T15:00:00Z",
                rendered_text="Weekend resting and playing guitar.",
            ),
            _reflection(
                id="ins-shown",
                state="shown",
                delivered_at="2026-07-19T10:00:00Z",
                rendered_text="Returning to sports after a break.",
            ),
            _reflection(
                id="ins-snoozed",
                state="snoozed",
                delivered_at="2026-07-17T10:00:00Z",
                rendered_text="Notice how late work nights affect sleep.",
            ),
            # Unoffered / muted / rejected must never leak into What's been sent.
            _reflection(
                id="ins-queued",
                state="queued",
                delivered_at=None,
                rendered_text="Secret queued reflection.",
            ),
            _reflection(
                id="ins-dismissed",
                state="dismissed",
                delivered_at="2026-07-20T16:00:00Z",
                rendered_text="Never bring this muted topic up.",
            ),
            _reflection(
                id="ins-rejected",
                state="rejected",
                delivered_at="2026-07-20T17:00:00Z",
                rendered_text="Rejected pattern should stay hidden.",
            ),
        ],
    )
    app.api["/api/insights/ins-confirmed/discuss"] = {
        "session_id": "sess-refl-1",
        "opening_turn": {
            "id": 1,
            "session_id": "sess-refl-1",
            "role": "assistant",
            "modality": "text",
            "language": locale,
            "text": "When you look back at missing a quiet weekend playing guitar, what stands out?",
        },
    }
    app.api["/api/sessions/sess-refl-1"] = {
        "session": {"id": "sess-refl-1", "persona": "luna", "title": "Guitar weekend"},
        "turns": [
            {
                "id": 1,
                "session_id": "sess-refl-1",
                "role": "assistant",
                "modality": "text",
                "language": locale,
                "text": "When you look back at missing a quiet weekend playing guitar, what stands out?",
            },
        ],
    }

    open_check_ins(app)

    entries = app.page.locator("#past-check-ins .check-in-entry")
    expect(entries).to_have_count(4)
    snippets = app.page.locator("#past-check-ins .check-in-snippet")
    expect(snippets.nth(0)).to_have_text("Weekend resting and playing guitar.")
    expect(snippets.nth(1)).to_have_text("Returning to sports after a break.")
    expect(snippets.nth(2)).to_have_text("Saudade de voltar ao esporte")
    expect(snippets.nth(3)).to_have_text("Notice how late work nights affect sleep.")

    history = app.page.locator("#past-check-ins").text_content() or ""
    assert "Secret queued reflection." not in history
    assert "Never bring this muted topic up." not in history
    assert "Rejected pattern should stay hidden." not in history
    assert "Should be deduped against ins-shown" not in history
    assert SNAKE_CASE.search(history) is None, history

    leads = app.page.locator("#past-check-ins .check-in-meta-lead")
    statuses = app.page.locator(_PAST_STATUS)
    expect(leads.nth(0)).to_contain_text(expected_label)
    expect(statuses.nth(0)).to_have_text(expected_confirmed)
    expect(leads.nth(1)).to_contain_text(expected_label)
    expect(statuses.nth(1)).to_have_text(expected_offered)
    expect(leads.nth(3)).to_contain_text(expected_label)
    expect(statuses.nth(3)).to_have_text(expected_snoozed)
    _assert_each_part_fits(app, "#past-check-ins")

    # Tapping a past reflection starts a discussion via /api/insights/{id}/discuss.
    refl_btn = app.page.locator('#past-check-ins .check-in-entry-action[data-reflection-id="ins-confirmed"]')
    expect(refl_btn).to_be_visible()
    refl_btn.click()
    with app.page.expect_request("**/api/insights/ins-confirmed/discuss") as req:
        app.page.locator('.sheet.show [data-id="talk"]').click()
    assert req.value.method == "POST"
    expect(app.page.locator("#model-workspace")).to_be_hidden()
    expect(app.page.locator("#chat")).to_contain_text("playing guitar")


def test_past_check_ins_counts_merged_reflections_in_recent_7_and_full_history(
    app: AppHarness,
) -> None:
    """Merged reflections and check-ins share the 7-item cap and full-history count."""
    _speak(app, "en", 390)
    jobs = [
        _job(
            id=f"c-{idx}",
            topic=None,
            about=None,
            reach="sent",
            delivered_at=f"2026-07-{idx:02d}T10:00:00Z",
            message=f"Check-in {idx}",
        )
        for idx in range(1, 6)
    ]
    reflections = [
        _reflection(
            id=f"r-{idx}",
            state="confirmed",
            delivered_at=f"2026-07-{idx + 10:02d}T10:00:00Z",
            rendered_text=f"Reflection note {idx}",
        )
        for idx in range(1, 6)
    ]
    stub_check_ins(app, jobs=jobs, reflections=reflections)
    open_check_ins(app)

    expect(app.page.locator("#past-check-ins .check-in-entry")).to_have_count(7)
    expect(app.page.locator("#past-check-ins .check-in-snippet").first).to_have_text("Reflection note 5")
    toggle = app.page.locator("#past-check-ins .check-in-history-toggle")
    expect(toggle).to_have_text("See full history (10)")
    toggle.click()
    expect(app.page.locator("#past-check-ins .check-in-entry")).to_have_count(10)


@pytest.mark.parametrize("width", [320, 360, 414])
def test_upcoming_check_in_label_does_not_split_across_hyphen_on_phone(
    app: AppHarness, width: int
) -> None:
    """'Check-in' in Coming up stays on one line instead of breaking into 'Check-' / 'in'."""
    _speak(app, "en", width)
    stub_check_ins(app, jobs=[])
    app.api["/api/proactivity/jobs"] = {
        "jobs": [],
        "reflections": [],
        "upcoming": {
            "channel": "check_in",
            "due_at": "2026-12-29T12:00:00+00:00",
            "topic": None,
            "about": None,
            "scheduled": True,
        },
    }
    open_check_ins(app)
    when = app.page.locator(f"{_UPCOMING} .upcoming-when")
    expect(when).to_be_visible()
    expect(when).to_contain_text("Probably Tuesday")
    expect(when).to_contain_text("Check-in")
    _assert_each_part_fits(app, _UPCOMING)

    # Probe the exact right-edge width right after "Check-" (matching Android font metrics)
    # to prove "Check-in" wraps as one unit onto line 2 instead of splitting into "Check-" / "in".
    line_count = app.page.evaluate(
        """() => {
            const p = document.querySelector('#upcoming-check-in .upcoming-when');
            const fullText = p.textContent || '';
            const style = getComputedStyle(p);
            const canvas = document.createElement('canvas').getContext('2d');
            canvas.font = style.font || `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
            const cutIdx = fullText.indexOf('Check-in') + 'Check-'.length;
            const edgeWidth = Math.ceil(canvas.measureText(fullText.slice(0, cutIdx)).width) + 4;
            const prevWidth = p.style.width;
            p.style.width = `${edgeWidth}px`;
            const walker = document.createTreeWalker(p, NodeFilter.SHOW_TEXT);
            let node;
            let rects = -1;
            while ((node = walker.nextNode())) {
                const idx = node.textContent.indexOf('Check-in');
                if (idx >= 0) {
                    const range = document.createRange();
                    range.setStart(node, idx);
                    range.setEnd(node, idx + 'Check-in'.length);
                    rects = range.getClientRects().length;
                    break;
                }
            }
            p.style.width = prevWidth;
            return rects;
        }"""
    )
    assert line_count == 1, f"expected 'Check-in' on 1 line at edge width (viewport {width}px), got {line_count} rects"


@pytest.mark.parametrize("width", [320, 414])
def test_tapping_in_conversation_reflection_jumps_to_original_session_and_turn(
    app: AppHarness, width: int
) -> None:
    """In-conversation reflections display the spoken turn text and jump to that existing session & turn."""
    _speak(app, "es", width)
    spoken = (
        "Un día entero, entonces. Estos días ha salido varias veces, casi con las "
        "mismas palabras: descansar, dormir y tocar la guitarra sin plan."
    )
    stub_check_ins(
        app,
        jobs=[],
        reflections=[
            _reflection(
                id="ins-nico-151",
                state="confirmed",
                delivered_at="2026-12-26T03:56:50Z",
                rendered_text='Hace 4 días dijiste "But yeah, I miss guitar". Eso me recordó dos momentos.',
                delivery_session_id="sess-nico-1",
                delivery_turn_id=151,
                delivery_persona="nico",
                delivery_text=spoken,
            ),
        ],
    )
    app.api["/api/sessions/sess-nico-1"] = {
        "session": {"id": "sess-nico-1", "persona": "nico", "title": "Necesidad de un día a solas"},
        "turns": [
            {"id": 150, "session_id": "sess-nico-1", "role": "user", "modality": "voice", "language": "es", "text": "Sí, por lo menos un día entero sin compromisos."},
            {"id": 151, "session_id": "sess-nico-1", "role": "assistant", "modality": "voice", "language": "es", "text": spoken, "has_audio": True, "audio_duration_ms": 8400},
        ],
    }
    discuss_calls: list[str] = []
    app.page.on("request", lambda req: discuss_calls.append(req.url) if "/discuss" in req.url else None)

    open_check_ins(app)

    snippet = app.page.locator("#past-check-ins .check-in-snippet").first
    expect(snippet).to_have_text(spoken)
    assert "Hace 4 días dijiste" not in (app.page.locator("#past-check-ins").text_content() or "")
    lead = app.page.locator("#past-check-ins .check-in-meta-lead").first
    expect(lead).to_contain_text("Nico")
    # Status must not carry a stray leading CSS middot that dangles when wrapping on phones.
    before_content = app.page.evaluate(
        "() => getComputedStyle(document.querySelector('#past-check-ins .check-in-status'), '::before').content"
    )
    assert before_content in ("none", '""', "normal"), f"unexpected ::before on status: {before_content!r}"
    _assert_each_part_fits(app, "#past-check-ins")

    entry = app.page.locator('#past-check-ins .check-in-entry-action[data-reflection-id="ins-nico-151"]')
    with app.page.expect_request("**/api/sessions/sess-nico-1*"):
        entry.click()

    expect(app.page.locator("#model-workspace")).to_be_hidden()
    target_bubble = app.page.locator('#chat .msg[data-turn-id="151"]')
    expect(target_bubble).to_be_visible()
    expect(target_bubble).to_contain_text("Un día entero, entonces.")
    expect(target_bubble.locator("button.play-button")).to_be_visible()
    assert discuss_calls == [], f"must not create a new /discuss session for an in-conversation reflection: {discuss_calls}"


@pytest.mark.parametrize(
    ("locale", "width", "menu_label", "hold_label", "hands_free_label"),
    [
        ("en", 320, "Voice mode", "Hold to talk", "Hands-free"),
        ("es", 390, "Modo de voz", "Mantener para hablar", "Manos libres"),
        ("pt", 414, "Modo de voz", "Segurar para falar", "Mãos livres"),
    ],
)
def test_preferred_voice_mode_in_more_menu_defaults_to_hold_to_talk_and_persists(
    app: AppHarness,
    locale: str,
    width: int,
    menu_label: str,
    hold_label: str,
    hands_free_label: str,
) -> None:
    """More menu exposes Voice mode (default Hold to talk), lets user pick Hands-free, and persists."""
    _speak(app, locale, width)
    stub_check_ins(app)
    app.page.evaluate("() => localStorage.removeItem('therapy.voiceMode')")
    app.page.click("#more")
    row = app.page.locator('.sheet.show .opt[data-id="voice-mode"]')
    expect(row).to_be_visible()
    expect(row).to_contain_text(menu_label)
    expect(row).to_contain_text(hold_label)
    row.click()

    hf_opt = app.page.locator('.sheet.show .opt[data-id="hands-free"]')
    expect(hf_opt).to_be_visible()
    expect(hf_opt).to_contain_text(hands_free_label)
    hf_opt.click()

    assert app.page.evaluate("() => localStorage.getItem('therapy.voiceMode')") == "hands-free"
    # More menu reopens automatically with updated value.
    row_after = app.page.locator('.sheet.show .opt[data-id="voice-mode"]')
    expect(row_after).to_be_visible()
    expect(row_after).to_contain_text(hands_free_label)


def test_tapping_standalone_check_in_uses_preferred_voice_mode(app: AppHarness) -> None:
    """New check-in conversations open as voice in Hold to talk by default, or Hands-free when preferred."""
    _speak(app, "pt", 390)
    stub_check_ins(
        app,
        jobs=[
            _job(
                id="job-voice-mode",
                topic=None,
                about=None,
                reach="sent",
                delivered_at="2026-07-20T10:00:00Z",
                message="Saudade de voltar ao esporte",
            ),
        ],
    )
    app.api["/api/proactivity/jobs/job-voice-mode/discuss"] = {
        "session_id": "sess-voice-check-in",
        "opening_turn": {
            "id": 11,
            "session_id": "sess-voice-check-in",
            "role": "assistant",
            "modality": "voice",
            "language": "pt",
            "text": "Oi! Lembrei que você queria voltar ao esporte — como tem sido isso?",
            "has_audio": True,
            "audio_duration_ms": 4200,
        },
    }
    app.api["/api/sessions/sess-voice-check-in"] = {
        "session": {"id": "sess-voice-check-in", "persona": "luna", "title": "Voltar ao esporte"},
        "turns": [
            {
                "id": 11,
                "session_id": "sess-voice-check-in",
                "role": "assistant",
                "modality": "voice",
                "language": "pt",
                "text": "Oi! Lembrei que você queria voltar ao esporte — como tem sido isso?",
                "has_audio": True,
                "audio_duration_ms": 4200,
            },
        ],
    }

    # 1. Default mode (hold-to-talk): opens chat with voice bubble ready and hands-free OFF.
    app.page.evaluate("() => localStorage.removeItem('therapy.voiceMode')")
    open_check_ins(app)
    app.page.locator('#past-check-ins .check-in-entry-action[data-job-id="job-voice-mode"]').click()
    app.page.locator('.sheet.show [data-id="talk"]').click()
    expect(app.page.locator("#model-workspace")).to_be_hidden()
    bubble = app.page.locator('#chat .msg[data-turn-id="11"]')
    expect(bubble).to_be_visible()
    expect(bubble.locator("button.play-button")).to_be_visible()
    assert app.page.locator("#hands-free").get_attribute("aria-pressed") == "false"
    assert not app.page.locator("#composer").evaluate("el => el.classList.contains('typing')")

    # 2. Hands-free preferred: tapping opens session and activates hands-free mode.
    app.page.evaluate("() => localStorage.setItem('therapy.voiceMode', 'hands-free')")
    open_check_ins(app)
    app.page.locator('#past-check-ins .check-in-entry-action[data-job-id="job-voice-mode"]').click()
    app.page.locator('.sheet.show [data-id="talk"]').click()
    expect(app.page.locator("#model-workspace")).to_be_hidden()
    app.page.wait_for_function(
        "() => document.getElementById('hands-free')?.getAttribute('aria-pressed') === 'true'"
    )
    expect(app.page.locator("#focus-mode")).to_be_visible()


def assert_check_in_card_layout(app: AppHarness, locale: str, actions: list[str], start: str) -> None:
    _speak(app, locale, 390)
    stub_check_ins(app, messages=[_waiting(about="Sono" * 36), _waiting(id="m2", job_id="j2")])
    open_check_ins(app)
    cards = app.page.locator(_CARDS)
    expect(cards).to_have_count(2)
    assert cards.first.locator("button").all_text_contents() == actions
    assert cards.last.locator("button").all_text_contents() == [start, *actions[1:3]]
    for width in [*_PHONES, 1280]:
        app.page.set_viewport_size({"width": width, "height": 844})
        _assert_each_part_fits(app, _CARDS, ".check-in-actions", "#in-app-outreach")
        assert cards.first.evaluate(
            """card => {
              const text = card.querySelector('.reflection-text');
              const buttons = [...card.querySelectorAll('.check-in-actions button')];
              const textPx = parseFloat(getComputedStyle(text).fontSize);
              const okTargets = buttons.every(
                b => b.offsetHeight >= 44 && b.offsetWidth >= 44
                  && parseFloat(getComputedStyle(b).fontSize) < textPx
              );
              const compactDesktop = window.innerWidth < 1000
                || buttons.every(b => b.offsetWidth < b.parentElement.clientWidth * 0.5);
              const outreach = document.getElementById('in-app-outreach');
              const gapOk = parseFloat(getComputedStyle(outreach).marginTop) >= 12;
              return okTargets && compactDesktop && gapOk;
            }"""
        )


@pytest.mark.parametrize("action", ["snooze", "dismiss", "mute"])
def test_failed_check_in_action_retries_in_place(app: AppHarness, action: str) -> None:
    _speak(app, "en", 320)
    stub_check_ins(app, messages=[_waiting(about="Running")])
    path = "/api/proactivity/topics/suppress" if action == "mute" else f"/api/proactivity/in-app/m1/{action}"
    app.break_endpoint(path)
    open_check_ins(app)
    card = app.page.locator(_CARDS)
    with app.page.expect_request("**" + path):
        card.locator(f'[data-action="{action}"]').click(timeout=1500)
    retry = card.get_by_role("button", name="Try again")
    expect(retry).to_be_visible()
    app.repair_endpoint(path)
    app.api[path] = {}
    app.api["/api/proactivity/in-app/m1/dismiss"] = {}
    app.api["/api/proactivity/in-app"] = {"messages": []}
    with app.page.expect_request("**" + path) as request:
        retry.click()
    assert request.value.method == "POST"
    if action == "mute":
        assert request.value.post_data_json == {"topic": "Running"}
    expect(card).to_have_count(0)


def test_exact_check_in_outside_waiting_list_and_withdrawal(app: AppHarness) -> None:
    _speak(app, "en", 360)
    stub_check_ins(app, messages=[_waiting(about="Different topic")])
    app.api["/api/proactivity/jobs/older/message"] = _waiting(
        id="old", job_id="older", about="Running", state="seen", disposition="snoozed",
    )
    app.api["/api/proactivity/jobs/older/opened"] = {}
    with app.page.expect_request("**/api/proactivity/jobs/older/opened", timeout=4000):
        app.page.evaluate("location.hash = '#check-ins?job=older'")
    hero = app.page.locator(_CARDS).first
    expect(hero).to_contain_text("Running")
    expect(hero).to_be_in_viewport()
    assert hero.evaluate("""card => card.classList.contains("check-in-hero")
        && card.getBoundingClientRect().top < document.querySelector("#insights-heading").getBoundingClientRect().top""")
    expect(hero.get_by_role("button", name="Talk about this")).to_be_visible()
    app.break_endpoint("/api/proactivity/jobs/withdrawn/message", 404)
    app.page.evaluate("location.hash = '#check-ins?job=withdrawn'")
    expect(app.page.locator("#in-app-outreach")).to_contain_text("This check-in is no longer available")
    expect(app.page.locator("#in-app-outreach")).not_to_contain_text("Running")


@pytest.mark.parametrize("press", ["keyboard", "pointer", "pointer-space", "space-pointer", "space-outside", "space-enter"])
def test_tap_during_call_waits_for_release_without_dropping_peer(app: AppHarness, press: str) -> None:
    from tests.suites.dom.ramp_microphone import open_ramp_microphone
    from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate

    simulate_default_audio_rate(app, 16_000)
    open_ramp_microphone(app, "worklet", in_capture_context=True)
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.api["/api/proactivity/jobs/j1/message"] = _waiting(about="Guitar")
    app.api["/api/proactivity/jobs/j1/opened"] = {}
    app.start_conversation()
    app.drive("connected")
    app.open_channel()
    peer = app.peer_id()
    mic = app.page.locator("#mic")
    mic.hover()
    mic.focus()
    if press.startswith("pointer"):
        app.page.mouse.down()
    else:
        app.page.keyboard.down("Space")
    expect(mic).to_have_attribute("aria-pressed", "true")
    if press in {"space-pointer", "space-outside"}:
        app.page.mouse.down()
    elif press == "pointer-space":
        app.page.keyboard.down("Space")
    elif press == "space-enter":
        app.page.keyboard.down("Enter")
    app.page.evaluate("location.hash = '#check-ins?job=j1'")
    app.page.wait_for_timeout(350)
    expect(mic).to_be_focused()
    expect(app.page.locator(".sheet.show")).to_have_count(0)
    if press in {"space-pointer", "space-outside"}:
        if press == "space-outside":
            app.page.mouse.move(5, 5)
        app.page.mouse.up()
    elif press == "pointer-space":
        app.page.keyboard.up("Space")
    elif press == "space-enter":
        app.page.keyboard.up("Enter")
    if "-" in press:
        app.page.wait_for_timeout(100)
        expect(app.page.locator(".sheet.show")).to_have_count(0, timeout=500)
        expect(mic).to_be_focused()
        expect(mic).to_have_attribute("aria-pressed", "true")
    if press.startswith("pointer"):
        app.page.mouse.up()
    else:
        app.page.keyboard.up("Space")
    sheet = app.page.locator(".sheet.show")
    expect(sheet).to_contain_text("Guitar")
    expect(app.page.locator("#model-workspace")).to_be_hidden()
    sheet.get_by_role("button", name="Close").click()
    assert app.peer_id() == peer


def test_open_check_in_keeps_one_pending_action(app: AppHarness) -> None:
    _speak(app, "en", 320)
    stub_check_ins(app, messages=[_waiting()])
    path = "/api/proactivity/jobs/j1/discuss"
    app.hang(path)
    open_check_ins(app)
    card = app.page.locator(_CARDS)
    with app.page.expect_request("**" + path):
        card.get_by_role("button", name="Start talking").click()
    expect(card.locator("button:disabled")).to_have_count(3)
    app.answer_held(path, {"session_id": "talk", "opening_turn": {"has_audio": False}})
    expect(app.page.locator("#model-workspace")).to_be_hidden()


def test_active_sheet_is_not_displaced_by_check_in(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.api["/api/proactivity/jobs/j1/message"] = _waiting(about="Guitar")
    app.start_conversation(microphone_delivers=False)
    app.drive("connected")
    app.open_channel()
    app.page.click("#more")
    expect(app.page.locator(".sheet.show")).to_be_visible()
    app.page.evaluate("location.hash = '#check-ins?job=j1'")
    expect(app.page.get_by_text("Your check-in is in Reflections.")).to_be_visible()
    app.page.keyboard.press("Escape")
    expect(app.page.locator(".sheet.show")).to_have_count(0)
    expect(app.page.locator("#model-workspace")).to_be_hidden()
    open_check_ins(app)
    expect(app.page.locator(_CARDS).first).to_contain_text("Guitar")

def test_snoozing_a_call_preview_does_not_resurface_it_in_reflections(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.api["/api/proactivity/jobs/j1/message"] = _waiting(about="Guitar")
    app.api["/api/proactivity/jobs/j1/opened"] = {}
    app.api["/api/proactivity/in-app/m1/snooze"] = {}
    app.start_conversation(microphone_delivers=False)
    app.drive("connected")
    app.open_channel()
    with app.page.expect_request("**/jobs/j1/opened"):
        app.page.evaluate("location.hash = '#check-ins?job=j1'")
    with app.page.expect_response("**/m1/snooze"):
        app.page.locator('.sheet.show [data-id="snooze"]').click()
    open_check_ins(app)
    app.page.wait_for_function("workspaceLoadsInFlight === 0")
    expect(app.page.locator(_CARDS)).to_have_count(0, timeout=1000)


def test_tapped_job_does_not_wait_for_a_stalled_inbox(app: AppHarness) -> None:
    _speak(app, "en", 360)
    stub_check_ins(app)
    app.hang("/api/proactivity/in-app")
    app.api["/api/proactivity/jobs/j1/message"] = _waiting(about="Guitar")
    app.api["/api/proactivity/jobs/j1/opened"] = {}
    with app.page.expect_request("**/jobs/j1/opened", timeout=2500):
        app.page.evaluate("location.hash = '#check-ins?job=j1'")
    expect(app.page.locator(_CARDS)).to_contain_text("Guitar")
    app.answer_held("/api/proactivity/in-app", {"messages": [_waiting(about="Guitar")]})
    app.page.wait_for_function("workspaceLoadsInFlight === 0")
    expect(app.page.locator(_CARDS)).to_have_count(1)


def test_lock_during_call_preview_keeps_the_job_until_it_can_open(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    path = "/api/proactivity/jobs/j1/message"
    app.hang(path)
    app.api["/api/proactivity/jobs/j1/opened"] = {}
    app.start_conversation(microphone_delivers=False)
    app.drive("connected")
    app.open_channel()
    with app.page.expect_request("**/jobs/j1/message"):
        app.page.evaluate("location.hash = '#check-ins?job=j1'")
    app.page.evaluate("""() => {
        document.documentElement.classList.add("therapy-covered");
        document.dispatchEvent(new Event("therapy:covered"));
    }""")
    app.hung.discard(path)
    app.api[path] = _waiting(about="Guitar")
    with app.page.expect_response("**/jobs/j1/message"):
        app.answer_held(path, app.api[path])
    assert app.page.evaluate("location.hash") == "#check-ins?job=j1"
    expect(app.page.locator(".sheet.show")).to_have_count(0)
    app.page.evaluate("""() => {
        document.documentElement.classList.remove("therapy-covered");
        document.dispatchEvent(new Event("therapy:uncovered"));
    }""")
    expect(app.page.locator(".sheet.show")).to_contain_text("Guitar")
    assert app.page.evaluate("location.hash") == ""


def test_failed_call_preview_action_keeps_the_check_in_accessible(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.api["/api/proactivity/jobs/j1/message"] = _waiting(about="Guitar")
    app.api["/api/proactivity/jobs/j1/opened"] = {}
    app.break_endpoint("/api/proactivity/in-app/m1/snooze")
    app.start_conversation(microphone_delivers=False)
    app.drive("connected")
    app.open_channel()
    app.page.evaluate("location.hash = '#check-ins?job=j1'")
    app.page.locator('.sheet.show [data-id="snooze"]').click()
    sheet = app.page.locator(".sheet.show")
    expect(sheet.locator('[data-id="snooze"]')).to_contain_text("Try again", timeout=1800)
    expect(sheet).to_contain_text("Guitar")
    sheet.get_by_role("button", name="Close").click()
    open_check_ins(app)
    expect(app.page.locator(_CARDS)).to_contain_text("Guitar")


@pytest.mark.parametrize("inbox_result", ["stale", "unavailable"])
def test_withdrawn_link_during_stalled_inbox_cannot_be_revived(app: AppHarness, inbox_result: str) -> None:
    _speak(app, "en", 360)
    stub_check_ins(app)
    app.hang("/api/proactivity/in-app")
    app.break_endpoint("/api/proactivity/jobs/j1/message", 404)
    with app.page.expect_response("**/jobs/j1/message"):
        app.page.evaluate("location.hash = '#check-ins?job=j1'")
    inbox = app.page.locator("#in-app-outreach")
    expect(inbox).to_contain_text("This check-in is no longer available", timeout=1500)
    if inbox_result == "unavailable":
        [route] = app.held.pop("/api/proactivity/in-app")
        route.fulfill(status=503, json={})
    else:
        app.answer_held("/api/proactivity/in-app", {"messages": [_waiting(about="Guitar")]})
    app.page.wait_for_function("workspaceLoadsInFlight === 0")
    expect(inbox).to_contain_text("This check-in is no longer available")
    expect(inbox).not_to_contain_text("Guitar")


def test_snoozed_before_push_retry_is_available_in_history(app: AppHarness) -> None:
    _speak(app, "en", 320)
    stub_check_ins(app, jobs=[_job(
        state="retry", message_id="m1", disposition="snoozed", topic="Guitar",
        reach=None, delivered_at=None, result=None,
    )])
    open_check_ins(app)
    entry = app.page.locator('#past-check-ins [data-job-id="j1"]')
    expect(entry).to_contain_text("Guitar", timeout=1500)
    _assert_each_part_fits(
        app,
        "#past-check-ins",
        "#past-check-ins .check-in-entry-action",
        "#past-check-ins .check-in-meta",
    )
    entry.click()
    sheet = app.page.locator(".sheet.show")
    expect(sheet).to_contain_text("Guitar")
    expect(sheet.get_by_role("button", name="Talk about this")).to_be_visible()


_WAITED_NOT_SENT = {
    "en": "No notification was sent for this one. It waited for you here.",
    "es": "Esta vez no se envió ninguna notificación. El mensaje te esperó aquí.",
    "pt": "Nenhuma notificação foi enviada desta vez. A mensagem esperou por você aqui.",
}


def assert_past_check_in_status_pills_fit(app: AppHarness) -> None:
    """Long `waitedNotSent` status pills wrap inside their card across 320..1280 px in EN/ES/PT."""
    stub_check_ins(
        app,
        jobs=[
            _job(
                id="app-only",
                message_id="m-app-only",
                topic=None,
                about=None,
                reach="app_only",
                result={"in_app": 1},
                delivered_at="2026-12-31T18:00",
            ),
            _job(
                id="snoozed-wait",
                state="retry",
                message_id="m-snoozed",
                disposition="snoozed",
                topic="Guitar",
                reach=None,
                delivered_at=None,
                result=None,
                created_at="2026-12-30T18:00",
            ),
            _job(
                id="opened-short",
                message_id="m-opened",
                topic="Sleep",
                reach="opened",
                delivered_at="2026-12-29T18:00",
                opened_at="2026-12-29T18:10",
            ),
        ],
    )
    for locale, waited_label in _WAITED_NOT_SENT.items():
        _speak(app, locale, 390)
        open_check_ins(app)
        statuses = app.page.locator(_PAST_STATUS)
        expect(statuses).to_have_count(3, timeout=3000)
        labels = [text.strip() for text in statuses.all_text_contents()]
        assert labels == [waited_label, waited_label, _WORDS[locale]["statuses"][0]], (
            f"locale={locale}: unexpected status pills {labels!r}"
        )
        for width in [*_PHONES, 1280]:
            app.page.set_viewport_size({"width": width, "height": 844})
            _assert_each_part_fits(
                app,
                _PAST_CARD,
                "#past-check-ins",
                "#past-check-ins .check-in-entry-action",
                "#past-check-ins .check-in-meta",
            )
            issues = app.page.evaluate(
                """(vw) => {
                  const problems = [];
                  const past = document.getElementById("past-check-ins");
                  if (past.scrollWidth > past.clientWidth + 1) {
                    problems.push(`#past-check-ins horizontal overflow ${past.scrollWidth}>${past.clientWidth}`);
                  }
                  if (document.documentElement.scrollWidth > vw + 1) {
                    problems.push(`document horizontal overflow ${document.documentElement.scrollWidth}>${vw}`);
                  }
                  for (const entry of past.querySelectorAll(".check-in-entry-action")) {
                    const entryBox = entry.getBoundingClientRect();
                    const meta = entry.querySelector(".check-in-meta");
                    const status = entry.querySelector(".check-in-status");
                    const metaBox = meta.getBoundingClientRect();
                    const statusBox = status.getBoundingClientRect();
                    if (statusBox.left < metaBox.left - 1 || statusBox.right > metaBox.right + 1) {
                      problems.push(`status escapes meta: ${statusBox.left}..${statusBox.right} vs ${metaBox.left}..${metaBox.right}`);
                    }
                    // Reserve the right chevron gutter (padding-inline-end: 1.75rem).
                    if (statusBox.right > entryBox.right - 20) {
                      problems.push(`status encroaches chevron: ${statusBox.right} > ${entryBox.right - 20}`);
                    }
                    if (statusBox.right > vw + 1 || statusBox.left < -1) {
                      problems.push(`status escapes viewport ${vw}: ${statusBox.left}..${statusBox.right}`);
                    }
                    if (status.scrollWidth > status.clientWidth + 1) {
                      problems.push(`status clips text: ${status.scrollWidth}>${status.clientWidth}`);
                    }
                  }
                  return problems;
                }""",
                width,
            )
            assert issues == [], f"locale={locale} width={width}: {issues}"


def test_past_check_in_waited_status_pill_wraps_inside_card(app: AppHarness) -> None:
    assert_past_check_in_status_pills_fit(app)


def test_failed_history_preview_retries_the_same_action(app: AppHarness) -> None:
    _speak(app, "en", 320)
    stub_check_ins(app, jobs=[_job(message_id="m1", topic="Guitar")])
    path = "/api/proactivity/in-app/m1/snooze"
    app.break_endpoint(path)
    open_check_ins(app)
    app.page.locator('#past-check-ins [data-job-id="j1"]').click()
    sheet = app.page.locator(".sheet.show")
    action = sheet.locator('[data-id="snooze"]')
    action.click()
    expect(action).to_contain_text("Try again", timeout=1800)
    expect(sheet).to_contain_text("Guitar")
    app.repair_endpoint(path)
    app.api[path] = {}
    with app.page.expect_request("**" + path) as request:
        action.click()
    assert request.value.method == "POST"
    expect(sheet).to_have_count(0)


def test_topic_mute_completes_if_it_already_withdrew_the_card(app: AppHarness) -> None:
    _speak(app, "en", 320)
    stub_check_ins(app, messages=[_waiting(about="Running")])
    app.api["/api/proactivity/topics/suppress"] = {"cancelled": 1}
    app.break_endpoint("/api/proactivity/in-app/m1/dismiss", 404)
    open_check_ins(app)
    app.api["/api/proactivity/in-app"] = {"messages": []}
    with app.page.expect_request("**/topics/suppress"):
        app.page.locator(_CARDS).get_by_role("button", name="Not this topic").click()
    expect(app.page.locator(_CARDS)).to_have_count(0, timeout=1500)


@pytest.mark.parametrize("action", ["snooze", "dismiss", "talk"])
def test_failed_action_during_hold_reopens_retry_after_release(app: AppHarness, action: str) -> None:
    from tests.suites.dom.ramp_microphone import open_ramp_microphone
    from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate

    simulate_default_audio_rate(app, 16_000)
    open_ramp_microphone(app, "worklet", in_capture_context=True)
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.api["/api/proactivity/jobs/j1/message"] = _waiting(about="Guitar")
    app.api["/api/proactivity/jobs/j1/opened"] = {}
    path = "/api/proactivity/jobs/j1/discuss" if action == "talk" else f"/api/proactivity/in-app/m1/{action}"
    app.hang(path)
    app.start_conversation()
    app.drive("connected")
    app.open_channel()
    peer = app.peer_id()
    app.page.evaluate("location.hash = '#check-ins?job=j1'")
    sheet = app.page.locator(".sheet.show")
    button = sheet.locator(f'[data-id="{action}"]')
    with app.page.expect_request("**" + path):
        button.click()
    mic = app.page.locator("#mic")
    mic.focus()
    app.page.keyboard.down("Space")
    expect(mic).to_have_attribute("aria-pressed", "true")
    with app.page.expect_response("**" + path):
        [route] = app.held.pop(path)
        route.fulfill(status=503, json={})
    app.page.wait_for_timeout(150)
    expect(mic).to_be_focused()
    expect(mic).to_have_attribute("aria-pressed", "true")
    expect(sheet).to_have_count(0)
    app.page.keyboard.up("Space")
    expect(button).to_contain_text("Try again", timeout=1800)
    expect(sheet).to_contain_text("Guitar")
    expect(button).to_be_focused()
    assert app.peer_id() == peer
