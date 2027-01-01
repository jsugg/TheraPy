"""Every way to an error text goes through the quiet repair first.

2026-12-23: a replaced voice process closed the channel, and the outage banner stood before
the first new attempt. One handler said so on purpose, past the rule the rest of the app
kept, and the owner remembered it as repaired long ago.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_voice_turn_terminal_disposition import (
    _capture_turn,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]

_WATCH = """() => {
    window.__states = [];
    Transport.subscribe(state => window.__states.push(state));
}"""
_OPEN = "id => document.dispatchEvent(new CustomEvent('therapy:session-open', {detail: {sessionId: id}}))"
_NEW = "() => document.dispatchEvent(new CustomEvent('therapy:session-new'))"


_MEMORY_PAGE: dict[str, dict[str, object]] = {
    "/api/graph": {"nodes": [{
        "id": 7, "type": "entity", "statement": "I have a brother", "status": "confirmed",
        "first_seen": "2026-12-01", "last_seen": "2026-12-20",
    }], "edges": []},
    "/api/research": {"documents": []},
    "/api/proactivity": {"channels": []},
    "/api/proactivity/in-app": {"messages": [], "devices": 0},
    "/api/proactivity/digests": {"digests": []},
    "/api/proactivity/jobs": {"jobs": []},
    "/api/sessions": {"sessions": []},
}


def _repair_s(app: AppHarness) -> int:
    return int(app.page.evaluate("() => Reconnect.SERVER_REPAIR_MS")) // 1000


def _drop(state: str) -> Callable[[AppHarness], None]:
    return lambda app: app.drive(state)


def _close_channel(app: AppHarness) -> None:
    app.page.evaluate("() => channel.close()")


def _then(script: str, *args: str) -> Callable[[AppHarness], None]:
    def act(app: AppHarness) -> None:
        app.drive("failed")
        app.let_attempts_run(3)
        app.page.evaluate(script, *args)

    return act


@pytest.mark.parametrize(
    "happens",
    [
        pytest.param(_close_channel, id="channel-closed"),
        pytest.param(_drop("failed"), id="peer-failed"),
        pytest.param(_drop("closed"), id="peer-closed"),
        pytest.param(_drop("disconnected"), id="peer-disconnected"),
        pytest.param(_then(_OPEN, "another"), id="i-open-another-conversation"),
        pytest.param(_then(_NEW), id="i-start-a-new-one"),
        pytest.param(_then("() => document.getElementById('connect').click()"), id="i-press-connect"),
    ],
)
def test_a_lost_connection_is_repaired_before_it_is_called_lost(
    app: AppHarness, happens: Callable[[AppHarness], None],
) -> None:
    """Mutations: call a drop nobody repairs at that moment a failure -> RED when I act; and end
    the recovery as the channel closes too, as it was -> RED for the closed channel."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate(_WATCH)
    app.break_endpoint("/api/offer")
    app.break_endpoint("/api/sessions/another")
    app.hang("/api/voice/disconnect")

    happens(app)
    for _ in range(30):
        assert not app.banner_visible
        app.let_attempts_run(2)

    assert "failed" not in app.page.evaluate("() => window.__states")
    failed = app.page.evaluate("() => I18n.t('connectionFailed')")
    assert app.page.locator("#status").text_content() != failed
    assert app.page.locator(".toast").count() == 0


def test_the_conversation_list_is_read_again_before_it_says_it_cannot_be_read(app: AppHarness) -> None:
    """It used to put the server's own error in place of the rows. Mutation: that again -> RED."""
    rows = app.page.locator("#session-list .session-row")
    app.api["/api/sessions"] = {"sessions": [{
        "id": "one", "title": "Yesterday", "started_at": "2026-12-22T10:00:00Z", "ended_at": None,
        "pinned": False, "turn_count": 2,
    }]}
    app.break_endpoint("/api/sessions")
    app.page.evaluate("() => { void Sessions.open(); }")
    note = app.page.locator("#session-list .sessions-empty")
    app.let_attempts_run(_repair_s(app) - 10)
    assert note.count() == 0, note.all_text_contents()
    app.let_attempts_run(20)
    assert note.all_text_contents() == [app.page.evaluate("() => I18n.t('connectionFailed')")]

    app.repair_endpoint("/api/sessions")
    app.let_attempts_run(6)
    assert (note.count(), rows.count()) == (0, 1)


def test_the_memory_page_is_read_again_before_it_says_an_error(app: AppHarness) -> None:
    """A screen reader heard "error: Request failed (503)", and the page stayed empty.
    Mutation: say it at the first failure -> RED."""
    status = app.page.locator("#status")
    app.api.update(_MEMORY_PAGE)
    app.break_endpoint("/api/graph")
    app.page.evaluate("() => { graphPayload = null; setWorkspaceVisible(true); }")
    app.let_attempts_run(_repair_s(app) - 10)
    assert "error" not in (status.text_content() or "")
    app.let_attempts_run(20)
    assert "error" in (status.text_content() or "")

    app.repair_endpoint("/api/graph")
    app.let_attempts_run(6)
    assert app.page.evaluate("() => graphPayload !== null")
    assert "error" not in (status.text_content() or ""), "the text stayed"


def test_what_i_have_open_on_the_memory_page_stays_while_the_rest_is_read_again(app: AppHarness) -> None:
    """The memories came and the documents did not. Mutation: read all of it again -> RED,
    the list is built anew under my finger every five seconds."""
    app.api.update(_MEMORY_PAGE)
    app.break_endpoint("/api/research")
    app.page.evaluate("() => setWorkspaceVisible(true)")
    app.page.wait_for_function("() => document.querySelector('#model-nodes .model-item')")
    app.page.evaluate("() => { document.querySelector('#model-nodes .model-item').dataset.mine = 'open'; }")
    app.let_attempts_run(20)
    app.repair_endpoint("/api/research")
    app.let_attempts_run(6)
    assert app.page.evaluate("() => document.getElementById('stored-counts').textContent.length") > 0
    assert app.page.locator("#model-nodes [data-mine=open]").count() == 1


def test_a_change_that_was_saved_is_not_called_failed_for_the_list_that_follows(app: AppHarness) -> None:
    """Forgotten on the server; only the list could not be read again after it.
    Mutation: let the read's failure out -> RED, "That memory was not
    forgotten"."""
    app.api.update(_MEMORY_PAGE)
    app.api["/api/graph/nodes/7"] = {}
    app.page.evaluate("() => setWorkspaceVisible(true)")
    app.page.wait_for_function("() => graphPayload.nodes.length === 1")
    app.break_endpoint("/api/graph")
    asked: list[str] = []
    app.page.on("request", lambda request: asked.append(f"{request.method} {request.url}"))
    app.page.evaluate("() => deferClaimMutation('node', graphPayload.nodes[0], 'delete')")
    said: set[str] = set()
    for _ in range(12):
        app.let_attempts_run(1)
        said.update(app.page.locator(".toast").all_text_contents())
    assert [call for call in asked if call.startswith("DELETE")], asked
    failed = app.page.evaluate("() => I18n.t('forgetFailed')")
    assert not [text for text in said if failed in text], said


def test_a_message_whose_conversation_is_not_named_yet_keeps_its_dots(app: AppHarness) -> None:
    """The server holds it and nothing says which conversation it opened.
    Mutation: call it unanswered at once -> RED."""
    turn_id = _capture_turn(app, session_id="session-durable")
    app.page.evaluate("""(turn) => {
        api = async () => { throw new Error("away"); };
        const entry = audioTurnOutbox.get(turn);
        openSessionId = null;
        entry.ownershipToken = "opening";
    }""", turn_id)
    app.receive({
        "type": "audio_turn_ack", "turn_id": turn_id, "session_id": "session-durable",
        "status": "accepted", "acceptance": "durable_audio",
    })
    app.page.evaluate("(turn) => { pendingDurableAudioTurns.get(turn).sessionId = null; }", turn_id)
    told = app.page.locator("#chat [data-voice-retryable] button")
    app.let_attempts_run(_repair_s(app) - 30)
    assert told.count() == 0
    app.let_attempts_run(80)
    assert told.count() == 1, "it waits for ever in silence"


_STATIC = Path(__file__).resolve().parents[3] / "src" / "therapy" / "server" / "static"
#: They have texts of their own, before there is an app to repair anything.
_NOT_READ = {"ui/account-gate.js", "ui/signin.js"}

# Why a text about a fault may stand on the screen.
_GAVE_UP = "the app tried everything it can first"
_PERSON = "only the person can put it right, or say again what was never recorded"
_OWN = "the person's own action, which is not repeated behind their back"
_LAST_WORD = "the server's last word: asking again gives the same"
_NO_FAULT = "a choice, a setting, or an error only the code reads"
_KEPT = "drawn again as it stood"
_CRISIS = "the phone's own numbers stand there, and must not change under a finger"

_CLIENTS: dict[str, tuple[str, str]] = {
    "refreshConnectLabel": (_GAVE_UP, "connectionFailed"),
    "showTranscriptRetry": (_GAVE_UP, "couldNotLoad"),
    "keepReadingConversation": (_GAVE_UP, "showTranscriptRetry"),
    "readConversation": (_LAST_WORD, "showTranscriptRetry"),
    "Transport.subscribe": (_GAVE_UP, "connectionFailed"),
    "transport-retry": (_NO_FAULT, "network-banner"),
    "loadWorkspace": (_GAVE_UP, "error.message"),
    "tryAudioTurnAgain": (_GAVE_UP, "settleUndeliveredAudioTurn"),
    "settleUndeliveredAudioTurn": (_GAVE_UP, "drawUndeliveredAudioTurn"),
    "drawUndeliveredAudioTurn": (
        _GAVE_UP, "voiceMessageNotAnswered voiceMessageNotDelivered voiceMessageRetrySend",
    ),
    "ensurePendingAudioTurnBubble": (_KEPT, "drawUndeliveredAudioTurn"),
    "settleDurableAudioOutcome": (
        _LAST_WORD, "voiceMessageNotAnswered voiceMessageUnheard voiceReplyAudioFailed",
    ),
    "AUDIO_TURN_REFUSAL_NOTES": (_LAST_WORD, "voiceMessageTooLong voiceMessageUnsupportedRate"),
    "settleRejectedAudioTurn": (_LAST_WORD, "voiceMessageUnheard"),
    "onmessage": (_LAST_WORD, "settleRejectedAudioTurn settleUndeliveredAudioTurn"),
    "runConversationSwitch": (_LAST_WORD, "connectionFailed"),
    "showAudioTurnStorageFullNotice": (_PERSON, "voiceStorageFull voiceStorageLow"),
    "startAudioTurnCapture": (_PERSON, "showAudioTurnStorageFullNotice"),
    "showAudioTurnRecoveryUnavailableNotice": (_GAVE_UP, "voiceRecoveryUnavailable"),
    "ensureAudioTurnAdmissionNotice": (
        _GAVE_UP, "showAudioTurnRecoveryUnavailableNotice showAudioTurnStorageFullNotice",
    ),
    "admission": (_PERSON, "showAudioTurnRecoveryUnavailableNotice"),
    "keepUncertainCapture": (_PERSON, "showAudioTurnCaptureFailedNotice"),
    "therapy:voice-end": (_PERSON, "showAudioTurnCaptureFailedNotice"),
    "drawUnsentAudioTurnDraft": (
        _PERSON, "voiceMessageCaptureUnconfirmed voiceMessageUnsent voiceMessageUnsentStale",
    ),
    "discardUnsentAudioTurnDraft": (_OWN, "voiceMessageUnsentDiscardFailed"),
    "discardUndeliveredAudioTurn": (_OWN, "voiceMessageUnsentDiscardFailed"),
    "endConversation": (_OWN, "requestFailed"),
    "deferClaimMutation": (_OWN, "forgetFailed reportFailure"),
    "expandClaim": (_OWN, "requestFailed"),
    "renderBoundaries": (_OWN, "removeBoundaryDesc reportFailure"),
    "renderPastCheckIns": (_OWN, "reportFailure"),
    "act": (_OWN, "requestFailed"),
    "renderUpcoming": (_OWN, "reportFailure"),
    "renderMutedTopics": (_OWN, "reportFailure"),
    "reportResearchEditFailure": (_OWN, "reportFailure researchEditBoundary researchEditFailed"),
    "openResearchEditor": (_OWN, "reportResearchEditFailure reportResearchEditFailure"),
    "loadResearchDocuments": (_OWN, "reportFailure reportFailure"),
    "boundary-form": (
        _OWN, "error.message error.message error.message neverStorePreviewDesc neverStorePreviewDesc_one "
        "neverStorePreviewDocsDesc neverStorePreviewDocsDesc_one neverStorePreviewMixedDesc "
        "neverStoreUnverifiedDesc reportFailure requestFailed",
    ),
    "reportDestructiveError": (_OWN, "destructiveDrainBusy error.message requestFailed"),
    "data-restore": (_OWN, "reportDestructiveError"),
    "confirmDeletion": (_OWN, "reportDestructiveError"),
}
_FAULT_TEXTS: dict[str, dict[str, tuple[str, str]]] = {
    "capture-v62/app.js": {
        **_CLIENTS,
        "settleKeptPublication": (_LAST_WORD, "settleUndeliveredAudioTurn"),
        "isDeletedConversationError": (_NO_FAULT, "error.message"),
        "showAudioTurnCaptureFailedNotice": (_PERSON, "voiceCaptureFailed voiceCaptureFailed"),
        "setupAudioCapture": (_PERSON, "showAudioTurnCaptureFailedNotice"),
        "coldLedgerMicrophone": (
            _PERSON, "microphoneNoAudio microphoneNoAudio showAudioTurnCaptureFailedNotice",
        ),
        "handleCaptureGraphFailure": (_PERSON, "showAudioTurnCaptureFailedNotice"),
        "holdDockInput": (
            _PERSON, "showAudioTurnCaptureFailedNotice showAudioTurnPressStillHeldNotice "
            "showAudioTurnStorageFullNotice",
        ),
        "abandonHeldPress": (_PERSON, "showAudioTurnCaptureFailedNotice"),
        "beginVoiceAdmission": (
            _PERSON, "showAudioTurnCaptureFailedNotice showAudioTurnStorageFullNotice",
        ),
        "endPendingVoiceAdmission": (_PERSON, "showAudioTurnCaptureFailedNotice"),
        "applyNativeInput": (_PERSON, "showAudioTurnStorageFullNotice"),
        "admitNativeGesture": (
            _PERSON, "showAudioTurnRecoveryUnavailableNotice showAudioTurnStorageFullNotice",
        ),
        "tellCaptureFailure": (
            _PERSON, "showAudioTurnCaptureFailedNotice showAudioTurnCaptureFailedNotice",
        ),
        "applyCaptureEffect": (
            _PERSON, "settleRejectedAudioTurn showAudioTurnNoSoundNotice voiceCaptureMemoryOnly",
        ),
        "chooseConversationStyle": (_OWN, "requestFailed"),
        "openMoreSheet": (_OWN, "notificationsBlockedDesc requestFailed"),
        # A never-remember rule and a muted topic are each removed with the same warning and undo.
        "renderBoundaries": (_OWN, "removeBoundaryDesc removeBoundaryDesc reportFailure reportFailure"),
        "uploadVoiceSegment": (_PERSON, "showAudioTurnStorageFullNotice"),
        "postStitchedRecordingStatus": (
            _PERSON, "showAudioTurnStorageFullNotice showAudioTurnStorageFullNotice",
        ),
        "visibilitychange": (_PERSON, "handsFreeBackgroundStopped voiceRecordingInterruptedDraft"),
    },
    "app.js": {
        **_CLIENTS,
        "showAudioTurnCaptureFailedNotice": (_PERSON, "voiceCaptureFailed"),
        "watchForFirstCapturePcm": (
            _PERSON, "microphoneNoAudio microphoneNoAudio showAudioTurnCaptureFailedNotice voiceCaptureFailed",
        ),
        "failCapturedGesture": (_PERSON, "showAudioTurnCaptureFailedNotice"),
        "settleCaptureRecovery": (_PERSON, "showAudioTurnCaptureFailedNotice"),
        "beginVoiceAdmission": (_PERSON, "showAudioTurnStorageFullNotice"),
        "usableRecoveryBounds": (_NO_FAULT, "error.message"),
    },
    "companion.js": {
        "OUTAGES": (
            _GAVE_UP, "offlineBanner outageCallsBlocked outageMicrophoneDenied outageServerUnreachable",
        ),
        "UNNAMED_OUTAGE": (_GAVE_UP, "connectionLost"),
        "renderTransport": (_GAVE_UP, "network-banner"),
        "MICROPHONE_PROBLEMS": (_PERSON, "microphoneNoAudio microphoneNotReady microphoneNotRecorded"),
        "renderMicrophoneNotice": (_PERSON, "microphoneMissing tryAgainNow"),
    },
    "ui/reconnect.js": {"schedule": (_GAVE_UP, "gaveUp:true")},
    "ui/answer-ownership.js": {
        "appendReplyRetry": (_GAVE_UP, "tryAgainNow"),
        "tell": (_GAVE_UP, "tryAgainNow voiceAudioRetry voiceRecordingRetry"),
        "noteDurableVoiceMiss": (_GAVE_UP, "markDurableVoiceRetryable"),
        "markDurableVoiceRetryable": (_GAVE_UP, "tryAgainNow voiceMessageNotAnswered"),
        "loadOlderTranscript": (_GAVE_UP, "connectionFailed"),
        "reconcileDurableVoiceIntakeHistory": (_LAST_WORD, "settleDurableAudioOutcome voiceReplyAudioFailed"),
        "applyVoiceIntakeOutcome": (_LAST_WORD, "settleDurableAudioOutcome"),
    },
    "ui/sessions.js": {
        "refresh": (_GAVE_UP, "connectionFailed"),
        "finish": (_OWN, "renameFailed"),
        "pinSession": (_OWN, "requestFailed"),
        "openDeleteSheet": (_NO_FAULT, "deleteAndForgetDesc"),
        "softDelete": (_OWN, "reportFailure"),
        "deleteNow": (_OWN, "deleteFailed"),
        "finalizeSession": (_OWN, "endFailed"),
    },
    "ui/crisis-resources.js": {
        "showStatus": (_OWN, "crisisSaveFailed"),
        "refresh": (_CRISIS, "crisisLoadFailed"),
    },
    "ui/profile.js": {
        "profileForm": (_OWN, "requestFailed"),
        "choose": (_OWN, "requestFailed"),
        "celebration": (_OWN, "requestFailed"),
    },
    "ui/memory.js": {
        "act": (_OWN, "reportFailure"),
        "actionButtons": (_OWN, "tryAgainNow"),
        "previewCheckIn": (_OWN, "tryAgainNow"),
        "loadSection": ("retry just the unavailable Reflections section", "tryAgainNow"),
        "PUSH_STATE_KEYS": (
            _NO_FAULT, "pushStateBlocked pushStateUnavailable pushStateUnavailable pushStateUnavailable",
        ),
        "makeBtn": (_OWN, "reportFailure"),
        "renderReflectionControls": (_OWN, "reportFailure"),
        "bindPushSettings": (
            _OWN, "pushBlocked pushBlockedConsequence pushStateUnavailable pushStateUnavailable "
            "pushUnavailable pushUnsupportedConsequence requestFailed",
        ),
    },
    "ui/app-update.js": {
        "offerUpdate": (_OWN, "reportFailure"),
        "failed": (_OWN, "requestFailed"),
        "updateFailed": (_OWN, "updateRetryNotice"),
    },
    "ui/conversation-settings.js": {
        "FIXED": (_NO_FAULT, "memorySearchUnavailable voiceSpeedUnavailable"),
        "save": (_OWN, "requestFailed"),
    },
    "ui/owner-accounts.js": {"run": (_OWN, "requestFailed")},
    "ui/toast.js": {
        "Toast": (_NO_FAULT, "reportFailure"),
        "reportFailure": (_OWN, "requestFailed"),
    },
    "capture-v62/capture-graph.js": {"": (_NO_FAULT, "error.message error.message error.message")},
    "capture-v61/mic-capture-worker.js": {
        "fail": (_NO_FAULT, "error.message"), "recover": (_NO_FAULT, "error.message"),
    },
    "mic-capture-worker.js": {"fail": (_NO_FAULT, "error.message")},
}

_SPEAKS_OF_A_FAULT = re.compile(
    r"couldn.t|could not|cannot|can.t|didn.t|did not|fail|try again|unavailable|isn.t|is not|lost|wrong|block"
    r"|stopped|error|\bnot (?:saved|recorded|sent|deleted|renamed|forgotten)|never reached|my side|offline|paused",
    re.IGNORECASE,
)
#: Whoever calls one of these decides that the text comes now.
_SHOWS_IT = re.compile(
    r"(?<!\w)(?:showTranscriptRetry|showAudioTurn\w+Notice|drawUndeliveredAudioTurn|settleUndeliveredAudioTurn"
    r"|settleDurableAudioOutcome|settleRejectedAudioTurn|markDurableVoiceRetryable|reportResearchEditFailure"
    r"|reportDestructiveError|reportFailure)(?!\w)"
)
_NAMED = re.compile(
    r"\s*(?:async )?function (\w+)|\s*(?:const|let) (\w+) = (?:async )?(?:\([^)]*\)|\w+) =>"
    r"|\s*(?:const|let) ([A-Z_]+) = |\s*(?:const|let) (coldLedgerMicrophone) = |\s*\$\(\"([\w-]+)\"\)\??\.addEventListener"
    r"|\s*(Transport\.subscribe)|\s*document\.addEventListener\(\"([\w:-]+)\"|\s*\w+\.(on\w+) = |\s*window\.(Toast) = "
)


def _fault_texts() -> set[str]:
    keys: set[str] = set()
    for name in ("ui/i18n.js", "capture-v62/i18n.js"):
        source = (_STATIC / name).read_text()
        english = source[source.index("en:"):source.index("\n    es:")]
        for key, text in re.findall(r'^\s+(\w+):\s*"((?:[^"\\]|\\.)*)"', english, re.MULTILINE):
            if _SPEAKS_OF_A_FAULT.search(text):
                keys.add(key)
    return keys


def _named_around(lines: list[str], at: int) -> str:
    """The innermost function or handler that line stands in."""
    depth = len(lines[at]) - len(lines[at].lstrip()) + 1
    for line in reversed(lines[: at + 1]):
        indent = len(line) - len(line.lstrip())
        if line.strip() and not line.lstrip().startswith("}") and indent < depth:
            depth = indent
            if named := _NAMED.match(line):
                return next(name for name in named.groups() if name)
    return ""


def _faults_told_in(source: str, texts: set[str]) -> dict[str, Counter[str]]:
    lines = source.splitlines()
    found: dict[str, Counter[str]] = defaultdict(Counter)
    for at, line in enumerate(lines):
        code = re.sub(r"^\s*(?:/?\*|//).*|\s// .*", "", line)
        if re.match(r"\s*(?:async )?function ", code):
            continue
        told = [key for key in re.findall(r'["`]([\w-]+)["`]', code) if key in texts | {"network-banner"}]
        told += _SHOWS_IT.findall(code)
        told += ["gaveUp:true"] * len(re.findall(r"gaveUp: true", code))
        if "console." not in code:
            told += ["error.message"] * len(re.findall(r"\berr(?:or)?\??\.message|String\(err(?:or)?\b", code))
        if told:
            found[_named_around(lines, at)].update(told)
    return found


def test_a_failure_is_told_only_from_these_places_and_the_banner_only_at_the_end(app: AppHarness) -> None:
    """The one check for every new way to an error text, in the served client and the older one.

    A new place, or one more in a place that is here: let `Reconnect` or `Reconnect.patience`
    repair it first, then write down here why the text may come. The banner has one gate,
    whatever a handler reports: `Reconnect` gave up, or only the person can put it right.

    Mutations: a second way to the banner in the transport; a new text; one more text or call
    that shows one, in either client; a handler that declares the app gave up -> RED.
    """
    early = app.page.evaluate("""() => {
        const told = [];
        const causes = [null, ...Object.values(Transport.CAUSES)];
        for (const peer of [null, "new", "connecting", "checking", "connected", "completed", "disconnected",
            "failed", "closed", "unheard-of"]) {
            for (const channel of [null, "connecting", "open", "closing", "closed"]) {
                for (const recovering of [true, false]) {
                    for (const cause of causes.filter(cause => !cause?.startsWith("microphone_"))) {
                        Transport.observe({online: true, gaveUp: false, peer, channel, recovering, cause});
                        if (Transport.state === "failed") told.push({peer, channel, recovering, cause});
                    }
                }
            }
        }
        return told;
    }""")
    assert early == [], "the banner stands while the app has not given up"

    assert_client_failure_registry()


def assert_client_failure_registry() -> None:
    texts = _fault_texts()
    assert len(texts) > 50, "the texts were not found"
    differs: list[str] = []
    for path in sorted(_STATIC.rglob("*.js")):
        name = path.relative_to(_STATIC).as_posix()
        if path.name == "i18n.js" or name in _NOT_READ:
            continue
        found = _faults_told_in(path.read_text(), texts)
        known = {place: Counter(what.split()) for place, (_, what) in _FAULT_TEXTS.get(name, {}).items()}
        for place in sorted(found.keys() | known.keys()):
            here, listed = found.get(place, Counter[str]()), known.get(place, Counter[str]())
            new, gone = here - listed, listed - here
            if new or gone:
                differs.append(f"{name} {place or '(top)'}: new {sorted(new.elements())}, gone {sorted(gone.elements())}")
    assert differs == [], "\n".join(differs)
