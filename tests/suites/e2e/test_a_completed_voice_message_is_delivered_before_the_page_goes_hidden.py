"""AC-10 completed-turn hidden flush, acknowledgement, and durable drain."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import cast

import pytest
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.voice_helpers import (
    SPOKEN_PHRASES,
    capture_turn_ids,
    current_session_id,
    open_empty_conversation,
    play_spoken_fixture,
    press_held_utterance,
    received,
    release_held_utterance,
    session_turns_or_unmaterialized,
    voice_gestures,
    voice_visibility_events,
)
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.page_waits import wait_for_async_predicate

pytestmark = pytest.mark.e2e

_ACK_WINDOW_MS = 12_000
_STORE_WINDOW_MS = 5_000
_SERVER_WINDOW_S = 120.0

_INSTALL_STORE_READER = r"""
() => {
  window.__ac10StoreObservation = null;
  window.__ac10ReadStores = async (turnId) => {
    const result = {
      observedAt: performance.now(),
      opened: false,
      version: null,
      storeNames: [],
      readableStores: [],
      turnIds: [],
      partialIds: [],
      checkpointIds: [],
      checkpointPcmIds: [],
      client: null,
      error: null,
    };
    if (!window.indexedDB) {
      result.error = "IndexedDB unavailable";
      return result;
    }
    // Opened only once the catalogue lists it, so no read creates a database.
    // capture-v62 keeps a staged, unacknowledged send in `publications` and a
    // draft in `records` of its own database; v61 uses `turns` and `partials`.
    const catalogue = window.indexedDB.databases
      ? await window.indexedDB.databases().catch(() => null)
      : null;
    const listed = (name) => Boolean(catalogue?.some((entry) => entry.name === name));
    const v62 = listed("therapy-voice-capture-v62");
    result.client = v62 ? "v62" : "v61";
    const name = v62 ? "therapy-voice-capture-v62" : "therapy-voice-outbox";
    if (catalogue && !listed(name)) {
      result.error = `the app never created ${name}`;
      return result;
    }
    const database = await new Promise((resolve) => {
      let request;
      try {
        request = window.indexedDB.open(name);
      } catch (error) {
        result.error = String(error);
        resolve(null);
        return;
      }
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => {
        result.error = String(request.error || "open failed");
        resolve(null);
      };
      request.onblocked = () => {
        result.error = "open blocked";
        resolve(null);
      };
    });
    if (!database) return result;
    result.opened = true;
    result.version = database.version;
    result.storeNames = [...database.objectStoreNames];
    const requested = v62 ? ["publications", "records", "checkpoints", "checkpoint-pcm"] : ["turns", "partials"];
    if (!requested.every((name) => database.objectStoreNames.contains(name))) {
      result.error = "required outbox stores missing";
      database.close();
      return result;
    }
    try {
      const transaction = database.transaction(requested, "readonly");
      const values = {};
      await Promise.all(requested.map((name) => new Promise((resolve) => {
        const request = transaction.objectStore(name).getAll();
        request.onsuccess = () => {
          values[name] = request.result;
          result.readableStores.push(name);
          resolve();
        };
        request.onerror = () => {
          result.error = `${name} read failed`;
          resolve();
        };
      })));
      if (v62) {
        result.checkpointIds = (values.checkpoints || []).map((stamp) => stamp?.id);
        result.checkpointPcmIds = (values["checkpoint-pcm"] || []).map((chunk) => chunk?.id);
        result.turnIds = (values.publications || []).map((intent) => intent?.id);
        result.partialIds = (values.records || []).flatMap(
          (record) => record?.ids ?? [record?.id]
        );
      } else {
        result.turnIds = (values.turns || []).map((record) => record?.turn_id);
        result.partialIds = (values.partials || []).map((record) => record?.turn_id);
      }
    } catch (error) {
      result.error = String(error);
    } finally {
      database.close();
    }
    result.observedAt = performance.now();
    window.__ac10StoreObservation = result;
    return result;
  };
}
"""


def _mapping(value: object, *, label: str) -> dict[str, object]:
    """Validate a JSON object returned across a browser or HTTP boundary."""
    assert isinstance(value, dict), f"{label} was not an object: {value!r}"
    untyped = cast("dict[object, object]", value)
    assert all(isinstance(key, str) for key in untyped), (
        f"{label} had a non-string field: {value!r}"
    )
    return cast("dict[str, object]", value)


def _object_rows(value: object, *, label: str) -> list[dict[str, object]]:
    """Validate a JSON list and retain only object rows for named assertions."""
    assert isinstance(value, list), f"{label} was not a list: {value!r}"
    rows: list[dict[str, object]] = []
    for item in cast("list[object]", value):
        rows.append(_mapping(item, label=f"{label} row"))
    return rows


def _accepted_acks(page: Page, turn_id: str) -> list[Mapping[str, object]]:
    """Return accepted acknowledgements correlated to one client turn."""
    return [
        message
        for message in received(page)
        if message.get("type") == "audio_turn_ack"
        and message.get("status") == "accepted"
        and message.get("turn_id") == turn_id
    ]


def _wait_for_ack(page: Page, turn_id: str) -> bool:
    """Observe the bounded release-to-ack window without hiding its failure branch."""
    try:
        page.wait_for_function(
            """(turnId) => (window.__voiceReceived || []).some(
              (message) => message?.type === "audio_turn_ack"
                && message.status === "accepted"
                && message.turn_id === turnId
            )""",
            arg=turn_id,
            timeout=_ACK_WINDOW_MS,
        )
    except PlaywrightTimeoutError:
        return False
    return True


def _read_stores(page: Page, turn_id: str) -> dict[str, object]:
    """Read both existing outbox stores without creating or upgrading either."""
    value = page.evaluate(
        "(turnId) => window.__ac10ReadStores(turnId)",
        turn_id,
    )
    return _mapping(value, label="outbox observation")


def _wait_for_store_state(
    page: Page, turn_id: str, *, expect_persisted: bool, hidden_at: float
) -> dict[str, object]:
    """Close the hidden-to-storage window on drain or failure persistence."""
    try:
        wait_for_async_predicate(
            page,
            """async ([turnId, expected, deadline]) => {
              const observation = await window.__ac10ReadStores(turnId);
              if (observation.observedAt > deadline) throw new Error(
                "store drain deadline missed: " + JSON.stringify(observation)
              );
              if (!observation.opened || observation.error) return false;
              if (observation.readableStores.length !== (observation.client === "v62" ? 4 : 2)) return false;
              const count = observation.turnIds.filter(
                (candidate) => candidate === turnId
              ).length;
              const retained = [...observation.partialIds, ...observation.checkpointIds,
                ...observation.checkpointPcmIds].includes(turnId);
              return expected ? count > 0 : count === 0 && !retained;
            }""",
            [turn_id, expect_persisted, hidden_at + _STORE_WINDOW_MS],
            timeout=_STORE_WINDOW_MS,
        )
    except PlaywrightTimeoutError as error:
        raise AssertionError(f"store drain deadline missed: {_read_stores(page, turn_id)}") from error
    return _mapping(page.evaluate("() => window.__ac10StoreObservation"), label="bounded store observation")


def _wait_for_stored_user_turn(
    page: Page, server: str, session_id: str
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Query the current session until the released voice turn is stored."""
    deadline = time.monotonic() + _SERVER_WINDOW_S
    last_payload: dict[str, object] = {}
    while time.monotonic() < deadline:
        last_payload = _mapping(
            dict(session_turns_or_unmaterialized(page, server, session_id)),
            label="session query",
        )
        turns = _object_rows(last_payload.get("turns"), label="session turns")
        users = [
            turn
            for turn in turns
            if turn.get("role") == "user"
            and any(
                phrase in str(turn.get("text", "")).lower() for phrase in SPOKEN_PHRASES
            )
        ]
        if users:
            return last_payload, users
        time.sleep(0.25)
    raise AssertionError(
        "the current-session query never returned the released user turn: "
        f"session={session_id!r}, payload={last_payload!r}"
    )


def test_a_completed_voice_message_is_delivered_before_the_page_goes_hidden(
    webrtc_page: Page, real_voice_server: str
) -> None:
    """Hidden flushes a released turn to an ACK and drains its durable copy."""
    _exercise_release_then_hide(webrtc_page, real_voice_server, pin_worklet=False)


def test_a_completed_voice_message_is_delivered_before_the_page_goes_hidden_on_the_worklet(
    webrtc_page: Page, real_voice_server: str
) -> None:
    """The same carrier with the AudioWorklet producer pinned, as AC-1's worklet node."""
    _exercise_release_then_hide(webrtc_page, real_voice_server, pin_worklet=True)


def _exercise_release_then_hide(
    page: Page, real_voice_server: str, *, pin_worklet: bool
) -> None:
    if pin_worklet:
        page.add_init_script("window.__therapyCaptureBackend = 'worklet';")
    open_empty_conversation(page, real_voice_server)
    if pin_worklet:
        kind = page.evaluate("() => window.__therapyCaptureKind")
        assert kind == "worklet", (
            f"the pinned worklet producer did not record: {kind!r}"
        )
    session_id = current_session_id(page)
    page.evaluate(_INSTALL_STORE_READER)

    before = capture_turn_ids(page)
    press_held_utterance(page)
    completed_ids = capture_turn_ids(page) - before
    assert len(completed_ids) == 1, (
        f"one held utterance opened {len(completed_ids)} turns: {completed_ids!r}"
    )
    turn_id = completed_ids.pop()
    try:
        play_spoken_fixture(page)
    finally:
        release_held_utterance(page)

    visibility_session = None
    try:
        # No product wait or observer read sits between release and hidden. The
        # lifecycle handler owns the outstanding worklet tail and ACK round trip.
        visibility_session, mechanism = hide_page(page)
        assert page.evaluate("() => document.hidden === true"), (
            f"the app did not observe the hidden transition via {mechanism}"
        )
        hidden_events = [
            event
            for event in voice_visibility_events(page)
            if event.get("hidden") is True
        ]
        assert hidden_events, (
            f"the observer recorded no hidden visibilitychange via {mechanism}"
        )
        hidden_at = hidden_events[-1].get("at")
        assert isinstance(hidden_at, int | float), (
            f"the hidden transition had no renderer timestamp: {hidden_events[-1]!r}"
        )
        gestures = voice_gestures(page)
        releases = [
            gesture
            for gesture in gestures
            if gesture.get("type") == "end" and gesture.get("cancelled") is False
        ]
        assert releases, (
            f"the real held utterance never emitted its release: {gestures!r}"
        )
        release_at = releases[-1].get("at")
        assert isinstance(release_at, int | float), (
            f"the completed turn release had no renderer timestamp: {releases[-1]!r}"
        )

        ack_arrived = _wait_for_ack(page, turn_id)
        accepted_acks = _accepted_acks(page, turn_id)
        store = _wait_for_store_state(
            page,
            turn_id,
            expect_persisted=not ack_arrived,
            hidden_at=float(hidden_at),
        )
        _, stored_users = _wait_for_stored_user_turn(
            page, real_voice_server, session_id
        )
        memory_has_turn = page.evaluate(
            """(turnId) => (0, eval)(
              "typeof audioTurnOutbox !== 'undefined'"
                + " ? audioTurnOutbox.has(" + JSON.stringify(turnId) + ")"
                + " : null"
            )""",
            turn_id,
        )

        store_names = store.get("storeNames")
        readable_stores = store.get("readableStores")
        turn_ids = store.get("turnIds")
        partial_ids = store.get("partialIds")
        assert isinstance(store_names, list), (
            f"the outbox store catalogue was not a list: {store!r}"
        )
        assert isinstance(readable_stores, list), (
            f"the readable-store witness was not a list: {store!r}"
        )
        assert isinstance(turn_ids, list), (
            f"the turns-store result was not a list: {store!r}"
        )
        assert isinstance(partial_ids, list), (
            f"the partials-store result was not a list: {store!r}"
        )
        raw_store_names = cast("list[object]", store_names)
        raw_readable_stores = cast("list[object]", readable_stores)
        assert all(isinstance(name, str) for name in raw_store_names), (
            f"the outbox store catalogue contained a non-string name: {store!r}"
        )
        assert all(isinstance(name, str) for name in raw_readable_stores), (
            f"the readable-store witness contained a non-string name: {store!r}"
        )
        typed_store_names = cast("list[str]", raw_store_names)
        typed_readable_stores = cast("list[str]", raw_readable_stores)
        typed_turn_ids = cast("list[object]", turn_ids)
        typed_partial_ids = cast("list[object]", partial_ids)
        persisted_turns = [
            candidate for candidate in typed_turn_ids if candidate == turn_id
        ]
        persisted_partials = [
            candidate for candidate in typed_partial_ids if candidate == turn_id
        ]
        ack_at = accepted_acks[-1].get("__observedAt") if accepted_acks else None
        observed_at = store.get("observedAt")
        if ack_at is not None:
            assert isinstance(ack_at, int | float), (
                f"the accepted ACK had no renderer timestamp: {accepted_acks[-1]!r}"
            )
            assert float(ack_at) >= float(hidden_at), (
                "the accepted ACK preceded the hidden transition, so this run did "
                f"not exercise the hidden flush: hidden={hidden_at!r}, ack={ack_at!r}"
            )
        print(
            "GATE_ASSERTION "
            + json.dumps(
                {
                    "ac": "AC-10",
                    "claim": "completed_turn_hidden_flush",
                    "evaluated": True,
                    "turn_id": turn_id,
                    "session_id": session_id,
                    "visibility_mechanism": mechanism,
                    "windows": {
                        "release_to_ack": {
                            "start_ms": release_at,
                            "end_ms": ack_at,
                            "ceiling_ms": _ACK_WINDOW_MS,
                        },
                        "hidden_to_drain": {
                            "start_ms": hidden_at,
                            "end_ms": observed_at,
                            "ceiling_ms": _STORE_WINDOW_MS,
                        },
                    },
                    "accepted_ack_count": len(accepted_acks),
                    "store_opened": store.get("opened"),
                    "store_names": typed_store_names,
                    "readable_stores": typed_readable_stores,
                    "persisted_turn_count": len(persisted_turns),
                    "persisted_partial_count": len(persisted_partials),
                    "checkpoint_ids": store.get("checkpointIds"),
                    "checkpoint_pcm_ids": store.get("checkpointPcmIds"),
                    "memory_outbox_has_turn": memory_has_turn,
                    "stored_user_turn_count": len(stored_users),
                    "reddening_values": {
                        "accepted_ack_count": 0,
                        "readable_store_count": 0,
                        "persisted_turn_count_after_ack": 1,
                        "memory_outbox_has_turn_after_ack": True,
                        "stored_user_turn_count": 0,
                    },
                    "passed": (
                        len(accepted_acks) == 1
                        and not persisted_turns
                        and not persisted_partials
                        and turn_id not in cast("list[str]", store.get("checkpointIds"))
                        and turn_id not in cast("list[str]", store.get("checkpointPcmIds"))
                        and memory_has_turn is False
                        and bool(stored_users)
                    ),
                },
                sort_keys=True,
            ),
            flush=True,
        )

        # These reads are the positive witness for the following zero count.
        assert store.get("opened") is True, (
            f"the outbox database was not opened in the drain window: {store!r}"
        )
        required = (
            {"publications", "records", "checkpoints", "checkpoint-pcm"}
            if store.get("client") == "v62"
            else {"turns", "partials"}
        )
        assert required.issubset(set(typed_store_names)), (
            f"the outbox database did not expose both existing stores: {store!r}"
        )
        assert required.issubset(set(typed_readable_stores)), (
            f"both outbox stores were not readable in the drain window: {store!r}"
        )
        assert stored_users, (
            "the current-session query did not witness the released user turn: "
            f"session={session_id!r}"
        )
        if ack_arrived:
            assert turn_id not in cast("list[str]", store.get("checkpointIds")), store
            assert turn_id not in cast("list[str]", store.get("checkpointPcmIds")), store
            assert len(persisted_turns) == 0, (
                "accepted ACK branch: the completed turn did not genuinely drain "
                f"from the IndexedDB turns store: {store!r}"
            )
            assert len(persisted_partials) == 0, (
                "accepted ACK branch: the completed turn was incorrectly retained "
                f"as a durable fallback: {store!r}"
            )
            assert memory_has_turn is False, (
                "accepted ACK branch: the completed turn remained in the live "
                f"outbox after durable acceptance: turn={turn_id!r}"
            )
        else:
            assert len(persisted_turns) > 0, (
                "failure branch: no accepted ACK arrived and the completed turn "
                f"was not persisted for recovery: {store!r}"
            )
        assert len(accepted_acks) > 0, (
            "the release-to-hidden window closed without the completed turn's "
            f"accepted audio_turn_ack: turn={turn_id!r}, observed={received(page)!r}"
        )
        assert len(accepted_acks) == 1, (
            f"completed turn {turn_id!r} received duplicate accepted ACKs: "
            f"{accepted_acks!r}"
        )
    finally:
        show_page(page, visibility_session)
