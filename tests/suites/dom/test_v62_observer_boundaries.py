"""Negative controls for the live v62 carrier's source and storage witnesses."""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Error, Page

from tests.suites.e2e.test_a_completed_voice_message_is_delivered_before_the_page_goes_hidden import (
    _INSTALL_STORE_READER,  # pyright: ignore[reportPrivateUsage]
    _wait_for_store_state,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_backgrounding_unmounting_and_switching_conversations_leave_no_voice_resources_behind import (
    _OBSERVE_PAGEHIDE_RELEASE,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_two_utterances_sent_less_than_two_seconds_apart_both_arrive_in_order import (
    _assert_track_processor_capture_path,  # pyright: ignore[reportPrivateUsage]
    _assert_worklet_capture_path,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom


@pytest.mark.parametrize("worklet", [False, True])
@pytest.mark.parametrize("publishing_node", [0, 1])
@pytest.mark.parametrize("source", [7, 8])
def test_every_publishing_worker_needs_its_own_microphone_edge(
    static_page: Page, worklet: bool, publishing_node: int, source: int
) -> None:
    static_page.evaluate("kind => {window.__therapyCaptureKind = kind}", "worklet" if worklet else "mstp")
    nodes: list[dict[str, object]] = [
        {"processor": "capture-v62", "injectedAttached": True, "injectedSources": [7]},
        {"processor": "capture-v62", "injectedAttached": False, "injectedSources": []},
    ]
    runs: list[dict[str, object]] = [
        {"node": publishing_node, "source": source,
         "injectedAtPublication": publishing_node == 0 and source == 7}
    ]
    if worklet:
        nodes.append({"processor": "capture-render", "sampleRate": 16000,
                      "injectedInput": True, "attachedToWorker": True})
    if publishing_node == 0 and source == 7:
        if worklet:
            _assert_worklet_capture_path(static_page, nodes, runs)
        else:
            _assert_track_processor_capture_path(static_page, {"workletRuns": runs}, nodes)
    elif worklet:
        with pytest.raises(AssertionError):
            _assert_worklet_capture_path(static_page, nodes, runs)
    else:
        with pytest.raises(AssertionError):
            _assert_track_processor_capture_path(static_page, {"workletRuns": runs}, nodes)


def test_the_drain_reader_sees_retained_checkpoint_audio(static_page: Page) -> None:
    static_page.evaluate(
        """async () => {
          const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
          const db = await openRecoveryDatabase();
          const tx = db.transaction(['checkpoints', 'checkpoint-pcm'], 'readwrite');
          tx.objectStore('checkpoints').put({id: 'accepted'});
          tx.objectStore('checkpoint-pcm').put({id: 'accepted', first: 0, pcm: new Int16Array([7])});
          await new Promise((resolve, reject) => { tx.oncomplete = resolve; tx.onabort = reject; });
          db.close();
        }"""
    )
    static_page.evaluate(_INSTALL_STORE_READER)
    result = cast("dict[str, object]", static_page.evaluate("() => window.__ac10ReadStores('accepted')"))
    assert result.get("checkpointIds") == ["accepted"], result
    assert result.get("checkpointPcmIds") == ["accepted"], result


@pytest.mark.parametrize("synchronous", [False, True])
def test_pagehide_cannot_pass_after_its_deadline(static_page: Page, synchronous: bool) -> None:
    static_page.evaluate(
        """synchronous => {
          window.__fakeNow = 0;
          Object.defineProperty(performance, 'now', {value: () => window.__fakeNow});
          window.__voiceLifecycleSnapshot = () => ({
            workers: [{terminateCalls: synchronous || window.__fakeNow > 0 ? 1 : 0}],
            peers: [], channels: [], contexts: [], generators: [], v62: null,
          });
          if (synchronous) window.addEventListener('pagehide', () => {window.__fakeNow = 2001});
          else window.setTimeout = callback => { window.__fakeNow = 2001; callback(); };
        }""", synchronous,
    )
    observed = static_page.evaluate(_OBSERVE_PAGEHIDE_RELEASE)
    assert observed["withinDeadline"] is False, observed
    assert observed["elapsedMs"] == 2001, observed
    assert observed["snapshot"]["workers"][0]["terminateCalls"] == 1, observed


def test_late_store_drain_cannot_pass_the_existing_window(static_page: Page) -> None:
    static_page.evaluate(
        """() => {
          window.__ac10ReadStores = async () => ({observedAt: 5001, opened: true,
            client: 'v62', error: null, readableStores: ['publications', 'records', 'checkpoints', 'checkpoint-pcm'],
            turnIds: [], partialIds: [], checkpointIds: [], checkpointPcmIds: []});
        }"""
    )
    with pytest.raises(Error, match="store drain deadline missed"):
        _wait_for_store_state(static_page, "accepted", expect_persisted=False, hidden_at=0)
