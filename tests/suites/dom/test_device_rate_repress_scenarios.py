from typing import Any

import pytest

from tests.suites.dom import (
    test_a_re_press_while_a_turn_is_stopping_keeps_both_whole as legacy,
)
from tests.suites.dom.device_repress_input import (
    assert_device_audio,
    expected_device_span,
    open_device_repress,
)
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    WAIT_MS,
    wait_for_phase,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.test_capture_v62_a_release_then_a_hide_on_the_app_page import (
    KEPT_SPY,
    VoiceTurnPosts,
    assert_kept_turn_let_go,
    kept_drafts,
)

SCENARIOS = ['worker-lag', 'fresh-worker', 'later-ready', 'after-release',
             'cancel-0', 'cancel-10', 'cancel-50', 'cancel-next', 'superseded-reconnect',
             'hands-free-lag', 'hands-free-lookback', 'hands-free-hangup']
pytestmark = pytest.mark.dom


@pytest.mark.parametrize('rate', [44100, 48000])
@pytest.mark.parametrize('scenario', SCENARIOS)
def test_device_rate_repress_keeps_each_owned_input_whole(app: AppHarness, rate: int, scenario: str) -> None:
    hands_free = scenario.startswith('hands-free')
    if scenario == 'hands-free-hangup':
        app.page.add_init_script(KEPT_SPY)
    open_device_repress(app, rate, hands_free=hands_free)
    if scenario == 'hands-free-hangup':
        _hangup(app, VoiceTurnPosts(app))
        return
    if scenario == 'superseded-reconnect':
        marks = _reconnect(app)
    else:
        options: dict[str, Any] = {
            'worker-lag': {'stall_ms': 600, 'gap_ms': 50},
            'fresh-worker': {'next_after_done': True},
            'later-ready': {'first_done': 'hold'},
            'after-release': {'gap_ms': 50},
            'cancel-next': {'stall_ms': 600, 'gap_ms': 50, 'first_done': 'hold', 'cancel_next': True},
            'hands-free-lag': {'mode': 'hands-free', 'stall_ms': 600},
            'hands-free-lookback': {'mode': 'hands-free', 'stall_ms': 700, 'next_after_done': True},
        }.get(scenario, {'gap_ms': int(scenario.split('-')[1]), 'cancel_first': True}
              if scenario in ['cancel-0', 'cancel-10', 'cancel-50'] else {})
        marks = legacy._run_timeline(app, **options)  # pyright: ignore[reportPrivateUsage]
    if scenario in ['later-ready', 'cancel-next']:
        if scenario == 'later-ready':
            legacy._wait_for_native_cut_and_successor_samples(app)  # pyright: ignore[reportPrivateUsage]
        else:
            app.page.wait_for_function('() => __heldPublications.proposals.size === 1', timeout=WAIT_MS)
        assert not wire_turns(app)
        app.page.evaluate('() => __releaseHeldDones()')
    wait_for_phase(app, 'end')
    cancelled = scenario.startswith('cancel-') and scenario != 'cancel-next'
    expected_count = 1 if scenario in ['cancel-next', 'superseded-reconnect'] else 2
    if expected_count == 2:
        legacy._ack_first_native_turn(app, empty=cancelled)  # pyright: ignore[reportPrivateUsage]
    wait_for_phase(app, 'end', expected_count)
    order = wire_turn_order(app)
    turns = wire_turns(app)
    assert len(order) == expected_count, (scenario, marks, order)
    assert set(turns) == set(order[1:] if cancelled else order), (scenario, marks, turns.keys(), order)
    if expected_count == 2:
        phases = legacy._wire_phases(app)  # pyright: ignore[reportPrivateUsage]
        assert phases.index((order[0], 'end')) < phases.index((order[1], 'begin')), phases
    if cancelled:
        assert not app.page.evaluate('() => captureRecoveryStore.items().length')
        presses = [row['id'] for row in legacy.render_inputs(app)
                   if row['type'] in ['arm', 'late-input'] and row['id'] != order[0]]
        assert presses == [order[1]], (order, presses)
    assert app.page.locator('[data-voice-unsent], [data-capture-overlap]').count() == 0
    if scenario == 'fresh-worker':
        identities = app.page.evaluate("""() => __captureInputObservation.edges
          .filter(e=>e.type==='therapy:voice-arm').map(e=>({id:e.id,...e.before}))""")
        assert len(identities) == 2, identities
        assert identities[0]['id'] != identities[1]['id'], identities
        for field in ['worker', 'graph', 'context', 'sourceObject', 'node', 'track', 'clone']:
            assert identities[0][field] is not None, identities
            assert identities[0][field] == identities[1][field], identities
    previous_end = 0
    for turn in order:
        if turn not in turns:
            continue
        first, end, epoch = expected_device_span(app, turn, previous_end=previous_end)
        assert_device_audio(app, turns[turn], first, end, epoch)
        if previous_end and scenario in ['worker-lag', 'after-release', 'hands-free-lag']:
            assert first == previous_end, (scenario, first, previous_end)
        previous_end = end
    if scenario == 'hands-free-lookback':
        first, _, _ = expected_device_span(app, order[1], previous_end=expected_device_span(app, order[0])[1])
        assert first >= expected_device_span(app, order[0])[1]


def _reconnect(app: AppHarness) -> dict[str, int]:
    app.page.wait_for_function("() => audioTurnOutboxHydrationState === 'ready' && captureRuntime.hydrated",
                               timeout=10000)
    app.hang('/api/offer')
    marks = legacy._run_timeline(app, stall_ms=2000, retouch_only=True)  # pyright: ignore[reportPrivateUsage]
    assert app.page.evaluate('() => [...nativeRows.values()].filter(row => row.released).length') == 1
    app.close_channel()
    app.page.evaluate("""() => { window.__previousMicTrack=micTrack;
      cancelConnectionAttempt(); Reconnect.stop(); // the owner asks: a retry of the app's own opens no idle microphone
      startConversation().catch(observeConnectionRejection); }""")
    app.page.wait_for_function('() => micTrack !== null && micTrack !== __previousMicTrack', timeout=WAIT_MS)
    app.hung.discard('/api/offer')
    app.page.evaluate('() => cancelConnectionAttempt()')
    before = app.page.evaluate('() => __rtc.peers.length')
    app.page.evaluate('() => startConversation().catch(observeConnectionRejection)')
    app.page.wait_for_function('count => __rtc.peers.length > count', arg=before, timeout=WAIT_MS)
    app.await_connection_attempt()
    app.drive('connected')
    app.open_channel()
    return marks


def _hangup(app: AppHarness, posts: VoiceTurnPosts) -> None:
    legacy._record_disconnects(app, hold=True)  # pyright: ignore[reportPrivateUsage]
    marks = app.page.evaluate(legacy._HANG_UP_DURING_A_HANDS_FREE_TURN)  # pyright: ignore[reportPrivateUsage]
    assert marks['atEnd'] == {'capturing': True, 'stopping': 1, 'held': 1}, marks
    app.page.wait_for_function('() => __disconnectRequests.length === 1', timeout=WAIT_MS)
    app.page.evaluate("""() => document.dispatchEvent(new CustomEvent('therapy:voice-end',
      {detail:{cancelled:false}}))""")
    app.page.wait_for_function("() => !nativeRows.size && window.__kept.some(e => e.type === 'draft')",
                               timeout=WAIT_MS)
    before = legacy._wire_audio_turn_ids(app)  # pyright: ignore[reportPrivateUsage]
    app.page.evaluate('() => __answerDisconnect()')
    app.page.wait_for_function('() => disconnectAttempt === null', timeout=WAIT_MS)
    [request] = app.page.evaluate('() => __disconnectRequests')
    named = app.page.evaluate("url => new URL(url,location.href).searchParams.getAll('pending_turn')",
                              request['url'])
    [sent] = wire_turn_order(app)
    assert before == legacy._wire_audio_turn_ids(app) == named == [sent]  # pyright: ignore[reportPrivateUsage]
    assert sent in request['endTurnIds']
    [draft] = kept_drafts(app)
    assert draft['id'] != sent, draft
    assert_kept_turn_let_go(app, posts, draft)
    first, end, epoch = expected_device_span(app, sent)
    assert_device_audio(app, wire_turns(app)[sent], first, end, epoch)
    next_first, next_end, next_epoch = expected_device_span(app, draft['id'], previous_end=end)
    assert next_first == end, (next_first, end)
    assert_device_audio(app, draft['pcm'], next_first, next_end, next_epoch)
