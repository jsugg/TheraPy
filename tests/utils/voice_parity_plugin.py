"""Require the complete voice integration and browser matrix on mandatory voice runs."""

import sys
from pathlib import Path

import pytest

_REQUIRED = {
    "tests/suites/e2e/test_voice_production_parity_e2e.py::"
    f"test_authenticated_real_transport_voice_parity[{stream}-{engine}]"
    for stream in ("0", "1", "1-hands-free", "1-drop-manual", "1-drop-hands-free", "1-lost-ack")
    for engine in ("chromium", "webkit")
}

_PARITY = "tests/suites/integration/test_voice_production_parity.py::"
_LOCK = "tests/suites/integration/test_accounts_voice_channel_lock.py::"
_REQUIRED.update({
    _PARITY + "test_held_turn_buffer_rejects_mismatched_turn_id_and_preserves_legacy_chunks",
    _PARITY + "test_post_detach_suspension_never_deadlocks_next_turn_under_auth_admission",
    _LOCK + "test_a_locked_peer_admits_no_typed_or_held_turn_and_replays_nothing",
    _LOCK + "test_an_unlocked_peer_takes_the_same_messages",
    _LOCK + "test_a_held_turn_begun_before_the_lock_is_refused_at_its_end",
    _LOCK + "test_a_held_turn_still_admitted_at_its_end_is_taken",
})
for stream in ("0", "1"):
    _REQUIRED.add(_PARITY + f"test_client_ready_negotiation_orders_ahead_of_concurrent_audio_turn[{stream}]")
    _REQUIRED.add(_PARITY + f"test_authenticated_buffered_voice_intake_and_stream_v2_flag_parity[{stream}]")
    for case in ("serial", "begin", "end_before_chunk", "end_after_chunk", "onset"):
        _REQUIRED.add(_PARITY + f"test_concurrent_audio_turn_ingress_preserves_exact_pcm_and_ack_order[{case}-{stream}]")
for replay in ("new-a", "duplicate-a"):
    _REQUIRED.add(
        "tests/suites/integration/test_voice_turn_pipeline.py::"
        f"test_a_suspended_turn_end_cannot_consume_the_next_turn[{replay}]"
    )


def care_targets(root: Path) -> tuple[str, ...]:
    if not (root / "src/therapy_care").is_dir():
        return ()
    module = "tests/care/reload/test_care_graceful_reload.py"
    return (
        f"{module}::test_routing_table_uses_exact_sid_cookie_owner_default_and_body_session_keys",
        f"{module}::test_h11_ingress_keepalive_cutover_peer_header_and_ws_splice",
    )


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session) -> None:
    if session.exitstatus or hasattr(session.config, "workerinput"):
        return
    reporter: pytest.TerminalReporter | None = session.config.pluginmanager.get_plugin("terminalreporter")
    stats = reporter.stats if reporter else {}
    passed = {r.nodeid for r in stats.get("passed", ()) if isinstance(r, pytest.TestReport)}
    required = _REQUIRED.union(care_targets(session.config.rootpath))
    missing = sorted(required - passed)
    if missing or len(passed) != session.testscollected or stats.get("deselected") or stats.get("skipped"):
        print(
            f"Voice parity incomplete: {len(passed)}/{session.testscollected} passed, "
            f"{len(stats.get('deselected', ()))} deselected, missing passes: {missing}",
            file=sys.stderr,
        )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
