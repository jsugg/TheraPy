"""Pre-start accounting for canonical audio retries queued behind STT."""

from __future__ import annotations

from therapy.integrations.pipecat.pipeline import (
    _DecodeDependency,  # pyright: ignore[reportPrivateUsage]
    _ReplyClock,  # pyright: ignore[reportPrivateUsage]
)


def test_a_retry_waits_for_the_decode_that_was_already_ahead_of_it() -> None:
    # Window: retry enqueue at 10 s through the blocker finishing at 60 s,
    # then through the ordinary 20 s pre-start budget. RED: expiry at 31 s.
    dependency = _DecodeDependency(100.0, "speech", "claim")
    retry = _ReplyClock.pending(10.0, behind_decode=dependency)
    assert retry.on_its_way
    assert not retry.expired(31.0, quiet_limit_s=20.0), "spent the retry behind STT"
    dependency.finish(60.0)
    assert not retry.expired(79.0, quiet_limit_s=20.0)
    assert retry.expired(80.0, quiet_limit_s=20.0)


def test_retry_prestart_is_still_bounded_if_the_decode_never_returns() -> None:
    dependency = _DecodeDependency(100.0, "speech", "claim")
    retry = _ReplyClock.pending(10.0, behind_decode=dependency)
    # RED: expiry before 120 s, or no expiry at 120 s despite no handoff.
    assert not retry.expired(119.0, quiet_limit_s=20.0)
    assert retry.expired(120.0, quiet_limit_s=20.0)


def test_genuinely_unstarted_synthesis_still_expires_without_a_decode() -> None:
    retry = _ReplyClock.pending(10.0)
    assert retry.on_its_way
    assert not retry.expired(29.0, quiet_limit_s=20.0)
    assert retry.expired(30.0, quiet_limit_s=20.0)
