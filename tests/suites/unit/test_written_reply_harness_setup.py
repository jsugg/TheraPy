"""The written-reply scenario gives its scheduler only a fully seeded intake."""

import io
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.suites.integration import test_voice_turn_pipeline as scenario
from therapy.memory import MemoryStore


class _SetupObserved(Exception):
    pass


def test_written_reply_seed_is_recognized_and_reserved_before_the_bot_starts(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, broad_log: io.StringIO,
) -> None:
    def start_bot(*_args: object, **kwargs: object) -> None:
        session_id = kwargs["resume_session_id"]
        assert isinstance(session_id, str)
        store = MemoryStore()
        turns = store.session_turns(session_id)
        assert [turn["text"] for turn in turns if turn["role"] == "user"] == [
            "Write it down for me."
        ], "the scheduler started before the recognition was seeded"
        assert not store.claim_pending_voice_intakes(session_id, claimant="racing-bot"), (
            "the scheduler can claim U before voice replies are disabled"
        )
        raise _SetupObserved

    monkeypatch.setattr(scenario, "_run_bot_with_delivery", start_bot)
    run: Callable[[pytest.MonkeyPatch, Path, io.StringIO], None] = (
        scenario.test_a_written_reply_cut_off_after_its_record_enters_the_next_context_once
    )
    with pytest.raises(_SetupObserved):
        run(monkeypatch, data_dir, broad_log)
