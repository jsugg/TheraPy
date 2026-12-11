"""Readings disappear atomically with a message's words."""

from pathlib import Path

import pytest

from tests.utils.fake_ser import FakeAnalyser, ser_record
from therapy.memory.store import MemoryStore
from therapy.perception.ser_adapter import EmotionReadings


def test_redacting_words_removes_readings_in_the_same_transaction(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    turn = store.add_turn(
        session, "user", "voice", "en", "Synthetic words", client_turn_id="c"
    )
    store.add_emotion_reading(turn, ser_record(), max_threads=2)
    with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE turns SET text = '' WHERE id = ?", (turn,))
        assert (
            db.execute("SELECT count(*) FROM turn_emotion_reading").fetchone()[0] == 0
        )
        db.rollback()
    assert len(store.emotion_readings(turn)) == 1
    with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
        db.execute("UPDATE turns SET text = '' WHERE id = ?", (turn,))
    assert store.emotion_readings(turn) == []


@pytest.mark.parametrize(
    ("before_binding", "new_words"), [(False, ""), (True, ""), (False, "[redacted]"), (True, "[redacted]")]
)
def test_held_analysis_cannot_write_after_words_are_redacted(
    tmp_path: Path, before_binding: bool, new_words: str,
) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    turn = store.add_turn(
        session, "user", "voice", "en", "Synthetic words", client_turn_id="c"
    )
    analyser = FakeAnalyser(["slow:ok"])
    readings = EmotionReadings(
        analyser,
        lambda anchor, record: store.add_emotion_reading(anchor, record, max_threads=2),
    )
    anchor = store.emotion_anchor(turn, "c")
    assert anchor is not None
    try:
        readings.start("c", bytes(32000))
        assert analyser.entered.wait(5)
        if not before_binding:
            readings.at_boundary("c", anchor)
        with store._connect() as db, db:  # pyright: ignore[reportPrivateUsage]
            db.execute("UPDATE turns SET text = ? WHERE id = ?", (new_words, turn))
        if before_binding:
            readings.at_boundary("c", anchor)
        analyser.release()
        assert readings.wait_idle(5)
        assert store.emotion_readings(turn) == []
    finally:
        readings.close()


def test_insert_refuses_a_message_whose_words_have_been_removed(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()
    turn = store.add_turn(session, "user", "voice", "en", "")
    assert store.add_emotion_reading(turn, ser_record(), max_threads=2) is None
    assert store.emotion_readings(turn) == []
