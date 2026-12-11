"""The real carrier log reader closes its absolute byte window before late wakes."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.suites.e2e import inference_fault


def _no_sleep(_seconds: float) -> None:
    return None


def _append(path: Path, **record: object) -> int:
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    return path.stat().st_size


def _absolute_read(
    path: Path, deadline: float, closes: list[int], *, ceiling_s: float = 10.0
) -> dict[str, Any] | None:
    """Run old reader too, so RED is late admission rather than an absent keyword."""
    options: dict[str, Any] = {"on_close": closes.append}
    if (
        "absolute_deadline"
        in inspect.signature(inference_fault.first_record).parameters
    ):
        options["absolute_deadline"] = deadline
    return inference_fault.first_record(
        path,
        0,
        lambda record: record.get("event.name") == "wanted",
        ceiling_s,
        **options,
    )


def test_a_late_wake_cannot_admit_a_record_appended_after_the_absolute_deadline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "server.log"
    path.touch()
    clock = SimpleNamespace(now=0.0)
    sleeps: list[float] = []

    def oversleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.now = 1.1
        _append(path, **{"event.name": "wanted", "when": "late"})

    monkeypatch.setattr(
        inference_fault,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, sleep=oversleep),
    )
    closes: list[int] = []
    found = _absolute_read(path, 1.0, closes, ceiling_s=1.0)

    assert found is None, (
        f"late bytes were admitted after the observation closed: {found}"
    )
    assert closes == [0]
    assert sleeps, "the late-wake schedule was never exercised"
    assert path.stat().st_size > 0, "the excluded late record was never appended"


def test_a_snapshot_finishing_after_the_deadline_cannot_supply_new_admitted_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "server.log"
    path.touch()
    clock = SimpleNamespace(now=0.0)
    original_offset = inference_fault.log_offset
    offsets: list[int] = []

    def slow_snapshot(log: Path) -> int:
        clock.now = 1.1
        _append(log, **{"event.name": "wanted", "when": "snapshot finished late"})
        end = original_offset(log)
        offsets.append(end)
        return end

    monkeypatch.setattr(
        inference_fault,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, sleep=_no_sleep),
    )
    monkeypatch.setattr(inference_fault, "log_offset", slow_snapshot)
    closes: list[int] = []
    found = _absolute_read(path, 1.0, closes, ceiling_s=1.0)

    assert found is None, f"a late snapshot granted extra observation time: {found}"
    assert offsets
    assert offsets[0] > 0
    assert closes == [0]


def test_the_last_safe_snapshot_is_retained_when_a_later_snapshot_is_late(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "server.log"
    safe_end = _append(path, **{"event.name": "unrelated", "when": "safe"})
    clock = SimpleNamespace(now=0.0)
    offset = inference_fault.log_offset
    calls = 0

    def second_snapshot_is_late(log: Path) -> int:
        nonlocal calls
        calls += 1
        if calls == 2:
            clock.now = 1.1
            _append(log, **{"event.name": "wanted", "when": "late"})
        return offset(log)

    def sleep(seconds: float) -> None:
        clock.now += seconds

    monkeypatch.setattr(
        inference_fault,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock.now,
            sleep=sleep,
        ),
    )
    monkeypatch.setattr(inference_fault, "log_offset", second_snapshot_is_late)
    closes: list[int] = []
    assert _absolute_read(path, 1.0, closes, ceiling_s=1.0) is None
    assert calls == 2
    assert closes == [safe_end]


def test_a_safe_snapshot_can_finish_parsing_after_the_absolute_deadline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "server.log"
    safe = {"event.name": "wanted", "when": "safe"}
    safe_end = _append(path, **safe)
    clock = SimpleNamespace(now=0.2)
    original_records = inference_fault.records
    read_ends: list[int | None] = []

    def slow_parse(
        log: Path, start: int = 0, end: int | None = None
    ) -> list[dict[str, Any]]:
        read_ends.append(end)
        clock.now = 1.1
        _append(log, **{"event.name": "wanted", "when": "late"})
        return original_records(log, start, end)

    monkeypatch.setattr(
        inference_fault,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, sleep=_no_sleep),
    )
    monkeypatch.setattr(inference_fault, "records", slow_parse)
    closes: list[int] = []
    assert _absolute_read(path, 1.0, closes) == safe
    assert read_ends == [safe_end]
    assert closes == [safe_end]


def test_absolute_poll_sleep_is_capped_at_the_remaining_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "server.log"
    path.touch()
    clock = SimpleNamespace(now=0.9)
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(
        inference_fault,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep),
    )
    closes: list[int] = []
    assert _absolute_read(path, 1.0, closes, ceiling_s=0.1) is None
    assert len(sleeps) == 1
    assert abs(sleeps[0] - 0.1) < 1e-12
    assert closes == [0]


def test_relative_reader_keeps_its_existing_scan_before_timeout_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "server.log"
    path.touch()
    clock = SimpleNamespace(now=0.0)

    def late_wake(_seconds: float) -> None:
        clock.now = 1.1
        _append(path, **{"event.name": "wanted", "when": "relative legacy"})

    monkeypatch.setattr(
        inference_fault,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, sleep=late_wake),
    )
    closes: list[int] = []
    found = inference_fault.first_record(
        path, 0, lambda r: r.get("event.name") == "wanted", 1.0, on_close=closes.append
    )
    assert found == {"event.name": "wanted", "when": "relative legacy"}
    assert closes == [path.stat().st_size]
