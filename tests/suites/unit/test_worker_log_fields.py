"""A worker's identity reaches the log line, for every slot that can exist."""

from __future__ import annotations

import io
import json
import uuid
from typing import cast

from therapy.observability.logging import emit_event


def _last(stream: io.StringIO) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(stream.getvalue().splitlines()[-1]))


def test_a_worker_is_named_by_slot_and_incarnation_and_nothing_else_gets_in(
    broad_log: io.StringIO,
) -> None:
    incarnation = uuid.uuid4().hex
    named: list[dict[str, object]] = []
    for index in (1, 3, 64):
        emit_event(
            "worker.warm",
            component="worker",
            operation="startup",
            outcome="success",
            index=index,
            incarnation=incarnation,
            rss_mb=81.23456,
        )
        named.append(_last(broad_log))
    emit_event(
        "worker.warm",
        component="worker",
        operation="startup",
        outcome="success",
        index=65,
        incarnation=str(uuid.uuid4()),
        rss_mb=-1.0,
    )
    refused = _last(broad_log)

    print(f"[fields] named={named} refused={refused}")
    assert [record.get("index") for record in named] == [1, 3, 64]
    assert {record.get("incarnation") for record in named} == {incarnation}
    assert {record.get("rss_mb") for record in named} == {81.235}
    assert not {"index", "incarnation", "rss_mb"} & refused.keys()
