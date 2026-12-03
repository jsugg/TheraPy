from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import cast

import pytest

from scripts import backup_nightly as backup


@pytest.mark.parametrize("damage", ["empty", "wrong-digest", "wrong-size"])
def test_invalid_commit_marker_alerts_and_identical_retry_repairs(
    tmp_path: Path, damage: str
) -> None:
    payload = backup.AGE_HEADER + b"fixture"
    header = backup.upload_header(
        "20261201T000000Z-" + "d" * 32,
        time.time(),
        [(n, payload) for n in backup.NAMES],
    )
    packet = json.dumps(header).encode() + b"\n" + payload * 2
    first = backup.receive(tmp_path, io.BytesIO(packet))
    marker = tmp_path / "runs" / str(first["run_id"]) / "COMMITTED"
    wrong = {
        "run_id": first["run_id"],
        "files": [dict(item) for item in cast(list[backup.Artifact], first["files"])],
    }
    files = cast(list[dict[str, object]], wrong["files"])
    if damage == "wrong-digest":
        files[0]["sha256"] = "0" * 64
    else:
        files[1]["size"] = 1
    marker.write_text(
        ""
        if damage == "empty"
        else json.dumps(wrong, sort_keys=True, separators=(",", ":")) + "\n"
    )
    alerts: list[str] = []

    def status() -> dict[str, object] | None:
        return cast(
            dict[str, object] | None,
            backup.receive(tmp_path, io.BytesIO(b'{"action":"status"}\n'))["latest"],
        )

    assert not backup.check_freshness(status, alerts.append)
    assert len(alerts) == 1
    assert backup.receive(tmp_path, io.BytesIO(packet)) == first
    assert backup.check_freshness(status, alerts.append)
