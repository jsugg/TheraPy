from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts import backup_install


def test_timer_preview_requires_pilot_and_first_real_drill_then_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    record = tmp_path / "owner-witness.json"
    monkeypatch.setattr(
        sys, "argv", ["backup_install.py", "--preview-timers", str(record)]
    )
    record.write_text(json.dumps({"ssh_pilot": True, "phone_alert": True}))
    assert backup_install.main() == 1
    assert "systemctl enable" not in capsys.readouterr().out
    record.write_text(
        json.dumps(
            {
                "ssh_pilot": True,
                "phone_alert": True,
                "first_real_drill": {
                    "ok": True,
                    "run_id": "20261201T000000Z-" + "a" * 32,
                },
            }
        )
    )
    assert backup_install.main() == 0
    proposed = json.loads(capsys.readouterr().out)
    assert proposed["owner_confirmation_required"] is True
    assert proposed["timers_enabled"] is False
    assert proposed["enable_command"] == [
        "systemctl",
        "enable",
        "--now",
        "therapy-nightly-backup.timer",
        "therapy-backup-freshness.timer",
    ]
