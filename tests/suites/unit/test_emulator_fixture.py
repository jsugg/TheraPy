"""Unit tests for the T2 emulator harness."""

from __future__ import annotations

from pathlib import Path

from tests.fixtures import emulator as emulator_fixture


def test_default_app_port_is_not_grafana_port_3000() -> None:
    """Module import and boot script must not default to Grafana's port 3000."""
    assert not hasattr(emulator_fixture, "APP_PORT") or emulator_fixture.APP_PORT != "3000"
    script = (
        Path(__file__).resolve().parents[2] / "scripts" / "e2e_emulator_up.sh"
    ).read_text(encoding="utf-8")
    assert "E2E_APP_PORT:-3000" not in script
