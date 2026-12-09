"""The current-Chrome lane is the pinned build or an error, never another browser."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils import current_chrome


class _Browser:
    def __init__(self, version: str) -> None:
        self.version = version
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_without_the_variable_a_launch_keeps_its_own_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(current_chrome.LANE_ENV, raising=False)
    assert current_chrome.requested() is False
    assert current_chrome.launch_options({"channel": "chromium"}) == {
        "channel": "chromium"
    }
    current_chrome.confirm(_Browser("149.0.7827.55"))


def test_an_unknown_lane_name_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(current_chrome.LANE_ENV, "chrome")
    with pytest.raises(
        current_chrome.CurrentChromeError, match="is not a browser lane"
    ):
        current_chrome.launch_options({"channel": "chromium"})


def test_a_missing_build_is_an_error_that_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(current_chrome.LANE_ENV, current_chrome.LANE)
    monkeypatch.setenv(current_chrome.DIR_ENV, str(tmp_path))
    with pytest.raises(current_chrome.CurrentChromeError, match=current_chrome.INSTALL):
        current_chrome.launch_options({"channel": "chromium"})


def test_an_installed_build_replaces_the_launch_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(current_chrome.LANE_ENV, current_chrome.LANE)
    monkeypatch.setenv(current_chrome.DIR_ENV, str(tmp_path))
    monkeypatch.setattr(current_chrome, "platform_key", lambda: "linux64")
    binary = (
        tmp_path
        / current_chrome.pinned_version()
        / "linux64"
        / "chrome-linux64"
        / "chrome"
    )
    binary.parent.mkdir(parents=True)
    binary.write_text("")
    assert current_chrome.launch_options({"channel": "chromium"}) == {
        "executable_path": str(binary)
    }


def test_another_version_at_the_pinned_path_is_refused_before_a_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(current_chrome.LANE_ENV, current_chrome.LANE)
    monkeypatch.setenv(current_chrome.DIR_ENV, str(tmp_path))
    monkeypatch.setattr(current_chrome, "platform_key", lambda: "linux64")
    binary = (
        tmp_path
        / current_chrome.pinned_version()
        / "linux64"
        / "chrome-linux64"
        / "chrome"
    )
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\necho 'Google Chrome for Testing 1.2.3.4 '\n")
    binary.chmod(0o755)
    with pytest.raises(
        current_chrome.CurrentChromeError, match=r"is Chrome 1\.2\.3\.4, not the pinned"
    ):
        current_chrome.require()


def test_a_launched_browser_of_another_version_is_closed_and_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(current_chrome.LANE_ENV, current_chrome.LANE)
    browser = _Browser("149.0.7827.55")
    with pytest.raises(current_chrome.CurrentChromeError, match="not the pinned"):
        current_chrome.confirm(browser)
    assert browser.closed is True
    current_chrome.confirm(_Browser(current_chrome.pinned_version()))
