"""The current-Chrome lane: one pinned Chrome for Testing build.

`THERAPY_BROWSER=current-chrome` makes every Chromium launch of the DOM and e2e
lanes use the build pinned in `tests/chrome-for-testing.json`. Anything short of
that exact build is an error: a missing install, another version, an unknown
value of the variable. No launch falls back to Playwright's bundled Chromium.

Install the pinned build with `make chrome-for-testing`; move the pin with
`tests/scripts/install_chrome_for_testing.py --update`.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Final, Protocol

LANE_ENV: Final = "THERAPY_BROWSER"
LANE: Final = "current-chrome"
DIR_ENV: Final = "THERAPY_CHROME_FOR_TESTING_DIR"
PIN_FILE: Final = Path(__file__).parents[1] / "chrome-for-testing.json"
INSTALL: Final = "make chrome-for-testing"

_BINARIES: Final = {
    "linux64": Path("chrome-linux64") / "chrome",
    "mac-arm64": Path("chrome-mac-arm64")
    / "Google Chrome for Testing.app"
    / "Contents"
    / "MacOS"
    / "Google Chrome for Testing",
}


class CurrentChromeError(RuntimeError):
    """The current-Chrome lane was asked for and cannot be the pinned build."""


class _Browser(Protocol):
    @property
    def version(self) -> str: ...

    def close(self) -> None: ...


def requested() -> bool:
    value = os.environ.get(LANE_ENV, "")
    if value == "":
        return False
    if value != LANE:
        raise CurrentChromeError(
            f"{LANE_ENV}={value!r} is not a browser lane; the only one is {LANE!r}"
        )
    return True


def pinned_version() -> str:
    return str(json.loads(PIN_FILE.read_text())["version"])


def platform_key() -> str:
    key = {("Linux", "x86_64"): "linux64", ("Darwin", "arm64"): "mac-arm64"}.get(
        (platform.system(), platform.machine())
    )
    if key is None:
        raise CurrentChromeError(
            f"no Chrome for Testing archive is pinned for {platform.system()} {platform.machine()}"
        )
    return key


def install_root() -> Path:
    return Path(
        os.environ.get(DIR_ENV) or Path.home() / ".cache" / "therapy-chrome-for-testing"
    )


def executable() -> Path:
    key = platform_key()
    path = install_root() / pinned_version() / key / _BINARIES[key]
    if not path.is_file():
        raise CurrentChromeError(
            f"Chrome for Testing {pinned_version()} is not installed at {path}; run `{INSTALL}`"
        )
    return path


def installed_version() -> str:
    """The version the pinned executable reports about itself."""
    output = subprocess.run(  # noqa: S603 - the pinned browser binary
        [str(executable()), "--version"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    return output.strip().rsplit(" ", 1)[-1]


def require() -> str:
    """Fail unless the installed build is the pinned one; return its version."""
    version = installed_version()
    if version != pinned_version():
        raise CurrentChromeError(
            f"{executable()} is Chrome {version}, not the pinned {pinned_version()}; run `{INSTALL}`"
        )
    return version


def launch_options(default: dict[str, str] | None = None) -> dict[str, str]:
    """Launch keywords for a Chromium of this run's lane."""
    if requested():
        return {"executable_path": str(executable())}
    return dict(default or {})


def confirm(browser: _Browser) -> None:
    """A browser launched for the current-Chrome lane is the pinned build."""
    if requested() and browser.version != pinned_version():
        version = browser.version
        browser.close()
        raise CurrentChromeError(
            f"the launched browser is {version}, not the pinned {pinned_version()}"
        )
