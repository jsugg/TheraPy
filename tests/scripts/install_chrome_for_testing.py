#!/usr/bin/env python3
"""Install, or re-pin, the current-Chrome lane's Chrome for Testing build.

    install_chrome_for_testing.py            install the pinned build for this platform
    install_chrome_for_testing.py --update   pin Google's current Stable build, then install it

The pin is `tests/chrome-for-testing.json`: a version and, per platform, the
archive's URL and sha256. An archive whose hash differs from the pin is refused.
`--update` downloads every pinned platform's archive to record its hash; commit
the changed file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.utils import current_chrome

STABLE = "https://googlechromelabs.github.io/chrome-for-testing/last-known-good-versions-with-downloads.json"
PLATFORMS = ("linux64", "mac-arm64")


def _download(url: str, target: Path) -> str:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=300) as response, target.open("wb") as out:  # noqa: S310
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def _update() -> None:
    with urllib.request.urlopen(STABLE, timeout=60) as response:  # noqa: S310
        stable = json.load(response)["channels"]["Stable"]
    urls = {item["platform"]: item["url"] for item in stable["downloads"]["chrome"]}
    archives: dict[str, dict[str, str]] = {}
    with tempfile.TemporaryDirectory() as scratch:
        for key in PLATFORMS:
            archives[key] = {
                "url": urls[key],
                "sha256": _download(urls[key], Path(scratch) / f"{key}.zip"),
            }
    pin: dict[str, object] = {
        "channel": "Stable",
        "version": str(stable["version"]),
        "archives": archives,
    }
    current_chrome.PIN_FILE.write_text(json.dumps(pin, indent=2) + "\n")
    print(f"pinned Chrome for Testing {stable['version']}")


def _install() -> None:
    pin = json.loads(current_chrome.PIN_FILE.read_text())
    key = current_chrome.platform_key()
    archive = pin["archives"][key]
    target = current_chrome.install_root() / pin["version"] / key
    try:
        print(f"Chrome for Testing {current_chrome.require()} is already installed")
    except current_chrome.CurrentChromeError:
        pass
    else:
        return
    with tempfile.TemporaryDirectory() as scratch:
        zipped = Path(scratch) / "chrome.zip"
        digest = _download(archive["url"], zipped)
        if digest != archive["sha256"]:
            raise SystemExit(
                f"{archive['url']} has sha256 {digest}, the pin says {archive['sha256']}"
            )
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        with zipfile.ZipFile(zipped) as bundle:
            for member in bundle.infolist():
                extracted = Path(bundle.extract(member, target))
                mode = member.external_attr >> 16
                if stat.S_ISLNK(mode):
                    link = extracted.read_text()
                    extracted.unlink()
                    extracted.symlink_to(link)
                elif mode:
                    extracted.chmod(mode & 0o777)
    print(
        f"installed Chrome for Testing {current_chrome.require()} at {current_chrome.executable()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--update", action="store_true", help="pin Google's current Stable build first"
    )
    if parser.parse_args().update:
        _update()
    _install()


if __name__ == "__main__":
    main()
