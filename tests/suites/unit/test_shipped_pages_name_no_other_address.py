"""The shipped client may name no address but its own server.

A request from a public page to `localhost` makes Chrome 142 and later ask the
person for "Access other apps and services on this device".
"""

import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[3] / "src/therapy/server/static"
ADDRESS = re.compile(
    r"\b(?:https?|wss?):(?:\\?/){2}([^/\s\"'`<>)\\]+)|\b(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])",
)
# XML namespaces, and the helpline directory a person may choose to open.
NOT_REQUESTED = {"www.w3.org", "findahelpline.com"}


def foreign_addresses(source: str) -> set[str]:
    return {name or local for name, local in ADDRESS.findall(source)} - NOT_REQUESTED


def shipped() -> list[Path]:
    return sorted(
        path
        for path in STATIC.rglob("*")
        if path.suffix in {".css", ".html", ".js", ".webmanifest"} and "vendor" not in path.parts
    )


def test_no_shipped_file_names_another_address() -> None:
    named = {
        str(path.relative_to(STATIC)): found
        for path in shipped()
        if (found := foreign_addresses(path.read_text(encoding="utf-8")))
    }
    assert len(shipped()) > 40
    assert named == {}


@pytest.mark.parametrize("source", [
    'fetch("http://localhost:9099/")',
    "new WebSocket(`wss://example.test/live`)",
    'const host = "127.0.0.1";',
    r'"https:\/\/example.test\/a"',
])
def test_the_check_sees_an_added_address(source: str) -> None:
    assert foreign_addresses(source)
