"""Whether a call may take new work, decided by whoever owns the sign-ins.

Without accounts nothing is installed and every call takes work as before.
"""

from __future__ import annotations

from collections.abc import Callable

PeerAdmission = Callable[[str], bool]
PeerUse = Callable[[str], None]

_admission: PeerAdmission | None = None
_use: PeerUse | None = None


def install(check: PeerAdmission) -> Callable[[], None]:
    global _admission
    previous = _admission
    _admission = check

    def restore() -> None:
        global _admission
        _admission = previous

    return restore


def current() -> PeerAdmission | None:
    return _admission


def install_use(use: PeerUse) -> Callable[[], None]:
    global _use
    previous = _use
    _use = use

    def restore() -> None:
        global _use
        _use = previous

    return restore


def note_use(pc_id: str) -> None:
    """A call was used: what its sign-in counts as use keeps the app from locking."""
    if _use is not None:
        _use(pc_id)
