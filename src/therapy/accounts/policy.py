"""Which requests need an account, and which only the owner's.

Every ``/api`` route needs a signed-in account unless it is listed here as
public. Routes still bound to the owner's data root alone (the voice paths,
testing hooks, the API docs and account management) answer only the owner
until a later slice moves them. Downloading, restoring or erasing data, and
removing an account, also need a sign-in or unlock from the last ten minutes.
"""

from __future__ import annotations

import re
from typing import Final, Literal

Access = Literal["public", "account", "owner"]

PUBLIC_ROUTES: Final[tuple[tuple[str, str], ...]] = (
    ("GET", "/health"),
    ("GET", "/ready"),
    ("GET", "/"),
    ("GET", "/api/crisis-resources"),
    ("GET", "/api/push/public-key"),
    ("POST", "/api/telemetry/client"),
    ("GET", "/api/auth/me"),
    ("POST", "/api/auth/google/start"),
    ("GET", "/api/auth/google/callback"),
    ("POST", "/api/auth/invitations/inspect"),
    ("POST", "/api/auth/register"),
    ("POST", "/api/auth/sign-in"),
    ("POST", "/api/auth/sign-out"),
    ("GET", "/api/auth/signin-options"),
    ("POST", "/api/auth/password-reset/request"),
    ("POST", "/api/auth/password-reset/inspect"),
    ("POST", "/api/auth/password-reset/confirm"),
)

OWNER_ROUTES: Final[tuple[tuple[str, str], ...]] = (
    ("POST", "/api/offer"),
    ("POST", "/api/voice/candidate"),
    ("POST", "/api/voice/disconnect"),
    ("GET", "/api/ice-config"),
    ("POST", "/api/sessions/{session_id}/voice-retry"),
    ("*", "/api/testing/{rest:path}"),
    ("GET", "/api/auth/invitations"),
    ("POST", "/api/auth/invitations"),
    ("DELETE", "/api/auth/invitations/{invitation_id}"),
    ("GET", "/api/auth/accounts"),
    ("POST", "/api/auth/accounts/{account_id}/disable"),
    ("DELETE", "/api/auth/accounts/{account_id}"),
    ("GET", "/openapi.json"),
    ("GET", "/docs"),
    ("GET", "/docs/oauth2-redirect"),
    ("GET", "/redoc"),
)

RECENT_UNLOCK_ROUTES: Final[tuple[tuple[str, str], ...]] = (
    ("GET", "/api/data/export"),
    ("POST", "/api/data/restore"),
    ("DELETE", "/api/data"),
    ("DELETE", "/api/auth/accounts/{account_id}"),
    ("PUT", "/api/auth/pin"),
    ("POST", "/api/auth/passkeys/options"),
    ("POST", "/api/auth/passkeys"),
)

CROSS_SITE_ALLOWED: Final = frozenset({"/api/auth/google/callback"})

# What a locked sign-in may still reach: its unlock, and the end of a call it
# offered itself (the handler checks the call is its own).
LOCK_EXEMPT: Final = frozenset(
    {
        ("POST", "/api/auth/presence"),
        ("POST", "/api/auth/lock"),
        ("POST", "/api/auth/unlock/pin"),
        ("POST", "/api/auth/unlock/passkey/options"),
        ("POST", "/api/auth/unlock/passkey"),
        ("POST", "/api/voice/disconnect"),
    }
)


def _pattern(template: str) -> re.Pattern[str]:
    parts = re.split(r"(\{[^}]+\})", template)
    regex = "".join(
        (".+" if part.endswith(":path}") else "[^/]+")
        if part.startswith("{")
        else re.escape(part)
        for part in parts
    )
    return re.compile(f"{regex}/?" if template != "/" else "/")


def _compile(
    routes: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    return tuple((method, _pattern(template)) for method, template in routes)


_PUBLIC: Final = _compile(PUBLIC_ROUTES)
_OWNER: Final = _compile(OWNER_ROUTES)
_RECENT_UNLOCK: Final = _compile(RECENT_UNLOCK_ROUTES)
_GUARDED_PREFIXES: Final = ("/api", "/docs", "/redoc", "/openapi.json")


def _matches(
    table: tuple[tuple[str, re.Pattern[str]], ...], method: str, path: str
) -> bool:
    lookup = "GET" if method == "HEAD" else method
    return any(
        (allowed in {"*", lookup}) and pattern.fullmatch(path)
        for allowed, pattern in table
    )


def access_for(method: str, path: str) -> Access:
    if _matches(_OWNER, method, path):
        return "owner"
    if _matches(_PUBLIC, method, path) or not path.startswith(_GUARDED_PREFIXES):
        return "public"
    return "account"


def needs_recent_unlock(method: str, path: str) -> bool:
    return _matches(_RECENT_UNLOCK, method, path)
