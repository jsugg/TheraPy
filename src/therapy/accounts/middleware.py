"""Resolve the signed-in account of each HTTP request and refuse what it may not reach."""

from __future__ import annotations

import json
from http.cookies import SimpleCookie
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

import anyio.to_thread

from therapy.accounts.catalog import SignedIn, catalog_for
from therapy.accounts.oidc import public_url
from therapy.accounts.policy import (
    CROSS_SITE_ALLOWED,
    LOCK_EXEMPT,
    access_for,
    extension_route_for,
    needs_recent_unlock,
)
from therapy.accounts.scope import auth_required, current_account

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

SESSION_COOKIE: Final = "__Host-therapy_sid"


def request_cookie(scope: Scope, name: str) -> str | None:
    for key, value in scope.get("headers", ()):
        if key == b"cookie":
            jar: SimpleCookie = SimpleCookie()
            try:
                jar.load(value.decode("latin-1"))
            except Exception:
                continue
            morsel = jar.get(name)
            if morsel is not None and morsel.value:
                return morsel.value
    return None


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", ()):
        if key == name:
            return value.decode("latin-1")
    return None


_SAFE_METHODS: Final = frozenset({"GET", "HEAD", "OPTIONS"})
_OWN_SITE: Final = frozenset({"same-origin", "none"})


def _own_origin(scope: Scope) -> str:
    configured = public_url()
    if configured is not None:
        parts = urlsplit(configured)
        return f"{parts.scheme}://{parts.netloc}"
    host = _header(scope, b"host") or ""
    return f"{scope.get('scheme', 'http')}://{host}"


def _from_this_origin(scope: Scope, method: str, *, guarded: bool) -> bool:
    """Whether a request may carry the session cookie's authority.

    ``same-site`` is refused too: the public host name's parent domain is not
    on the Public Suffix List, so other customers' hosts are the same site.
    A write without ``Sec-Fetch-Site`` (older browsers) must name this origin
    if it names one; a client that sends neither header is not a browser
    another page can drive.
    """
    site = _header(scope, b"sec-fetch-site")
    if method.upper() not in _SAFE_METHODS:
        if site is not None:
            return site in _OWN_SITE
        origin = _header(scope, b"origin")
        return origin is None or origin == _own_origin(scope)
    return not guarded or site not in ("cross-site", "same-site")


async def _refuse(send: Send, status: int, code: str) -> None:
    body = json.dumps({"detail": code}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"cache-control", b"no-store"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class AccountMiddleware:
    """Put the request's account in scope; with ``THERAPY_AUTH=required``, enforce the policy.

    In legacy mode nothing changes: no account is in scope, so every service
    reads the legacy root, as before accounts.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET"))
        extension = extension_route_for(method, path)
        if not auth_required():
            if extension is not None and extension.access != "public":
                await _refuse(send, 404, "not_available")
            else:
                await self.app(scope, receive, send)
            return
        access = extension.access if extension is not None else access_for(method, path)
        if path not in CROSS_SITE_ALLOWED and not _from_this_origin(
            scope, method, guarded=access != "public" or path.startswith("/api")
        ):
            await _refuse(send, 403, "cross_site")
            return
        signed_in: SignedIn | None = None
        token = request_cookie(scope, SESSION_COOKIE)
        if token is not None:
            catalog = catalog_for()
            lookup = (
                catalog.resolve_session_read_only
                if extension is not None and extension.no_touch_session
                else catalog.resolve_session
            )
            signed_in = await anyio.to_thread.run_sync(lookup, token)
        if access != "public" and signed_in is None:
            await _refuse(send, 401, "signed_out")
            return
        if access == "owner" and not (signed_in is not None and signed_in.is_owner):
            await _refuse(send, 403, "not_available_for_account")
            return
        if (
            access != "public"
            and signed_in is not None
            and signed_in.locked
            and (method.upper(), path.rstrip("/")) not in LOCK_EXEMPT
            and not (extension is not None and extension.lock_exempt)
        ):
            await _refuse(send, 423, "locked")
            return
        # 403, not 401: the sign-in is valid, only this route wants a fresh one.
        if (
            signed_in is not None
            and not signed_in.recently_unlocked
            and needs_recent_unlock(method, path)
        ):
            await _refuse(send, 403, "unlock_required")
            return
        reset = current_account.set(signed_in)
        try:
            await self.app(scope, receive, send)
        finally:
            current_account.reset(reset)


async def admit_websocket(scope: Scope) -> tuple[SignedIn | None, str | None]:
    """The sign-in a WebSocket handshake carries, or why it is refused.

    The rules of a write, as for ``POST /api/offer``: a handshake from another site,
    signed out, or locked is refused. Unlike a write, an Origin whose host is the
    handshake's Host is this app on another of its names.
    """
    if not auth_required():
        return None, None
    scheme = {"ws": "http", "wss": "https"}.get(str(scope.get("scheme")), scope.get("scheme"))
    origin = _header(scope, b"origin")
    # The app answers on more than one name (the public URL and the tailnet's), and a
    # browser need not send Sec-Fetch-Site on a handshake: an Origin naming the host the
    # browser connected to, with the public URL's scheme (TLS ends at the proxy), is this
    # app's own page.
    configured = public_url()
    expected_scheme = urlsplit(configured).scheme if configured is not None else scheme
    host = _header(scope, b"host") or ""
    parts = urlsplit(origin) if origin is not None else None
    own_host = (
        parts is not None
        and host != ""
        and _header(scope, b"sec-fetch-site") is None
        and parts.scheme == expected_scheme
        and parts.netloc == host
    )
    if not own_host and not _from_this_origin({**scope, "scheme": scheme}, "POST", guarded=True):
        return None, "cross_site"
    token = request_cookie(scope, SESSION_COOKIE)
    signed_in = (
        None if token is None
        else await anyio.to_thread.run_sync(catalog_for().resolve_session, token)
    )
    if signed_in is None:
        return None, "signed_out"
    if signed_in.locked:
        return None, "locked"
    return signed_in, None
