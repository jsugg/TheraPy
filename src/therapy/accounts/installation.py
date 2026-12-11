"""An installation identifier independent of sign-in authority."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

from therapy.accounts.catalog import ABSOLUTE_SESSION_SECONDS, catalog_for
from therapy.accounts.oidc import public_url

if TYPE_CHECKING:
    from fastapi import Request, Response

INSTALLATION_COOKIE: Final = "__Host-therapy_inst"
_LOCAL_INSTALLATION_COOKIE: Final = "therapy_inst"
_COOKIE_VALUE: Final = re.compile(r"([A-Za-z0-9_-]{43})\.([a-f0-9]{64})")


@lru_cache
def _key(directory: Path) -> bytes:
    path = directory / "installation.key"
    try:
        return path.read_bytes()
    except FileNotFoundError:
        with NamedTemporaryFile(dir=directory) as file:
            file.write(secrets.token_bytes(32))
            file.flush()
            os.fsync(file.fileno())
            try:
                os.link(file.name, path)
            except FileExistsError:
                pass
        return path.read_bytes()


def _cookie_attributes(request: Request) -> tuple[str, bool] | None:
    configured = public_url()
    if request.url.scheme == "https" or (configured and urlsplit(configured).scheme == "https"):
        return INSTALLATION_COOKIE, True
    environment = os.getenv("THERAPY_ENVIRONMENT", "").strip().lower()
    if environment in {"", "dev", "development", "test", "acceptance"}:
        if request.url.hostname in {"localhost", "127.0.0.1", "::1"}:
            return _LOCAL_INSTALLATION_COOKIE, False
        if environment in {"test", "acceptance"} and request.url.hostname == "testserver":
            return _LOCAL_INSTALLATION_COOKIE, False
    return None


def _signature(installation_id: str) -> str:
    return hmac.new(_key(catalog_for().directory), installation_id.encode(), hashlib.sha256).hexdigest()


def get_installation_id(request: Request) -> str | None:
    """Return verified browser identity. Authenticated authority comes from the session."""
    attributes = _cookie_attributes(request)
    if attributes is None or (value := request.cookies.get(attributes[0])) is None:
        return None
    match = _COOKIE_VALUE.fullmatch(value)
    if match is None:
        return None
    identity, signature = match.groups()
    return identity if hmac.compare_digest(_signature(identity), signature) else None


def ensure_installation_id(request: Request, response: Response) -> str | None:
    """Mint an identity on sign-in or renew the browser's verified identity."""
    attributes = _cookie_attributes(request)
    if attributes is None:
        return None
    name, secure = attributes
    identity = get_installation_id(request) or secrets.token_urlsafe(32)
    response.set_cookie(
        name,
        f"{identity}.{_signature(identity)}",
        max_age=ABSOLUTE_SESSION_SECONDS,
        path="/",
        secure=secure,
        httponly=True,
        samesite="lax",
    )
    return identity
