"""OpenID Connect sign-in (authorization code with PKCE), as Google offers it.

Configuration comes from the environment; the client secret is read from a
file so it never sits in the repository or the compose file:

- ``THERAPY_PUBLIC_URL``: the address people open, e.g. ``https://therapy.example``.
- ``THERAPY_GOOGLE_CLIENT_ID``
- ``THERAPY_GOOGLE_CLIENT_SECRET_FILE``
- ``THERAPY_GOOGLE_ISSUER`` (default ``https://accounts.google.com``)
"""

from __future__ import annotations

import base64
import hashlib
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast
from urllib.parse import urlencode

import httpx
import jwt

GOOGLE_ISSUER: Final = "https://accounts.google.com"
CALLBACK_PATH: Final = "/api/auth/google/callback"
_TIMEOUT: Final = 10.0

transport: httpx.BaseTransport | None = None
"""Replaced in tests by an in-process provider."""


class SignInFailed(Exception):
    """The provider's answer could not be trusted."""


@dataclass(frozen=True, slots=True)
class Provider:
    issuer: str
    client_id: str
    client_secret: str
    redirect_uri: str

    @property
    def accepted_issuers(self) -> list[str]:
        if self.issuer == GOOGLE_ISSUER:
            return [GOOGLE_ISSUER, "accounts.google.com"]
        return [self.issuer]


@dataclass(frozen=True, slots=True)
class Identity:
    issuer: str
    subject: str
    email: str | None


def public_url() -> str | None:
    value = os.getenv("THERAPY_PUBLIC_URL", "").strip().rstrip("/")
    return value or None


def google() -> Provider | None:
    """The configured Google client, or ``None`` until the owner provides one."""
    client_id = os.getenv("THERAPY_GOOGLE_CLIENT_ID", "").strip()
    secret_file = os.getenv("THERAPY_GOOGLE_CLIENT_SECRET_FILE", "").strip()
    base = public_url()
    if not client_id or not secret_file or base is None:
        return None
    try:
        secret = Path(secret_file).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not secret:
        return None
    return Provider(
        issuer=os.getenv("THERAPY_GOOGLE_ISSUER", GOOGLE_ISSUER).strip().rstrip("/"),
        client_id=client_id,
        client_secret=secret,
        redirect_uri=f"{base}{CALLBACK_PATH}",
    )


def new_verifier() -> str:
    return secrets.token_urlsafe(48)


def challenge_for(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def _client() -> httpx.Client:
    return httpx.Client(transport=transport, timeout=_TIMEOUT)


def _discover(client: httpx.Client, provider: Provider) -> dict[str, Any]:
    response = client.get(f"{provider.issuer}/.well-known/openid-configuration")
    response.raise_for_status()
    return cast(dict[str, Any], response.json())


def authorization_url(
    provider: Provider, *, state: str, nonce: str, verifier: str
) -> str:
    with _client() as client:
        endpoint = str(_discover(client, provider)["authorization_endpoint"])
    query = urlencode(
        {
            "client_id": provider.client_id,
            "redirect_uri": provider.redirect_uri,
            "response_type": "code",
            "scope": "openid email",
            "state": state,
            "nonce": nonce,
            "code_challenge": challenge_for(verifier),
            "code_challenge_method": "S256",
            "prompt": "select_account",
        }
    )
    return f"{endpoint}?{query}"


def redeem(provider: Provider, *, code: str, verifier: str, nonce: str) -> Identity:
    """Exchange the code and verify the ID token it returns."""
    try:
        with _client() as client:
            metadata = _discover(client, provider)
            response = client.post(
                str(metadata["token_endpoint"]),
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "code_verifier": verifier,
                    "redirect_uri": provider.redirect_uri,
                    "client_id": provider.client_id,
                    "client_secret": provider.client_secret,
                },
            )
            response.raise_for_status()
            id_token = str(response.json()["id_token"])
            keys = client.get(str(metadata["jwks_uri"]))
            keys.raise_for_status()
        key_set = jwt.PyJWKSet.from_dict(keys.json())
        kid = jwt.get_unverified_header(id_token).get("kid")
        signing_key = next(key for key in key_set.keys if key.key_id == kid)
        claims: dict[str, Any] = jwt.decode(
            id_token,
            signing_key.key,
            algorithms=["RS256"],
            audience=provider.client_id,
            issuer=provider.accepted_issuers,
            options={"require": ["iss", "aud", "sub", "exp", "iat"]},
            leeway=30,
        )
    except (
        httpx.HTTPError,
        jwt.PyJWTError,
        KeyError,
        StopIteration,
        ValueError,
    ) as exc:
        raise SignInFailed(type(exc).__name__) from exc
    if not secrets.compare_digest(str(claims.get("nonce", "")), nonce):
        raise SignInFailed("nonce")
    email = claims.get("email") if claims.get("email_verified") is True else None
    return Identity(
        issuer=provider.issuer,
        subject=str(claims["sub"]),
        email=None if email is None else str(email),
    )
