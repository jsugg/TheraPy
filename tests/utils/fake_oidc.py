"""An OpenID Connect provider in-process, standing in for Google in tests.

It serves discovery, JWKS and the token endpoint through an httpx transport,
checks the client, the redirect URI and the PKCE verifier like Google does,
and can be told to misbehave (wrong audience, issuer or nonce, an expired or
foreign-signed token) so the relying party's checks are exercised.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm


def _private_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@dataclass
class _Grant:
    subject: str
    email: str | None
    email_verified: bool
    nonce: str
    challenge: str
    redirect_uri: str
    used: bool = False


@dataclass
class FakeIdentityProvider:
    issuer: str = "https://idp.test"
    client_id: str = "therapy-client"
    client_secret: str = "therapy-secret"
    audience: str | None = None
    issuer_claim: str | None = None
    nonce_claim: str | None = None
    lifetime_seconds: int = 300
    sign_with_foreign_key: bool = False
    key: rsa.RSAPrivateKey = field(default_factory=_private_key)
    _grants: dict[str, _Grant] = field(default_factory=dict[str, _Grant])

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def authorize(
        self,
        location: str,
        *,
        subject: str,
        email: str | None = None,
        email_verified: bool = True,
    ) -> str:
        """Play the user consenting at the provider; return the redirect back."""
        query = {
            key: values[0] for key, values in parse_qs(urlsplit(location).query).items()
        }
        assert location.startswith(f"{self.issuer}/authorize?"), location
        assert query["client_id"] == self.client_id
        assert query["response_type"] == "code"
        assert "openid" in query["scope"].split()
        assert query["code_challenge_method"] == "S256"
        code = secrets.token_urlsafe(16)
        self._grants[code] = _Grant(
            subject=subject,
            email=email,
            email_verified=email_verified,
            nonce=query["nonce"],
            challenge=query["code_challenge"],
            redirect_uri=query["redirect_uri"],
        )
        return f"{query['redirect_uri']}?{urlencode({'code': code, 'state': query['state']})}"

    def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/.well-known/openid-configuration":
            return httpx.Response(
                200,
                json={
                    "issuer": self.issuer,
                    "authorization_endpoint": f"{self.issuer}/authorize",
                    "token_endpoint": f"{self.issuer}/token",
                    "jwks_uri": f"{self.issuer}/jwks",
                },
            )
        if path == "/jwks":
            jwk: dict[str, Any] = RSAAlgorithm.to_jwk(
                self.key.public_key(), as_dict=True
            )
            return httpx.Response(
                200, json={"keys": [{**jwk, "kid": "k1", "use": "sig"}]}
            )
        if path == "/token" and request.method == "POST":
            return self._token(request)
        return httpx.Response(404)

    def _token(self, request: httpx.Request) -> httpx.Response:
        form = {
            key: values[0] for key, values in parse_qs(request.content.decode()).items()
        }
        grant = self._grants.get(form.get("code", ""))
        verifier = form.get("code_verifier", "")
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        if (
            grant is None
            or grant.used
            or form.get("grant_type") != "authorization_code"
            or form.get("client_id") != self.client_id
            or form.get("client_secret") != self.client_secret
            or form.get("redirect_uri") != grant.redirect_uri
            or challenge != grant.challenge
        ):
            return httpx.Response(400, json={"error": "invalid_grant"})
        grant.used = True
        now = int(time.time())
        claims: dict[str, object] = {
            "iss": self.issuer_claim or self.issuer,
            "aud": self.audience or self.client_id,
            "sub": grant.subject,
            "nonce": self.nonce_claim or grant.nonce,
            "iat": now - 1,
            "exp": now + self.lifetime_seconds,
        }
        if grant.email is not None:
            claims |= {"email": grant.email, "email_verified": grant.email_verified}
        key = _private_key() if self.sign_with_foreign_key else self.key
        token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "k1"})
        return httpx.Response(200, json={"id_token": token, "token_type": "Bearer"})
