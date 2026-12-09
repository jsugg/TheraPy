"""A platform authenticator in software: what a phone's fingerprint or face unlock returns."""

from __future__ import annotations

import hashlib
import json
import secrets
import struct
from base64 import urlsafe_b64encode

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

_USER_PRESENT = 0x01
_USER_VERIFIED = 0x04
_ATTESTED = 0x40


def b64url(raw: bytes) -> str:
    return urlsafe_b64encode(raw).rstrip(b"=").decode()


class FakePasskey:
    def __init__(self, *, rp_id: str, origin: str) -> None:
        self.rp_id = rp_id
        self.origin = origin
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.credential_id = secrets.token_bytes(16)
        self.sign_count = 0

    def _client_data(self, kind: str, challenge: str, origin: str | None) -> bytes:
        return json.dumps(
            {"type": kind, "challenge": challenge, "origin": origin or self.origin}
        ).encode()

    def _auth_data(self, flags: int, rp_id: str | None, tail: bytes = b"") -> bytes:
        rp_hash = hashlib.sha256((rp_id or self.rp_id).encode()).digest()
        return rp_hash + bytes([flags]) + struct.pack(">I", self.sign_count) + tail

    def cose_key(self, algorithm: int = -7) -> bytes:
        """The credential's public key as the authenticator data carries it (COSE, CBOR)."""
        numbers = self.key.public_key().public_numbers()
        alg = b"\x26" if algorithm == -7 else b"\x39\x01\x00"
        return (
            b"\xa5\x01\x02\x03"
            + alg
            + b"\x20\x01\x21\x58\x20"
            + numbers.x.to_bytes(32, "big")
            + b"\x22\x58\x20"
            + numbers.y.to_bytes(32, "big")
        )

    def register(
        self,
        challenge: str,
        *,
        origin: str | None = None,
        cose: bytes | None = None,
        cose_algorithm: int = -7,
        spki_of: FakePasskey | None = None,
    ) -> dict[str, object]:
        """What `navigator.credentials.create` hands the page, as the page posts it."""
        attested = (
            bytes(16)
            + struct.pack(">H", len(self.credential_id))
            + self.credential_id
            + (self.cose_key(cose_algorithm) if cose is None else cose)
        )
        public_key = (spki_of or self).key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return {
            "credential_id": b64url(self.credential_id),
            "client_data_json": b64url(
                self._client_data("webauthn.create", challenge, origin)
            ),
            "authenticator_data": b64url(
                self._auth_data(
                    _USER_PRESENT | _USER_VERIFIED | _ATTESTED, None, attested
                )
            ),
            "public_key": b64url(public_key),
            "algorithm": -7,
        }

    def unlock(
        self,
        challenge: str,
        *,
        verified: bool = True,
        origin: str | None = None,
        rp_id: str | None = None,
        count: int | None = None,
    ) -> dict[str, object]:
        """What `navigator.credentials.get` hands the page, as the page posts it."""
        self.sign_count = self.sign_count + 1 if count is None else count
        flags = _USER_PRESENT | (_USER_VERIFIED if verified else 0)
        auth_data = self._auth_data(flags, rp_id)
        client_data = self._client_data("webauthn.get", challenge, origin)
        signature = self.key.sign(
            auth_data + hashlib.sha256(client_data).digest(),
            ec.ECDSA(hashes.SHA256()),
        )
        return {
            "credential_id": b64url(self.credential_id),
            "client_data_json": b64url(client_data),
            "authenticator_data": b64url(auth_data),
            "signature": b64url(signature),
        }
