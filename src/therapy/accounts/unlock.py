"""Checks behind the app lock: the PIN's hash and the device's fingerprint or face (WebAuthn).

Registration asks for no attestation: the key kept is the one in the
authenticator data's credential (a COSE key), and the page's copy of it
(``getPublicKey()``, SubjectPublicKeyInfo) must be that same key. What is
verified is what makes an unlock genuine: the challenge, the origin, the
relying party, user verification, and the signature. Nothing here proves which
hardware holds the key.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import struct
from base64 import urlsafe_b64decode, urlsafe_b64encode
from dataclasses import dataclass
from typing import Final, cast

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa

ES256: Final = -7
RS256: Final = -257
ALGORITHMS: Final = (ES256, RS256)

_USER_PRESENT: Final = 0x01
_USER_VERIFIED: Final = 0x04
_ATTESTED: Final = 0x40
_EXTENSIONS: Final = 0x80

_SCRYPT: Final = {"n": 2**14, "r": 8, "p": 1}
PASSWORD_SCRYPT: Final = {"n": 2**15, "r": 8, "p": 1}
_UNKNOWN_SALT: Final = secrets.token_bytes(16)


class PasskeyRejected(Exception):
    """The fingerprint or face unlock does not prove what it claims."""


def b64url(raw: bytes) -> str:
    return urlsafe_b64encode(raw).rstrip(b"=").decode()


def b64url_decode(text: str) -> bytes:
    try:
        return urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except ValueError as exc:
        raise PasskeyRejected("not base64url") from exc


def hash_pin(pin: str, salt: bytes | None = None) -> tuple[bytes, bytes]:
    salt = salt or secrets.token_bytes(16)
    return salt, hashlib.scrypt(pin.encode(), salt=salt, dklen=32, **_SCRYPT)


def pin_matches(pin: str, salt: bytes, digest: bytes) -> bool:
    return hmac.compare_digest(hash_pin(pin, salt)[1], digest)


@dataclass(frozen=True, slots=True)
class PasswordHash:
    salt: bytes
    digest: bytes
    n: int = PASSWORD_SCRYPT["n"]
    r: int = PASSWORD_SCRYPT["r"]
    p: int = PASSWORD_SCRYPT["p"]


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(
        password.encode(), salt=salt, n=n, r=r, p=p, maxmem=256 * r * n, dklen=32
    )


def hash_password(password: str) -> PasswordHash:
    salt = secrets.token_bytes(16)
    return PasswordHash(salt, _scrypt(password, salt, **PASSWORD_SCRYPT))


def password_matches(password: str, stored: PasswordHash | None) -> bool:
    """Costs one scrypt whether or not anything is stored, so timing names no account."""
    if stored is None:
        _scrypt(password, _UNKNOWN_SALT, **PASSWORD_SCRYPT)
        return False
    computed = _scrypt(password, stored.salt, stored.n, stored.r, stored.p)
    return hmac.compare_digest(computed, stored.digest)


def _client_data(raw: bytes, kind: str, challenge: str, origin: str) -> None:
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise PasskeyRejected("client data") from exc
    if not isinstance(data, dict):
        raise PasskeyRejected("client data")
    data = cast(dict[str, object], data)
    if data.get("type") != kind:
        raise PasskeyRejected("type")
    if not hmac.compare_digest(str(data.get("challenge", "")), challenge):
        raise PasskeyRejected("challenge")
    if data.get("origin") != origin:
        raise PasskeyRejected("origin")


def _authenticator_data(raw: bytes, rp_id: str) -> tuple[int, int]:
    """The flags and signature count, once the data is for this relying party."""
    if len(raw) < 37:
        raise PasskeyRejected("authenticator data")
    if not hmac.compare_digest(raw[:32], hashlib.sha256(rp_id.encode()).digest()):
        raise PasskeyRejected("relying party")
    flags = raw[32]
    if not flags & _USER_PRESENT or not flags & _USER_VERIFIED:
        raise PasskeyRejected("user not verified")
    return flags, struct.unpack(">I", raw[33:37])[0]


def _load_key(
    public_key: bytes, algorithm: int
) -> ec.EllipticCurvePublicKey | rsa.RSAPublicKey:
    try:
        key = serialization.load_der_public_key(public_key)
    except ValueError as exc:
        raise PasskeyRejected("public key") from exc
    if algorithm == ES256 and isinstance(key, ec.EllipticCurvePublicKey):
        if isinstance(key.curve, ec.SECP256R1):
            return key
    if algorithm == RS256 and isinstance(key, rsa.RSAPublicKey):
        return key
    raise PasskeyRejected("algorithm")


def _cbor_item(raw: bytes, at: int) -> tuple[object, int]:
    """One CBOR item of the kinds a COSE key uses: integers, byte strings, maps."""
    if at >= len(raw):
        raise PasskeyRejected("credential key")
    major, info = raw[at] >> 5, raw[at] & 0x1F
    at += 1
    if info < 24:
        argument = info
    elif info in (24, 25, 26):
        size = 1 << (info - 24)
        if at + size > len(raw):
            raise PasskeyRejected("credential key")
        argument = int.from_bytes(raw[at : at + size], "big")
        at += size
    else:
        raise PasskeyRejected("credential key")
    if major == 0:
        return argument, at
    if major == 1:
        return -1 - argument, at
    if major == 2:
        if at + argument > len(raw):
            raise PasskeyRejected("credential key")
        return raw[at : at + argument], at + argument
    if major == 5:
        entries: dict[object, object] = {}
        for _ in range(argument):
            key, at = _cbor_item(raw, at)
            if not isinstance(key, int) or key in entries:
                raise PasskeyRejected("credential key")
            entries[key], at = _cbor_item(raw, at)
        return entries, at
    raise PasskeyRejected("credential key")


def _credential_key(raw: bytes, algorithm: int, *, extensions: bool) -> bytes:
    """The SubjectPublicKeyInfo of the COSE key in the credential data."""
    cose, end = _cbor_item(raw, 0)
    if not isinstance(cose, dict) or (end != len(raw) and not extensions):
        raise PasskeyRejected("credential key")
    cose = cast(dict[object, object], cose)
    if cose.get(3) != algorithm:
        raise PasskeyRejected("algorithm")
    key: ec.EllipticCurvePublicKey | rsa.RSAPublicKey
    try:
        if algorithm == ES256 and cose.get(1) == 2 and cose.get(-1) == 1:
            x, y = cose.get(-2), cose.get(-3)
            if not (isinstance(x, bytes) and isinstance(y, bytes)):
                raise PasskeyRejected("credential key")
            if len(x) != 32 or len(y) != 32:
                raise PasskeyRejected("credential key")
            key = ec.EllipticCurvePublicNumbers(
                int.from_bytes(x, "big"), int.from_bytes(y, "big"), ec.SECP256R1()
            ).public_key()
        elif algorithm == RS256 and cose.get(1) == 3:
            n, e = cose.get(-1), cose.get(-2)
            if not (isinstance(n, bytes) and isinstance(e, bytes)):
                raise PasskeyRejected("credential key")
            key = rsa.RSAPublicNumbers(
                int.from_bytes(e, "big"), int.from_bytes(n, "big")
            ).public_key()
        else:
            raise PasskeyRejected("credential key")
    except ValueError as exc:
        raise PasskeyRejected("credential key") from exc
    return key.public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )


def verify_registration(
    *,
    client_data_json: bytes,
    authenticator_data: bytes,
    credential_id: bytes,
    public_key: bytes,
    algorithm: int,
    challenge: str,
    origin: str,
    rp_id: str,
) -> int:
    """Check a new fingerprint or face credential; return its signature count."""
    _client_data(client_data_json, "webauthn.create", challenge, origin)
    flags, count = _authenticator_data(authenticator_data, rp_id)
    if not flags & _ATTESTED or len(authenticator_data) < 55:
        raise PasskeyRejected("no credential")
    (length,) = struct.unpack(">H", authenticator_data[53:55])
    if not hmac.compare_digest(authenticator_data[55 : 55 + length], credential_id):
        raise PasskeyRejected("credential")
    _load_key(public_key, algorithm)
    attested = _credential_key(
        authenticator_data[55 + length :],
        algorithm,
        extensions=bool(flags & _EXTENSIONS),
    )
    if not hmac.compare_digest(attested, public_key):
        raise PasskeyRejected("public key is not the credential's")
    return count


def verify_assertion(
    *,
    client_data_json: bytes,
    authenticator_data: bytes,
    signature: bytes,
    public_key: bytes,
    algorithm: int,
    challenge: str,
    origin: str,
    rp_id: str,
    stored_sign_count: int,
) -> int:
    """Check an unlock with a stored credential; return its new signature count."""
    _client_data(client_data_json, "webauthn.get", challenge, origin)
    _, count = _authenticator_data(authenticator_data, rp_id)
    key = _load_key(public_key, algorithm)
    signed = authenticator_data + hashlib.sha256(client_data_json).digest()
    try:
        if isinstance(key, ec.EllipticCurvePublicKey):
            key.verify(signature, signed, ec.ECDSA(hashes.SHA256()))
        else:
            key.verify(signature, signed, padding.PKCS1v15(), hashes.SHA256())
    except InvalidSignature as exc:
        raise PasskeyRejected("signature") from exc
    if (count or stored_sign_count) and count <= stored_sign_count:
        raise PasskeyRejected("signature count went back")
    return count
