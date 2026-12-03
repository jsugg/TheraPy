"""Offline pre-deploy checks. This does not certify a running VPS or encryption at rest."""

from __future__ import annotations

import argparse
import datetime as dt
import ipaddress
import os
import re
import socket
import ssl
import stat
import sys
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from cryptography import x509


class InvalidConfig(ValueError):
    pass


def _required(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise InvalidConfig(f"{name}: required")
    return value


def _path(
    raw: str,
    name: str,
    *,
    directory: bool = False,
    private: bool = True,
    nonempty: bool = True,
) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        raise InvalidConfig(f"{name}: absolute path required")
    try:
        info = path.lstat()
        expected = stat.S_ISDIR if directory else stat.S_ISREG
        if not expected(info.st_mode) or info.st_uid != os.geteuid():
            raise InvalidConfig(
                f"{name}: must be owned by the validating user and have the expected type"
            )
        forbidden = 0o077 if private else 0o022
        if stat.S_IMODE(info.st_mode) & forbidden:
            raise InvalidConfig(f"{name}: unsafe permissions")
        if directory:
            if stat.S_IMODE(info.st_mode) & 0o700 != 0o700:
                raise InvalidConfig(f"{name}: owner read/write/search required")
        elif (nonempty and not info.st_size) or not info.st_mode & stat.S_IRUSR:
            raise InvalidConfig(f"{name}: nonempty owner-readable file required")
        for parent in path.parents:
            parent_info = parent.lstat()
            if not stat.S_ISDIR(parent_info.st_mode):
                raise InvalidConfig(f"{name}: symlinked parent directory")
            if parent_info.st_uid not in {0, os.geteuid()}:
                raise InvalidConfig(f"{name}: untrusted parent directory owner")
            if parent_info.st_mode & 0o022 and not parent_info.st_mode & stat.S_ISVTX:
                raise InvalidConfig(f"{name}: writable parent directory")
    except OSError as exc:
        raise InvalidConfig(f"{name}: inaccessible path") from exc
    return path


def _data_tree(path: Path) -> None:
    # scandir reports access errors instead of silently skipping unreadable trees.
    with os.scandir(path) as entries:
        for entry in entries:
            child = _path(
                entry.path,
                "THERAPY_DATA_DIR",
                directory=entry.is_dir(follow_symlinks=False),
                nonempty=False,
            )
            if entry.is_dir(follow_symlinks=False):
                _data_tree(child)


def _load_env(path: Path) -> dict[str, str]:
    _path(str(path), "env-file")
    contents = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if "\r" in contents:
        raise InvalidConfig("env-file: bare carriage return is not supported")
    values: dict[str, str] = {}
    for number, line in enumerate(contents.split("\n"), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, separator, raw = line.partition("=")
        if not separator or not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
            raise InvalidConfig(f"env-file: invalid assignment on line {number}")
        if not re.fullmatch(r"[^\s#'\"$`\\]*", raw) or name in values:
            raise InvalidConfig(
                f"env-file: unsupported value or duplicate on line {number}"
            )
        values[name] = raw
    values.update(os.environ)
    return values


def _host_identity(host: str) -> str | ipaddress.IPv4Address | ipaddress.IPv6Address:
    normalized = host.lower().rstrip(".")
    try:
        address = ipaddress.ip_address(normalized.split("%", 1)[0])
    except ValueError:
        try:
            return ipaddress.IPv4Address(socket.inet_aton(normalized))
        except OSError:
            return normalized
    if isinstance(address, ipaddress.IPv6Address):
        return address.ipv4_mapped or address
    return address


def validate(env: Mapping[str, str]) -> None:
    if _required(env, "THERAPY_AUTH") != "required":
        raise InvalidConfig("THERAPY_AUTH: must be required")
    if (
        env.get("THERAPY_GOOGLE_ISSUER", "https://accounts.google.com").rstrip("/")
        != "https://accounts.google.com"
    ):
        raise InvalidConfig("THERAPY_GOOGLE_ISSUER: trusted Google issuer required")
    _required(env, "THERAPY_GOOGLE_CLIENT_ID")
    secret = _path(
        _required(env, "THERAPY_GOOGLE_CLIENT_SECRET_FILE"),
        "THERAPY_GOOGLE_CLIENT_SECRET_FILE",
    )
    if not secret.read_text(encoding="utf-8").strip():
        raise InvalidConfig("THERAPY_GOOGLE_CLIENT_SECRET_FILE: empty secret")
    try:
        origin = urlsplit(_required(env, "THERAPY_PUBLIC_URL"))
        _ = origin.port
    except ValueError as exc:
        raise InvalidConfig("THERAPY_PUBLIC_URL: malformed origin") from exc
    if (
        origin.scheme != "https"
        or not origin.hostname
        or origin.username
        or origin.password
        or origin.path not in ("", "/")
        or origin.query
        or origin.fragment
    ):
        raise InvalidConfig("THERAPY_PUBLIC_URL: HTTPS origin required")
    if len(_required(env, "THERAPY_TURN_PASSWORD")) < 32:
        raise InvalidConfig("THERAPY_TURN_PASSWORD: at least 32 characters required")
    provider = _required(env, "THERAPY_LLM")
    provider_key = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }.get(provider)
    if provider_key is None:
        raise InvalidConfig(
            "THERAPY_LLM: hosted provider must be anthropic or openrouter"
        )
    _required(env, provider_key)
    data = _path(_required(env, "THERAPY_DATA_DIR"), "THERAPY_DATA_DIR", directory=True)
    try:
        _data_tree(data)
    except OSError as exc:
        raise InvalidConfig("THERAPY_DATA_DIR: unreadable data tree") from exc
    try:
        backup = urlsplit(_required(env, "THERAPY_VPS_BACKUP_TARGET"))
        _ = backup.port
    except ValueError as exc:
        raise InvalidConfig("THERAPY_VPS_BACKUP_TARGET: malformed target") from exc
    host = backup.hostname or ""
    backup_host = _host_identity(host)
    if isinstance(backup_host, str):
        local = backup_host in {"localhost", "localhost.localdomain"}
    else:
        local = backup_host.is_loopback or backup_host.is_unspecified
    local = local or backup_host == _host_identity(origin.hostname)
    if (
        backup.scheme != "ssh"
        or not host
        or local
        or backup.password
        or backup.path in ("", "/")
        or backup.query
        or backup.fragment
    ):
        raise InvalidConfig(
            "THERAPY_VPS_BACKUP_TARGET: off-host ssh:// target with absolute path required"
        )
    cert = _path(
        _required(env, "THERAPY_VPS_TLS_CERT_FILE"),
        "THERAPY_VPS_TLS_CERT_FILE",
        private=False,
    )
    key = _path(_required(env, "THERAPY_VPS_TLS_KEY_FILE"), "THERAPY_VPS_TLS_KEY_FILE")
    certificate_bytes = cert.read_bytes()
    if not re.fullmatch(
        rb"\s*(?:-----BEGIN CERTIFICATE-----\s+[A-Za-z0-9+/=\s]+-----END CERTIFICATE-----\s*)+",
        certificate_bytes,
    ):
        raise InvalidConfig(
            "THERAPY_VPS_TLS_CERT_FILE: certificate-only PEM chain required"
        )
    try:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key, password=lambda: "")
    except (OSError, ValueError) as exc:
        raise InvalidConfig(
            "THERAPY_VPS_TLS_KEY_FILE: invalid certificate/key pair"
        ) from exc
    try:
        certificate = x509.load_pem_x509_certificates(certificate_bytes)[0]
        now = dt.datetime.now(dt.UTC)
        if (
            not certificate.not_valid_before_utc
            <= now
            < certificate.not_valid_after_utc
        ):
            raise InvalidConfig(
                "THERAPY_VPS_TLS_CERT_FILE: certificate outside validity period"
            )
        names = certificate.extensions.get_extension_for_class(
            x509.SubjectAlternativeName
        ).value
        try:
            address = ipaddress.ip_address(origin.hostname)
        except ValueError:
            matches = origin.hostname.lower() in [
                name.lower() for name in names.get_values_for_type(x509.DNSName)
            ]
        else:
            matches = address in names.get_values_for_type(x509.IPAddress)
        if not matches:
            raise InvalidConfig(
                "THERAPY_PUBLIC_URL: certificate must contain the exact hostname in SAN"
            )
    except (ValueError, x509.ExtensionNotFound) as exc:
        if isinstance(exc, InvalidConfig):
            raise
        raise InvalidConfig(
            "THERAPY_VPS_TLS_CERT_FILE: invalid certificate or missing SAN"
        ) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        validate(_load_env(args.env_file))
    except (OSError, ValueError) as error:
        message = (
            str(error)
            if isinstance(error, InvalidConfig)
            else "env-file: unreadable or malformed configuration"
        )
        print(f"VPS config rejected: {message}", file=sys.stderr)
        return 2
    print("VPS config checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
