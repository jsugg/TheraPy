"""An immutable snapshot of the public shell and its service worker."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

if TYPE_CHECKING:
    from therapy.extensions import ExtensionAsset, ExtensionPushType

_MANIFEST_SCHEMA = 2
MANIFEST_HEADER = "X-Therapy-Shell-Manifest"
ACCOUNT_FILES = frozenset({"/signin.html", "/ui/signin.js", "/ui/account-gate.js", "/ui/owner-accounts.js"})
_PUBLIC_PATH = re.compile(r"(?:/[a-zA-Z0-9_.-]+)+")
_SHELL_ALIAS = re.compile(r"/_shell/([a-f0-9]{64})(/.*)")
_SHELL_REFERENCE = re.compile(r'((?:src|href)="/)([^"?#]+)"')
_PUSH_TYPE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_I18N_SCRIPT = re.compile(r'(<script src="/(?:capture-v62|ui)/i18n\.js"></script>)')


@dataclass(frozen=True, slots=True)
class ShellAsset:
    content: bytes
    media_type: str
    digest: str

    @property
    def etag(self) -> str:
        return f'"{self.digest}"'


@dataclass(frozen=True, slots=True)
class ShellManifest:
    version: str
    assets: Mapping[str, ShellAsset]

    @property
    def cache_name(self) -> str:
        return f"therapy-shell-{self.version}"


def _asset(path: str, content: bytes) -> ShellAsset:
    media_type = (
        "application/javascript" if path == "/sw.js"
        else "text/javascript" if path.endswith((".js", ".mjs"))
        else "application/manifest+json" if path.endswith(".webmanifest")
        else mimetypes.guess_type(path)[0] or "application/octet-stream"
    )
    return ShellAsset(content, media_type, hashlib.sha256(content).hexdigest())


def _path_valid(path: str) -> bool:
    return _PUBLIC_PATH.fullmatch(path) is not None and all(
        part not in {".", ".."} for part in path[1:].split("/")
    )


def split_shell_alias(public_path: str) -> tuple[str, str] | None:
    match = _SHELL_ALIAS.fullmatch(public_path)
    if match is None or not _path_valid(match[2]):
        return None
    return match[1], match[2]


def _shell_vendor_root(root: Path, vendor_root: Path | None = None) -> Path:
    """Resolve where immutable /vendor/vad/ blobs are stored.

    Deployments keep them under `<root>/vendor-blobs`. Isolated test runs may
    point `THERAPY_SHELL_VENDOR_CACHE_DIR` at one shared content-addressed
    directory so throwaway data dirs do not rewrite the same ~16 MB assets.
    """
    if vendor_root is not None:
        return vendor_root
    shared = os.environ.get("THERAPY_SHELL_VENDOR_CACHE_DIR")
    if shared:
        return Path(shared)
    return root / "vendor-blobs"


class ShellManifestArchive:
    """Keep version-pinned assets readable across process deployments."""

    def __init__(
        self,
        root: Path,
        *,
        accounts_enabled: bool,
        vendor_root: Path | None = None,
    ) -> None:
        self._directory = root / ("accounts" if accounts_enabled else "legacy")
        self._vendor_directory = _shell_vendor_root(root, vendor_root)

    def persist(self, manifest: ShellManifest) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        destination = self._directory / f"{manifest.version}.zip"
        try:
            os.utime(destination)
        except FileNotFoundError:
            with NamedTemporaryFile(dir=self._directory, delete=False) as pending:
                scratch = Path(pending.name)
                try:
                    with ZipFile(pending, "w") as archive:
                        for path, asset in manifest.assets.items():
                            if path in {"/", "/sw.js"}:
                                continue
                            if path.startswith("/vendor/vad/"):
                                self._persist_vendor(asset)
                                archive.writestr("vendor-digests" + path, asset.digest)
                            else:
                                archive.writestr(path.lstrip("/"), asset.content)
                    pending.flush()
                    os.fsync(pending.fileno())
                    os.replace(scratch, destination)
                finally:
                    scratch.unlink(missing_ok=True)
        releases: list[tuple[int, Path]] = []
        for path in self._directory.glob("*.zip"):
            if path == destination:
                continue
            try:
                releases.append((path.stat().st_mtime_ns, path))
            except FileNotFoundError:
                continue
        # Several publications can share a filesystem tick. Hash order isn't release order.
        releases.sort(reverse=True)
        if releases and destination.stat().st_mtime_ns <= releases[0][0]:
            newest = releases[0][0] + 1
            os.utime(destination, ns=(newest, newest))
        for _, obsolete in releases[9:]:
            obsolete.unlink(missing_ok=True)

    def _persist_vendor(self, asset: ShellAsset) -> None:
        self._vendor_directory.mkdir(parents=True, exist_ok=True)
        destination = self._vendor_directory / asset.digest
        if destination.is_file():
            return
        with NamedTemporaryFile(dir=self._vendor_directory, delete=False) as pending:
            scratch = Path(pending.name)
            try:
                pending.write(asset.content)
                pending.flush()
                os.fsync(pending.fileno())
                os.replace(scratch, destination)
            finally:
                scratch.unlink(missing_ok=True)

    def lookup(self, public_path: str) -> tuple[str, ShellAsset] | None:
        alias = split_shell_alias(public_path)
        if alias is None:
            return None
        version, path = alias
        try:
            with ZipFile(self._directory / f"{version}.zip") as archive:
                if path.startswith("/vendor/vad/"):
                    digest = archive.read("vendor-digests" + path).decode("ascii")
                    if re.fullmatch(r"[a-f0-9]{64}", digest) is None:
                        return None
                    content = (self._vendor_directory / digest).read_bytes()
                else:
                    content = archive.read(path.lstrip("/"))
        except (FileNotFoundError, BadZipFile, KeyError):
            return None
        return version, _asset(path, content)


def _pin_document(html: str, version: str, assets: Mapping[str, ShellAsset]) -> str:
    def pin(match: re.Match[str]) -> str:
        path = "/" + match[2]
        if path in assets and not path.endswith(".html") and path != "/sw.js":
            return f'{match[1]}_shell/{version}{path}"'
        return match[0]

    return _SHELL_REFERENCE.sub(pin, html)


def _shell_entries(worker: str, name: str) -> tuple[str, ...]:
    match = re.search(rf"^const {name} = \[(.*?)\];", worker, re.M | re.S)
    if match is None:
        raise ValueError(f"Service worker is missing {name}")
    lines = re.sub(r"//[^\n]*", "", match[1])
    return tuple(re.findall(r'"(/[^"]*)"', lines))


def _with_shell_entries(worker: str, name: str, urls: tuple[str, ...]) -> str:
    return re.sub(
        rf"^const {name} = \[.*?\];",
        lambda _: f"const {name} = {json.dumps(urls)};",
        worker,
        count=1,
        flags=re.M | re.S,
    )


def build_shell_manifest(
    static_dir: Path,
    *,
    accounts_enabled: bool,
    extension_assets: tuple[ExtensionAsset, ...] = (),
    push_types: tuple[ExtensionPushType, ...] = (),
    presentation_enabled: bool = False,
) -> ShellManifest:
    core_files = {
        "/" + file.relative_to(static_dir).as_posix(): file
        for file in static_dir.rglob("*")
        if file.is_file()
    }
    assets = {
        path: _asset(path, file.read_bytes())
        for path, file in core_files.items()
        if accounts_enabled or path not in ACCOUNT_FILES
    }
    html = assets["/index.html"].content.decode()
    if presentation_enabled:
        html = html.replace("<head>", '<head>\n  <meta name="therapy-presentation-receipts" content="1">', 1)
    if accounts_enabled:
        html = html.replace("<script src=", '<script src="/ui/account-gate.js"></script>\n  <script src=', 1)
    required_extensions: list[str] = []
    optional_extensions: list[str] = []
    scripts: list[str] = []
    for entry in extension_assets:
        path = entry.url
        if (
            not _path_valid(path)
            or path in core_files
            or path in assets
            or path in {"/health", "/ready", "/api", "/docs", "/redoc", "/openapi.json"}
            or path.startswith(("/api/", "/vendor/", "/_shell/"))
        ):
            raise ValueError(f"Extension asset conflicts with the shell: {path!r}")
        if entry.synchronous_script:
            if not entry.required or not path.endswith(".js"):
                raise ValueError("Synchronous extension scripts must be required JavaScript assets")
            scripts.append(f'<script src="{path}"></script>')
        if entry.required or entry.file.exists():
            assets[path] = _asset(path, entry.file.read_bytes())
        (required_extensions if entry.required else optional_extensions).append(path)
    if scripts:
        html, inserted = _I18N_SCRIPT.subn(lambda match: match[0] + "\n  " + "\n  ".join(scripts), html, count=1)
        if not inserted:
            raise ValueError("The shell must load i18n before extension scripts")

    protocols: dict[str, dict[str, int | str]] = {}
    for descriptor in push_types:
        if (
            not _PUSH_TYPE.fullmatch(descriptor.type)
            or descriptor.type in {"answer_available", "reflection_available"}
            or descriptor.type in protocols
            or descriptor.protocol < 1
            or not _path_valid(descriptor.display_check_url)
            or not descriptor.display_check_url.startswith("/api/")
        ):
            raise ValueError(f"Invalid extension push type: {descriptor.type!r}")
        protocols[descriptor.type] = {"protocol": descriptor.protocol, "displayCheck": descriptor.display_check_url}

    worker = assets["/sw.js"].content.decode()
    required = (*_shell_entries(worker, "SHELL"), "/index.html", *required_extensions)
    optional = (*_shell_entries(worker, "OPTIONAL_SHELL"), *optional_extensions)
    paths = {path: asset.digest for path, asset in sorted(assets.items())}
    paths["/index.html"] = hashlib.sha256(html.encode()).hexdigest()
    digest = hashlib.sha256(
        json.dumps([_MANIFEST_SCHEMA, paths, required, optional, protocols], sort_keys=True).encode()
    ).hexdigest()
    cache_name = "therapy-shell-" + digest
    html, replaced = re.subn(
        r'(<meta name="therapy-shell-version" content=")[^"]+">',
        rf'\g<1>{cache_name}">',
        html,
        count=1,
    )
    if not replaced:
        raise ValueError("The shell is missing its manifest meta tag")
    for path, current in tuple(assets.items()):
        if path.endswith(".html"):
            document = html if path == "/index.html" else current.content.decode()
            assets[path] = _asset(path, _pin_document(document, digest, assets).encode())
    assets["/"] = assets["/index.html"]
    missing = set(required) - assets.keys()
    if missing:
        raise ValueError(f"Required shell assets are missing: {sorted(missing)}")
    worker = _with_shell_entries(worker, "SHELL", required)
    worker = _with_shell_entries(worker, "OPTIONAL_SHELL", optional)
    worker = re.sub(r'^const CACHE = "[^"]+";$', f'const CACHE = "{cache_name}";', worker, flags=re.M)
    worker = worker.replace("const ASSET_DIGESTS = null;", "const ASSET_DIGESTS = " + json.dumps({
        path: asset.digest for path, asset in sorted(assets.items()) if path != "/sw.js"
    }) + ";")
    worker = worker.replace("const PUSH_TYPES = {};", f"const PUSH_TYPES = {json.dumps(protocols)};")
    assets["/sw.js"] = _asset("/sw.js", worker.encode())
    return ShellManifest(digest, MappingProxyType(assets))
