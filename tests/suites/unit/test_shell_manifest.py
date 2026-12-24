import hashlib
import os
from importlib import import_module
from pathlib import Path

import pytest

from therapy.extensions import ExtensionAsset

STATIC = Path(__file__).resolve().parents[3] / "src/therapy/server/static"


def test_shell_snapshots_registered_assets_and_shares_one_manifest(tmp_path: Path) -> None:
    build = import_module("therapy.server.shell_manifest").build_shell_manifest
    script = tmp_path / "setup.js"
    script.write_text("window.ExtensionSetup = true;")
    assets = (ExtensionAsset("/ext/setup.js", script, synchronous_script=True),)
    live = build(STATIC, accounts_enabled=True, extension_assets=assets)
    script.write_text("window.ExtensionSetup = false;")
    next_release = build(STATIC, accounts_enabled=True, extension_assets=assets)
    legacy = build(STATIC, accounts_enabled=False)
    assert live.version != next_release.version != legacy.version
    assert live.assets["/"] is live.assets["/index.html"]
    assert live.assets["/ext/setup.js"].content == b"window.ExtensionSetup = true;"
    assert live.assets["/sw.js"].media_type == "application/javascript"
    assert live.version.encode() in live.assets["/sw.js"].content
    assert hashlib.sha256(live.assets["/ext/setup.js"].content).hexdigest().encode() in live.assets["/sw.js"].content
    html = live.assets["/"].content
    assert html.index(b'id="focus-mode"') < html.index(b"/ui/account-gate.js") < html.index(b"/capture-v62/i18n.js")
    assert html.index(b"/capture-v62/i18n.js") < html.index(b"/ext/setup.js") < html.index(b"/ui/crisis-resources.js")
    assert "/ui/account-gate.js" not in legacy.assets


def test_nothing_is_fetched_before_the_appearance_is_applied() -> None:
    build = import_module("therapy.server.shell_manifest").build_shell_manifest
    html = build(STATIC, accounts_enabled=True).assets["/"].content
    applied = html.index(b"localStorage.getItem")
    assert applied < min(html.index(tag) for tag in (b"<link", b"<style", b"<body", b"<script src="))
    # A script ahead of the launch picture would hold the picture back.
    assert html.index(b'class="launch"') < html.index(b"/ui/account-gate.js")


def test_shell_rejects_extension_assets_that_shadow_core(tmp_path: Path) -> None:
    build = import_module("therapy.server.shell_manifest").build_shell_manifest
    script = tmp_path / "setup.js"
    script.write_text("window.ExtensionSetup = true;")
    with pytest.raises(ValueError, match="conflict"):
        build(STATIC, accounts_enabled=False, extension_assets=(ExtensionAsset("/app.js", script),))


def test_public_crisis_bundle_is_synchronized_with_server_catalog() -> None:
    render = import_module("therapy.server.crisis_bundle").render_crisis_bundle
    assert (STATIC / "ui/crisis-contacts-bundle.js").read_text() == render()


def test_rollout_keeps_the_previous_digest_addressable_by_mode(tmp_path: Path) -> None:
    module = import_module("therapy.server.shell_manifest")
    script = tmp_path / "script.js"
    script.write_bytes(b"old bytes")
    assets = (ExtensionAsset("/ext/script.js", script, synchronous_script=True),)
    previous = module.build_shell_manifest(STATIC, accounts_enabled=True, extension_assets=assets)
    archive = module.ShellManifestArchive(tmp_path / "archive", accounts_enabled=True)
    archive.persist(previous)
    script.write_bytes(b"new bytes")
    current = module.build_shell_manifest(STATIC, accounts_enabled=True, extension_assets=assets)
    archive.persist(current)
    alias = f"/_shell/{previous.version}/ext/script.js"
    assert archive.lookup(alias) == (previous.version, previous.assets["/ext/script.js"])
    assert alias.encode() in previous.assets["/"].content
    assert f"/_shell/{current.version}/ext/script.js".encode() in current.assets["/"].content
    assert module.ShellManifestArchive(tmp_path / "archive", accounts_enabled=False).lookup(alias) is None
    assert archive.lookup(f"/_shell/{previous.version}/../script.js") is None


def test_release_timestamps_can_share_a_filesystem_tick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = import_module("therapy.server.shell_manifest")
    archive = module.ShellManifestArchive(tmp_path, accounts_enabled=True)
    replace = os.replace

    def publish_in_one_tick(source: Path, destination: Path) -> None:
        replace(source, destination)
        os.utime(destination, ns=(1000000000, 1000000000))

    monkeypatch.setattr(os, "replace", publish_in_one_tick)
    versions = [f"{12 - index:064x}" for index in range(12)]
    for version in versions:
        archive.persist(module.ShellManifest(version, {
            "/script.js": module.ShellAsset(version.encode(), "text/javascript", ""),
        }))
    assert {p.stem for p in (tmp_path / "accounts").glob("*.zip")} == set(versions[-10:])


def test_archive_retains_the_ten_most_recent_shells_in_its_mode(tmp_path: Path) -> None:
    module = import_module("therapy.server.shell_manifest")
    account_archive = module.ShellManifestArchive(tmp_path, accounts_enabled=True)
    legacy_archive = module.ShellManifestArchive(tmp_path, accounts_enabled=False)
    manifests = [module.ShellManifest(f"{12 - index:064x}", {
        "/script.js": module.ShellAsset(f"release {index}".encode(), "text/javascript", ""),
    }) for index in range(12)]
    legacy_archive.persist(manifests[0])
    for manifest in manifests:
        account_archive.persist(manifest)

    for index, manifest in enumerate(manifests):
        path = f"/_shell/{manifest.version}/script.js"
        archived = account_archive.lookup(path)
        if index < 2:
            assert archived is None
        else:
            assert archived is not None
            assert archived[1].content == f"release {index}".encode()
    assert legacy_archive.lookup(f"/_shell/{manifests[0].version}/script.js") is not None


def test_persist_recreates_a_zip_pruned_before_its_timestamp_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = import_module("therapy.server.shell_manifest")
    archive = module.ShellManifestArchive(tmp_path, accounts_enabled=True)
    version = "a" * 64
    asset = module.ShellAsset(b"current script", "text/javascript", "")
    manifest = module.ShellManifest(version, {"/script.js": asset})
    archive.persist(manifest)
    destination = tmp_path / "accounts" / f"{version}.zip"
    original_utime = os.utime

    def prune_before_touch(path: Path) -> None:
        if path == destination:
            path.unlink()
        original_utime(path)

    monkeypatch.setattr(os, "utime", prune_before_touch)
    archive.persist(manifest)
    restored = archive.lookup(f"/_shell/{version}/script.js")
    assert restored is not None
    assert restored[1].content == b"current script"


def test_persist_ignores_a_zip_pruned_while_scanning_archive_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = import_module("therapy.server.shell_manifest")
    archive = module.ShellManifestArchive(tmp_path, accounts_enabled=True)
    version = "a" * 64
    archive.persist(module.ShellManifest(version, {}))
    previous = tmp_path / "accounts" / f"{version}.zip"
    original_stat = Path.stat

    def prune_before_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if path == previous:
            path.unlink(missing_ok=True)
        return original_stat(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", prune_before_stat)
    current_version = "b" * 64
    asset = module.ShellAsset(b"new script", "text/javascript", "")
    archive.persist(module.ShellManifest(current_version, {"/script.js": asset}))
    current = archive.lookup(f"/_shell/{current_version}/script.js")
    assert current is not None
    assert current[1].content == b"new script"


def test_conftest_sets_shared_shell_vendor_cache_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured = os.environ.get("THERAPY_SHELL_VENDOR_CACHE_DIR", "")
    assert configured, "session fixture must configure THERAPY_SHELL_VENDOR_CACHE_DIR"

    # Verify default generation when unset vs preserving an explicit caller override.
    conftest = import_module("tests.conftest")
    fixture_fn = conftest._shared_shell_vendor_blobs.__wrapped__

    monkeypatch.delenv("THERAPY_SHELL_VENDOR_CACHE_DIR", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    gen_default = fixture_fn()
    next(gen_default)
    try:
        generated = os.environ.get("THERAPY_SHELL_VENDOR_CACHE_DIR", "")
        assert generated.endswith("test-shell-vendor"), generated
    finally:
        with pytest.raises(StopIteration):
            next(gen_default)

    custom_dir = str(tmp_path / "vad")
    monkeypatch.setenv("THERAPY_SHELL_VENDOR_CACHE_DIR", custom_dir)
    gen_override = fixture_fn()
    next(gen_override)
    try:
        assert os.environ.get("THERAPY_SHELL_VENDOR_CACHE_DIR") == custom_dir
    finally:
        with pytest.raises(StopIteration):
            next(gen_override)
    assert os.environ.get("THERAPY_SHELL_VENDOR_CACHE_DIR") == custom_dir


def test_vendor_blobs_default_to_archive_root_when_shared_cache_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("THERAPY_SHELL_VENDOR_CACHE_DIR", raising=False)
    module = import_module("therapy.server.shell_manifest")
    manifest = module.build_shell_manifest(STATIC, accounts_enabled=False)
    vendor_paths = sorted(p for p in manifest.assets if p.startswith("/vendor/vad/"))
    assert vendor_paths

    archive_root = tmp_path / "archive"
    archive = module.ShellManifestArchive(archive_root, accounts_enabled=False)
    archive.persist(manifest)

    vendor_dir = archive_root / "vendor-blobs"
    assert vendor_dir.is_dir()
    for path in vendor_paths:
        expected_bytes = (STATIC / path.lstrip("/")).read_bytes()
        expected_digest = hashlib.sha256(expected_bytes).hexdigest()
        assert (vendor_dir / expected_digest).is_file()
        looked_up = archive.lookup(f"/_shell/{manifest.version}{path}")
        assert looked_up is not None
        assert looked_up[0] == manifest.version
        assert looked_up[1].content == expected_bytes
        assert looked_up[1].digest == expected_digest


def test_shared_vendor_cache_avoids_duplicate_tmp_writes_and_serves_exact_vad_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import cast

    from fastapi.testclient import TestClient

    from tests.conftest import (
        _reset_app_singletons,  # pyright: ignore[reportPrivateUsage]
    )
    from tests.utils.type_contracts import HttpTestClient
    from therapy.server import app as app_mod

    module = import_module("therapy.server.shell_manifest")
    shared_cache = tmp_path / "shared-vendor-cache"
    monkeypatch.setenv("THERAPY_SHELL_VENDOR_CACHE_DIR", str(shared_cache))

    # Explicit vendor_root overrides the environment variable.
    explicit_root = tmp_path / "explicit-vendor"
    explicit_archive = module.ShellManifestArchive(
        tmp_path / "explicit-archive",
        accounts_enabled=False,
        vendor_root=explicit_root,
    )
    sample_asset = module.ShellAsset(
        b"sample-vad-bytes",
        "application/octet-stream",
        hashlib.sha256(b"sample-vad-bytes").hexdigest(),
    )
    explicit_archive.persist(module.ShellManifest("c" * 64, {"/vendor/vad/sample.bin": sample_asset}))
    assert (explicit_root / sample_asset.digest).is_file()
    assert not (tmp_path / "explicit-archive" / "vendor-blobs").exists()
    assert not (shared_cache / sample_asset.digest).exists()
    explicit_lookup = explicit_archive.lookup(f"/_shell/{'c' * 64}/vendor/vad/sample.bin")
    assert explicit_lookup is not None
    assert explicit_lookup[1].content == b"sample-vad-bytes"

    # Two independent TestClient startups share vendor-blobs with zero writes in each tmp data_dir.
    manifest = module.build_shell_manifest(STATIC, accounts_enabled=False)
    vendor_paths = sorted(p for p in manifest.assets if p.startswith("/vendor/vad/"))
    assert vendor_paths

    for run_name in ("run-a", "run-b"):
        run_dir = tmp_path / run_name
        run_dir.mkdir()
        monkeypatch.setenv("THERAPY_DATA_DIR", str(run_dir))
        _reset_app_singletons()
        with TestClient(app_mod.app) as raw_client:
            browser = cast(HttpTestClient, raw_client)
            index = browser.get("/")
            assert index.status_code == 200
            version = index.headers["X-Therapy-Shell-Manifest"]
            for path in vendor_paths:
                expected_bytes = (STATIC / path.lstrip("/")).read_bytes()
                expected_digest = hashlib.sha256(expected_bytes).hexdigest()
                resp = browser.get(f"/_shell/{version}{path}")
                assert resp.status_code == 200
                assert resp.content == expected_bytes
                assert hashlib.sha256(resp.content).hexdigest() == expected_digest
                assert resp.headers["ETag"] == f'"{expected_digest}"'
        _reset_app_singletons()
        assert not (run_dir / ".shell-manifests" / "vendor-blobs").exists()

    # Every vendor blob exists once in the shared cache, and archived lookup serves exact bytes.
    assert shared_cache.is_dir()
    cached_digests = {p.name for p in shared_cache.iterdir() if p.is_file()}
    for path in vendor_paths:
        expected_bytes = (STATIC / path.lstrip("/")).read_bytes()
        expected_digest = hashlib.sha256(expected_bytes).hexdigest()
        assert expected_digest in cached_digests
        archived = module.ShellManifestArchive(
            tmp_path / "run-b" / ".shell-manifests", accounts_enabled=False
        ).lookup(f"/_shell/{manifest.version}{path}")
        assert archived is not None
        assert archived[1].content == expected_bytes
        assert archived[1].digest == expected_digest
