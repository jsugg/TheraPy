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
    assert html.index(b"/ui/account-gate.js") < html.index(b"/capture-v62/i18n.js")
    assert html.index(b"/capture-v62/i18n.js") < html.index(b"/ext/setup.js") < html.index(b"/ui/crisis-resources.js")
    assert "/ui/account-gate.js" not in legacy.assets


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
