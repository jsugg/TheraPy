from pathlib import Path

import pytest

from therapy.accounts.__main__ import main
from therapy.accounts.catalog import Catalog


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_PUBLIC_URL", "https://therapy.example/")
    return tmp_path


def test_invite_prints_a_single_use_link(
    data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["invite", "--days", "2"]) == 0

    link = capsys.readouterr().out.strip()
    prefix = "https://therapy.example/signin.html#invite="
    assert link.startswith(prefix)
    assert Catalog(data_root).inspect_invitation(link.removeprefix(prefix)) == "pending"


def test_an_owner_invitation_is_refused_once_the_owner_is_signed_up(
    data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog = Catalog(data_root)
    token, _ = catalog.create_invitation(ttl_seconds=60, owner=True)
    catalog.sign_in_with_provider(
        "https://issuer.test", "owner", None, invitation=token
    )

    assert main(["invite", "--owner"]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "already" in captured.err


def test_an_owner_link_can_be_listed_and_revoked_before_anyone_uses_it(
    data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog = Catalog(data_root)
    token, invitation = catalog.create_invitation(ttl_seconds=60, owner=True)

    assert main(["invitations"]) == 0
    listed = capsys.readouterr().out
    assert f"{invitation.id}  owner  pending" in listed

    assert main(["revoke", invitation.id]) == 0
    assert catalog.inspect_invitation(token) == "revoked"
    assert main(["revoke", invitation.id]) == 1


def test_disable_ends_a_members_sessions(
    data_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog = Catalog(data_root)
    token, _ = catalog.create_invitation(ttl_seconds=60)
    member = catalog.sign_in_with_provider(
        "https://issuer.test", "member", "m@x.test", invitation=token
    )
    session = catalog.issue_session(member, method="test")

    assert main(["accounts"]) == 0
    assert member in capsys.readouterr().out
    assert main(["disable", member]) == 0

    assert catalog.resolve_session(session) is None
    assert main(["disable", "acct_unknown"]) == 1
