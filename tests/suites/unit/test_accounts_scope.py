import threading
import time
from pathlib import Path

from therapy.accounts.scope import (
    acting_for,
    current_data_dir,
    forget_root,
    per_account,
)


def test_background_work_for_an_account_builds_that_accounts_services(
    tmp_path: Path,
) -> None:
    @per_account
    def inner(data_dir: Path | None) -> Path | None:
        return data_dir

    @per_account
    def outer(data_dir: Path | None) -> tuple[Path | None, Path | None]:
        return data_dir, inner()

    member_root = tmp_path / "accounts" / "acct_x"

    with acting_for("acct_x", member_root):
        assert current_data_dir() == member_root
        assert outer() == (member_root, member_root)
    assert current_data_dir() is None
    assert outer() == (None, None)


def test_forgetting_a_root_drops_only_the_services_built_for_it(
    tmp_path: Path,
) -> None:
    @per_account
    def service(data_dir: Path | None) -> object:
        return object()

    member_root = tmp_path / "accounts" / "acct_x"
    with acting_for("acct_x", member_root):
        members = service()
    owners = service()

    forget_root(member_root)

    with acting_for("acct_x", member_root):
        assert service() is not members
    assert service() is owners


def test_a_service_is_built_once_when_two_threads_first_ask_for_it_together(
    tmp_path: Path,
) -> None:
    built: list[Path | None] = []

    @per_account
    def slow(data_dir: Path | None) -> object:
        built.append(data_dir)
        time.sleep(0.2)
        return object()

    root = tmp_path / "accounts" / "acct_x"
    seen: list[object] = []

    def ask() -> None:
        with acting_for("acct_x", root):
            seen.append(slow())

    threads = [threading.Thread(target=ask) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert built == [root]
    assert seen[0] is seen[1]
