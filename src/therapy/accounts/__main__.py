"""Server-side account administration.

``python -m therapy.accounts invite [--owner] [--days N]`` prints a sign-in link
for one person. ``--owner`` makes the link that binds the existing data to the
owner's account; it is refused once that account exists.

``invitations`` lists every link and its state; ``revoke <id>`` withdraws one
nobody has used yet. ``accounts`` lists the accounts; ``disable <id>`` switches
an invited account off and ends all its sessions at once.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime

from therapy.accounts.catalog import LegacyRootTaken, catalog_for
from therapy.accounts.oidc import public_url
from therapy.accounts.routes import DEFAULT_INVITATION_DAYS, invitation_url
from therapy.control_format import check_compatibility


def _date(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%d %H:%M UTC")


def main(argv: Sequence[str] | None = None) -> int:
    check_compatibility()
    parser = argparse.ArgumentParser(prog="python -m therapy.accounts")
    commands = parser.add_subparsers(dest="command", required=True)
    invite = commands.add_parser("invite", help="print a single-use sign-in link")
    invite.add_argument("--owner", action="store_true", help="the owner's own link")
    invite.add_argument("--days", type=int, default=DEFAULT_INVITATION_DAYS)
    commands.add_parser("invitations", help="list the sign-in links and their state")
    revoke = commands.add_parser("revoke", help="withdraw a link nobody has used")
    revoke.add_argument("invitation_id")
    commands.add_parser("accounts", help="list the accounts")
    disable = commands.add_parser(
        "disable", help="switch an invited account off and end its sessions"
    )
    disable.add_argument("account_id")
    args = parser.parse_args(argv)
    catalog = catalog_for()
    if args.command == "invitations":
        for row in catalog.invitations():
            kind = "owner" if row.owner else "guest"
            print(f"{row.id}  {kind}  {row.state}  expires {_date(row.expires_at)}")
        return 0
    if args.command == "revoke":
        if not catalog.revoke_invitation(args.invitation_id):
            print("no unused invitation with that id", file=sys.stderr)
            return 1
        return 0
    if args.command == "accounts":
        for account in catalog.accounts():
            kind = "owner" if account.owner else "guest"
            state = "disabled" if account.disabled else "active"
            if account.erase_interrupted or account.erase_pending:
                state += ", erase interrupted"
            emails = " ".join(account.emails) or "-"
            print(f"{account.id}  {kind}  {state}  {emails}")
        return 0
    if args.command == "disable":
        try:
            catalog.disable_account(args.account_id)
        except KeyError:
            print("no account with that id", file=sys.stderr)
            return 1
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0
    try:
        token, _ = catalog.create_invitation(
            ttl_seconds=args.days * 24 * 3600, owner=args.owner
        )
    except LegacyRootTaken:
        print("the owner's account already exists", file=sys.stderr)
        return 1
    print(invitation_url(token, public_url() or ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
