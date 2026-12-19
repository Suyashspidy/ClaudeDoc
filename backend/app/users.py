"""Manage login accounts from the command line. There is no sign-up page.

    cd backend
    python -m app.users add <username>       # asks for the password
    python -m app.users passwd <username>    # also logs that user out everywhere
    python -m app.users remove <username>
    python -m app.users list

Run it on the machine where the API runs (in Docker: docker compose exec api
python -m app.users ...), so it uses the same user database.
"""
from __future__ import annotations
import argparse
import getpass
import sys
from pathlib import Path

# `config` lives in the repository root, which is not on the path when run from backend/.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from app import auth  # noqa: E402


def _ask_password() -> str:
    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Repeat password: "):
        sys.exit("The passwords do not match.")
    return password


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m app.users", description="Manage ClaudeDoc login accounts.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("add", "passwd", "remove"):
        sub.add_parser(name).add_argument("username")
    sub.add_parser("list")
    args = parser.parse_args(argv)

    try:
        if args.command == "add":
            auth.add_user(args.username, _ask_password())
            print(f"Added {args.username}.")
        elif args.command == "passwd":
            auth.set_password(args.username, _ask_password())
            print(f"Changed the password for {args.username}.")
        elif args.command == "remove":
            auth.remove_user(args.username)
            print(f"Removed {args.username}.")
        else:
            print("\n".join(auth.list_users()) or "No users yet.")
    except ValueError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
