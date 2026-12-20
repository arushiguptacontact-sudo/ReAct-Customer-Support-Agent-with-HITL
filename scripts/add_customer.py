"""Make a customer login entry for CUSTOMER_ACCOUNTS.

    uv run python scripts/add_customer.py

It asks for a username and password and prints `name:hash`. The password itself is never printed
or stored. Questions go to the terminal and only the entry goes to standard output, so it can be
redirected to a file. Put the entry in CUSTOMER_ACCOUNTS, separating several with commas: in .env
when running locally, or in the CUSTOMER_ACCOUNTS secret on Cloud Run (see docs/DEPLOY.md).
"""

import getpass
import sys

from support_agent.api.auth import MIN_PASSWORD, USERNAME, hash_password


def main() -> int:
    print("Username (lowercase letters, digits, . _ -): ", end="", file=sys.stderr, flush=True)
    name = input().strip().lower()
    if not USERNAME.fullmatch(name):
        print("That username is not allowed.", file=sys.stderr)
        return 1
    password = getpass.getpass("Password: ")
    if len(password) < MIN_PASSWORD:
        print(f"Use at least {MIN_PASSWORD} characters.", file=sys.stderr)
        return 1
    if getpass.getpass("Same password again: ") != password:
        print("The passwords did not match.", file=sys.stderr)
        return 1
    print(f"{name}:{hash_password(password)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
