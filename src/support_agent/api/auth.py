"""Customer logins: password hashes, signed session cookies and a limit on wrong guesses.

Accounts come from the CUSTOMER_ACCOUNTS setting, written as `name:hash` entries separated by
commas or whitespace. Make an entry with `uv run python scripts/add_customer.py`. Keeping them in a
setting rather than the database means they survive a redeploy, when the SQLite file does not.

Only the standard library is used: scrypt for passwords, HMAC-SHA256 for the cookie.
"""

import base64
import hashlib
import hmac
import json
import re
import secrets
import time
from collections import defaultdict, deque

USERNAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
MIN_PASSWORD = 10

# About 16 MiB and a few tens of milliseconds per check: slow to guess, quick to sign in.
_N, _R, _P = 2**14, 8, 1


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    # Dots, not the usual $, so that shells and .env readers leave the entry alone.
    return f"scrypt.{_N}.{_R}.{_P}.{_b64(salt)}.{_b64(digest)}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        kind, n, r, p, salt, digest = encoded.split(".")
        if kind != "scrypt":
            return False
        expected = _unb64(digest)
        found = hashlib.scrypt(
            password.encode(),
            salt=_unb64(salt),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected),
            maxmem=64 * 1024 * 1024,
        )
    except ValueError:
        return False
    return hmac.compare_digest(found, expected)


# Checked against when the name is unknown, so a wrong name takes as long as a wrong password.
_DECOY = hash_password(secrets.token_urlsafe(16))


def parse_accounts(text: str) -> dict[str, str]:
    """Read `name:hash` entries. Raises ValueError naming a bad entry, never showing a hash."""
    accounts = {}
    for entry in text.replace(",", " ").split():
        name, _, encoded = entry.partition(":")
        name = name.lower()
        if not USERNAME.fullmatch(name) or not encoded.startswith("scrypt."):
            raise ValueError(f"CUSTOMER_ACCOUNTS has a malformed entry for {name[:64]!r}")
        if name in accounts:
            raise ValueError(f"CUSTOMER_ACCOUNTS lists {name!r} twice")
        accounts[name] = encoded
    if not accounts:
        raise ValueError("CUSTOMER_ACCOUNTS is set but has no entries")
    return accounts


class Accounts:
    def __init__(self, accounts: dict[str, str]) -> None:
        self._accounts = accounts

    def __contains__(self, name: str) -> bool:
        return name in self._accounts

    def check(self, name: str, password: str) -> bool:
        encoded = self._accounts.get(name)
        ok = verify_password(password, encoded or _DECOY)
        return ok and encoded is not None


class Sessions:
    """A cookie value is `payload.signature`. It names the user and when it stops working."""

    def __init__(self, secret: bytes, hours: int) -> None:
        self._secret = secret
        self.max_age = hours * 3600

    def issue(self, name: str) -> str:
        payload = _b64(json.dumps({"u": name, "exp": int(time.time()) + self.max_age}).encode())
        return f"{payload}.{self._sign(payload)}"

    def read(self, token: str | None) -> str | None:
        if not token or token.count(".") != 1:
            return None
        payload, signature = token.split(".")
        if not hmac.compare_digest(signature, self._sign(payload)):
            return None
        try:
            data = json.loads(_unb64(payload))
        except ValueError:
            return None
        if not isinstance(data, dict) or data.get("exp", 0) < time.time():
            return None
        name = data.get("u")
        return name if isinstance(name, str) else None

    def _sign(self, payload: str) -> str:
        return _b64(hmac.new(self._secret, payload.encode(), hashlib.sha256).digest())


class Throttle:
    """Refuse sign-ins for a name after too many wrong passwords in a short time.

    It is kept in memory, which is enough for the single instance this app runs as.
    """

    def __init__(self, limit: int = 5, window_seconds: int = 15 * 60) -> None:
        self.limit = limit
        self.window = window_seconds
        self._failures: dict[str, deque[float]] = defaultdict(deque)

    def retry_after(self, name: str) -> int:
        """Seconds until `name` may try again, or 0 if it may try now."""
        failures = self._failures[name]
        now = time.monotonic()
        while failures and failures[0] <= now - self.window:
            failures.popleft()
        if len(failures) < self.limit:
            return 0
        return int(failures[0] + self.window - now) + 1

    def failed(self, name: str) -> None:
        self._failures[name].append(time.monotonic())

    def succeeded(self, name: str) -> None:
        self._failures.pop(name, None)
