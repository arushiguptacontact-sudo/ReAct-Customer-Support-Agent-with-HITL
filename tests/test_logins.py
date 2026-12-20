"""Customer logins: who may chat, and who may read which conversation."""

from functools import cache

import pytest
from langchain_core.messages import AIMessage
from test_api import serve  # noqa: F401  (fixture)

from support_agent.api.auth import (
    Sessions,
    Throttle,
    hash_password,
    parse_accounts,
    verify_password,
)

PASSWORDS = {"alice": "alice-test-password", "bob": "bob-test-password"}


@cache
def accounts():
    return ",".join(f"{name}:{hash_password(pw)}" for name, pw in PASSWORDS.items())


@pytest.fixture
def logins(serve):  # noqa: F811
    def _serve(script, **overrides):
        return serve(script, customer_accounts=accounts(), **overrides)

    return _serve


def sign_in(client, name="alice", password=None):
    body = {"username": name, "password": password or PASSWORDS[name.lower()]}
    return client.post("/login", json=body)


def chat(client, message="hi", **target):
    return client.post("/chat", json={"message": message, **(target or {"domain": "retail"})})


# The parts


def test_password_hash_round_trip():
    encoded = hash_password("correct horse battery")
    assert "correct horse" not in encoded
    assert verify_password("correct horse battery", encoded)
    assert not verify_password("correct horse battery!", encoded)
    assert not verify_password("anything", "not-a-hash")
    assert hash_password("same") != hash_password("same")  # salted


def test_accounts_are_parsed_and_bad_entries_refused():
    one, two = hash_password("a-password-1"), hash_password("a-password-2")
    assert parse_accounts(f"Alice:{one}, bob:{two}\n") == {"alice": one, "bob": two}
    for bad in ("alice", "1", f"bad name:{one}", f"alice:{one} alice:{two}", "alice:plaintext"):
        with pytest.raises(ValueError) as error:
            parse_accounts(bad)
        assert one not in str(error.value)
    with pytest.raises(ValueError, match="no entries"):
        parse_accounts(" ,\n")


def test_session_cookie_cannot_be_forged_or_outlive_its_time():
    sessions = Sessions(b"k" * 32, hours=1)
    token = sessions.issue("alice")
    assert sessions.read(token) == "alice"
    payload, signature = token.split(".")
    assert sessions.read(f"{payload}.{signature[:-1]}x") is None
    assert Sessions(b"other" * 8, hours=1).read(token) is None
    assert sessions.read(None) is None
    assert sessions.read("junk") is None
    assert Sessions(b"k" * 32, hours=-1).read(Sessions(b"k" * 32, hours=-1).issue("a")) is None


def test_throttle_counts_recent_failures_per_name():
    throttle = Throttle(limit=2, window_seconds=60)
    throttle.failed("alice")
    assert throttle.retry_after("alice") == 0
    throttle.failed("alice")
    assert 0 < throttle.retry_after("alice") <= 61
    assert throttle.retry_after("bob") == 0
    throttle.succeeded("alice")
    assert throttle.retry_after("alice") == 0


# Through the API


def test_chat_needs_a_login(logins):
    with logins([]) as client:
        assert client.get("/session").json() == {"login_required": True, "username": None}
        assert chat(client).status_code == 401
        assert client.get("/threads/anything").status_code == 401
        assert client.get("/").status_code == 200  # the page itself, with its sign-in form


def test_wrong_password_or_name_is_refused(logins):
    with logins([]) as client:
        assert sign_in(client, password="wrong-password").status_code == 401
        assert sign_in(client, "nobody", "whatever-pw").status_code == 401
        assert "session" not in client.cookies
        assert chat(client).status_code == 401


def test_signed_in_customer_can_chat_and_sign_out(logins):
    with logins([AIMessage("Hello!")]) as client:
        response = sign_in(client, "ALICE")  # names are not case-sensitive
        assert response.status_code == 200
        assert response.json() == {"login_required": True, "username": "alice"}
        cookie = response.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=strict" in cookie
        assert client.get("/session").json()["username"] == "alice"
        assert chat(client).json()["messages"][-1]["text"] == "Hello!"
        assert client.post("/logout").status_code == 204
        assert chat(client).status_code == 401


def test_cookie_is_secure_behind_https(logins):
    with logins([]) as client:
        body = {"username": "alice", "password": PASSWORDS["alice"]}
        response = client.post("/login", json=body, headers={"X-Forwarded-Proto": "https"})
        assert "secure" in response.headers["set-cookie"].lower()


def test_customers_see_only_their_own_conversations(logins):
    with logins([AIMessage("Hi Alice"), AIMessage("More")]) as client:
        sign_in(client, "alice")
        thread = chat(client).json()
        url = f"/threads/{thread['thread_id']}"
        assert client.get(url).status_code == 200

        sign_in(client, "bob")
        assert client.get(url).status_code == 404
        assert chat(client, "mine now", thread_id=thread["thread_id"]).status_code == 404

        sign_in(client, "alice")
        assert chat(client, "again", thread_id=thread["thread_id"]).status_code == 200


def test_removing_an_account_ends_its_sessions(logins, serve):  # noqa: F811
    with logins([]) as client:
        cookie = sign_in(client, "bob").cookies["session"]
    only_alice = ",".join(e for e in accounts().split(",") if e.startswith("alice:"))
    with serve([], customer_accounts=only_alice, session_secret="fixed") as client:
        client.cookies.set("session", cookie)
        assert chat(client).status_code == 401


def test_sessions_survive_a_restart_with_a_fixed_secret(logins):
    with logins([], session_secret="fixed-secret") as client:
        cookie = sign_in(client).cookies["session"]
    with logins([AIMessage("Back")], session_secret="fixed-secret") as client:
        client.cookies.set("session", cookie)
        assert chat(client).status_code == 200


def test_too_many_wrong_passwords_are_throttled(logins):
    with logins([]) as client:
        for _ in range(5):
            assert sign_in(client, password="wrong-password").status_code == 401
        response = sign_in(client)  # even the right password, until the window passes
        assert response.status_code == 429
        assert int(response.headers["retry-after"]) > 0
        assert sign_in(client, "bob").status_code == 200


def test_bad_account_list_stops_the_app_starting(serve):  # noqa: F811
    with pytest.raises(ValueError, match="malformed"), serve([], customer_accounts="alice:oops"):
        pass


def test_logins_off_keeps_the_chat_open(serve):  # noqa: F811
    with serve([AIMessage("Hi")]) as client:
        assert client.get("/session").json() == {"login_required": False, "username": None}
        assert chat(client).status_code == 200
        assert sign_in(client).status_code == 404
