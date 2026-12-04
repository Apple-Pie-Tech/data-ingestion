"""The import's check that the target user exists in Supabase (ADR-0011)."""

from __future__ import annotations

from importlib import import_module

import httpx
import pytest

_users = import_module("app.cli.supabase_users")
SupabaseUserDirectory = _users.SupabaseUserDirectory
UserDirectoryError = _users.UserDirectoryError

URL = "https://project.supabase.co"
USER_ID = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"


def directory(handler, key: str = "sb_secret_test") -> SupabaseUserDirectory:
    return SupabaseUserDirectory(
        URL, key, client=httpx.Client(transport=httpx.MockTransport(handler))
    )


def test_a_user_the_admin_api_returns_exists() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": USER_ID})

    assert directory(handler).exists(USER_ID) is True
    assert seen[0].url == f"{URL}/auth/v1/admin/users/{USER_ID}"
    assert seen[0].headers["apikey"] == "sb_secret_test"


def test_a_user_the_admin_api_does_not_know_does_not_exist() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"code": 404, "msg": "User not found"})

    assert directory(handler).exists(USER_ID) is False


def test_a_legacy_service_role_jwt_is_also_sent_as_a_bearer_token() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": USER_ID})

    directory(handler, key="eyJhbGciOiJIUzI1NiJ9.e30.sig").exists(USER_ID)

    assert seen[0].headers["authorization"] == "Bearer eyJhbGciOiJIUzI1NiJ9.e30.sig"


@pytest.mark.parametrize("status", [401, 403, 500])
def test_any_other_answer_is_an_error_not_a_yes_or_no(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"msg": "nope"})

    with pytest.raises(UserDirectoryError, match=str(status)):
        directory(handler).exists(USER_ID)


@pytest.mark.parametrize("key", [None, "", "  "])
def test_without_an_admin_key_there_is_no_directory(key: str | None) -> None:
    with pytest.raises(UserDirectoryError, match="SUPABASE_SECRET_KEY"):
        SupabaseUserDirectory(URL, key)


def test_delete_removes_the_user_through_the_admin_api() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={})

    assert directory(handler).delete(USER_ID) is True
    assert seen[0].method == "DELETE"
    assert seen[0].url == f"{URL}/auth/v1/admin/users/{USER_ID}"


def test_deleting_a_user_that_is_already_gone_is_not_an_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"msg": "User not found"})

    assert directory(handler).delete(USER_ID) is False


def test_a_failed_delete_is_an_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"msg": "nope"})

    with pytest.raises(UserDirectoryError, match="500"):
        directory(handler).delete(USER_ID)
