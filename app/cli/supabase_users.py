"""Does a Supabase user exist? Asked of the Auth admin API (ADR-0011).

The import writes into the index named by a user id, so an id with no account
behind it would create an orphan index nobody can ever read. The services only
verify tokens against the project's public JWKS; this is the one place that
needs an admin credential, the project's secret key (``sb_secret_...``) or its
legacy ``service_role`` JWT, read from ``SUPABASE_SECRET_KEY``. Without one the
import refuses rather than skipping the check.
"""

from __future__ import annotations

import httpx

TIMEOUT_SECONDS = 15


class UserDirectoryError(RuntimeError):
    """The directory could not give a yes or no."""


class SupabaseUserDirectory:
    def __init__(
        self,
        supabase_url: str,
        secret_key: str | None,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        if not secret_key or not secret_key.strip():
            raise UserDirectoryError(
                "SUPABASE_SECRET_KEY is not set: the import cannot check that the user "
                "exists, so it refuses (Supabase dashboard > Project Settings > API Keys)"
            )
        self._base = supabase_url.rstrip("/")
        key = secret_key.strip()
        headers = {"apikey": key}
        # A legacy service_role key is a JWT and must also be the bearer token;
        # the newer sb_secret_ keys go in `apikey` alone.
        if key.startswith("eyJ"):
            headers["Authorization"] = f"Bearer {key}"
        self._headers = headers
        self._client = client or httpx.Client(timeout=TIMEOUT_SECONDS)

    def exists(self, user_id: str) -> bool:
        try:
            response = self._client.get(
                f"{self._base}/auth/v1/admin/users/{user_id}", headers=self._headers
            )
        except httpx.HTTPError as exc:
            raise UserDirectoryError(f"Supabase admin API unreachable: {exc}") from exc
        if response.status_code == 200:
            return True
        if response.status_code == 404:
            return False
        # Never the body: an auth error can echo request details.
        raise UserDirectoryError(
            f"Supabase admin API answered {response.status_code} for the user lookup"
        )

    def delete(self, user_id: str) -> bool:
        """Delete the account (``delete-user --delete-account``); False if already gone.

        One Supabase project serves both stacks, so this removes the sign-in
        for dev and prod at once.
        """
        try:
            response = self._client.delete(
                f"{self._base}/auth/v1/admin/users/{user_id}", headers=self._headers
            )
        except httpx.HTTPError as exc:
            raise UserDirectoryError(f"Supabase admin API unreachable: {exc}") from exc
        if response.status_code in (200, 204):
            return True
        if response.status_code == 404:
            return False
        raise UserDirectoryError(
            f"Supabase admin API answered {response.status_code} for the user delete"
        )
