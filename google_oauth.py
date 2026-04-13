"""
Google OAuth 2.0 authentication module.

Two authentication flows are supported:

1. **OAuth 2.0 user flow** (interactive) – suitable for local development.
   The first run opens a browser to complete consent; the resulting
   token is persisted in ``auth/credentials/`` and refreshed
   automatically on subsequent calls.

2. **Service account flow** (automated) – suitable for CI / production.
   Reads a JSON key file from ``auth/credentials/service_account.json``
   (or the path in ``GOOGLE_SERVICE_ACCOUNT_KEY``).

Usage
-----
>>> from google_oauth import GoogleOAuthManager
>>> mgr = GoogleOAuthManager()
>>> creds = mgr.get_gsc_credentials()          # OAuth flow
>>> creds = mgr.get_ga4_credentials(use_service_account=True)
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import List, Optional, Union

from google.auth.exceptions import RefreshError, TransportError
from google.auth.transport.requests import Request
from google.oauth2 import credentials as google_credentials
from google.oauth2 import service_account
from google_auth_oauthlib.flow import InstalledAppFlow

from config import AUTH_DIR, Settings, get_settings

logger = logging.getLogger(__name__)

# ── Well-known scope constants ─────────────────────────────────────────────────

GSC_SCOPES: List[str] = [
    "https://www.googleapis.com/auth/webmasters.readonly"
]
GA4_SCOPES: List[str] = [
    "https://www.googleapis.com/auth/analytics.readonly"
]
ALL_SCOPES: List[str] = sorted(set(GSC_SCOPES + GA4_SCOPES))

# Type alias for the union of credential types we return
Credentials = Union[google_credentials.Credentials, service_account.Credentials]


class GoogleOAuthManager:
    """Manage Google API credentials for both OAuth and service-account flows.

    Parameters
    ----------
    settings:
        Application settings.  Defaults to the global singleton.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings or get_settings()
        # In-memory cache: scope_key → Credentials
        self._cache: dict[str, google_credentials.Credentials] = {}

    # ── Public helpers ────────────────────────────────────────────────────────

    def get_credentials(
        self,
        scopes: List[str],
        *,
        use_service_account: bool = False,
    ) -> Credentials:
        """Return valid credentials for *scopes*.

        Parameters
        ----------
        scopes:
            OAuth 2.0 scope strings.
        use_service_account:
            When ``True`` the service-account JSON key is used regardless of
            whether an OAuth token is cached.  Automatically set to ``True``
            when ``GOOGLE_SERVICE_ACCOUNT_KEY`` is configured.
        """
        if use_service_account or self._settings.google_service_account_key:
            return self._get_service_account_credentials(scopes)
        return self._get_oauth_credentials(scopes)

    def get_gsc_credentials(
        self, *, use_service_account: bool = False
    ) -> Credentials:
        """Credentials scoped to ``webmasters.readonly``."""
        return self.get_credentials(
            GSC_SCOPES, use_service_account=use_service_account
        )

    def get_ga4_credentials(
        self, *, use_service_account: bool = False
    ) -> Credentials:
        """Credentials scoped to ``analytics.readonly``."""
        return self.get_credentials(
            GA4_SCOPES, use_service_account=use_service_account
        )

    def get_combined_credentials(
        self, *, use_service_account: bool = False
    ) -> Credentials:
        """Single credentials object covering both GSC and GA4 scopes."""
        return self.get_credentials(
            ALL_SCOPES, use_service_account=use_service_account
        )

    # ── OAuth 2.0 user-flow internals ─────────────────────────────────────────

    def _get_oauth_credentials(
        self, scopes: List[str]
    ) -> google_credentials.Credentials:
        key = _scope_key(scopes)

        # 1. Try the in-memory cache first
        cached = self._cache.get(key)
        if cached and cached.valid:
            return cached

        # 2. Try loading from disk
        creds = self._load_token(scopes)

        # 3. Refresh if expired
        if creds and creds.expired and creds.refresh_token:
            creds = self._refresh_token(creds, scopes)

        # 4. Run the interactive flow if we still have nothing usable
        if not creds or not creds.valid:
            logger.info(
                "No valid OAuth token found for scopes %s – starting interactive flow.",
                scopes,
            )
            creds = self._run_oauth_flow(scopes)

        self._persist_token(creds, scopes)
        self._cache[key] = creds
        return creds

    def _run_oauth_flow(
        self, scopes: List[str]
    ) -> google_credentials.Credentials:
        """Open a local browser to obtain user consent."""
        client_config = {
            "installed": {
                "client_id": self._settings.google_client_id,
                "client_secret": self._settings.google_client_secret,
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "redirect_uris": [
                    "urn:ietf:wg:oauth:2.0:oob",
                    "http://localhost",
                ],
            }
        }
        flow = InstalledAppFlow.from_client_config(client_config, scopes=scopes)
        t0 = time.monotonic()
        creds = flow.run_local_server(port=0, prompt="consent")
        logger.info(
            "OAuth consent completed in %.1f s",
            time.monotonic() - t0,
        )
        return creds

    def _refresh_token(
        self,
        creds: google_credentials.Credentials,
        scopes: List[str],
    ) -> google_credentials.Credentials:
        try:
            t0 = time.monotonic()
            creds.refresh(Request())
            logger.info("Token refreshed in %.2f s", time.monotonic() - t0)
        except (RefreshError, TransportError) as exc:
            logger.warning(
                "Token refresh failed (%s); re-running interactive OAuth flow.",
                exc,
            )
            creds = self._run_oauth_flow(scopes)
        return creds

    # ── Token persistence ─────────────────────────────────────────────────────

    def _token_path(self, scopes: List[str]) -> Path:
        """Unique file path per scope combination."""
        suffix = _scope_key(scopes)[:12]
        base = self._settings.credentials_file
        return base.with_stem(f"google_oauth_token_{suffix}")

    def _load_token(
        self, scopes: List[str]
    ) -> Optional[google_credentials.Credentials]:
        for path in (
            self._token_path(scopes),
            self._settings.credentials_file,  # legacy fallback
        ):
            if not path.exists():
                continue
            try:
                with path.open() as fh:
                    data = json.load(fh)
                logger.debug("Loaded OAuth token from %s", path)
                return google_credentials.Credentials.from_authorized_user_info(
                    data, scopes
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Cannot parse token at %s: %s", path, exc)
        return None

    def _persist_token(
        self,
        creds: google_credentials.Credentials,
        scopes: List[str],
    ) -> None:
        path = self._token_path(scopes)
        AUTH_DIR.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fh:
            fh.write(creds.to_json())
        path.chmod(0o600)  # owner read/write only
        logger.debug("Token persisted to %s", path)

    # ── Service account flow ──────────────────────────────────────────────────

    def _get_service_account_credentials(
        self, scopes: List[str]
    ) -> service_account.Credentials:
        key_path: Path = (
            self._settings.google_service_account_key
            or self._settings.service_account_file
        )
        if not key_path.exists():
            raise FileNotFoundError(
                f"Service account key not found at {key_path}.\n"
                "Place the JSON key at that path or set "
                "GOOGLE_SERVICE_ACCOUNT_KEY in your .env file."
            )
        logger.info("Using service account credentials from %s", key_path)
        return service_account.Credentials.from_service_account_file(
            str(key_path), scopes=scopes
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _scope_key(scopes: List[str]) -> str:
    """Stable hash key for a set of OAuth scopes."""
    joined = ",".join(sorted(scopes))
    return hashlib.sha256(joined.encode()).hexdigest()
