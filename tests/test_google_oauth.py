"""Tests for google_oauth.py."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from google_oauth import (
    ALL_SCOPES,
    GA4_SCOPES,
    GSC_SCOPES,
    GoogleOAuthManager,
    _scope_key,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture()
def mock_settings(tmp_path):
    """Return a minimal settings-like object pointing at a temp directory."""
    settings = MagicMock()
    settings.google_client_id = "test-client-id"
    settings.google_client_secret = "test-client-secret"
    settings.google_service_account_key = None
    cred_dir = tmp_path / "auth" / "credentials"
    cred_dir.mkdir(parents=True)
    settings.credentials_file = cred_dir / "google_oauth_token.json"
    settings.service_account_file = cred_dir / "service_account.json"
    return settings


@pytest.fixture()
def manager(mock_settings):
    return GoogleOAuthManager(settings=mock_settings)


# ── Unit tests ─────────────────────────────────────────────────────────────────


class TestScopeKey:
    def test_deterministic(self):
        assert _scope_key(GSC_SCOPES) == _scope_key(GSC_SCOPES)

    def test_order_independent(self):
        scopes = ["b", "a"]
        assert _scope_key(scopes) == _scope_key(list(reversed(scopes)))

    def test_different_scopes_differ(self):
        assert _scope_key(GSC_SCOPES) != _scope_key(GA4_SCOPES)

    def test_returns_hex_string(self):
        key = _scope_key(ALL_SCOPES)
        assert all(c in "0123456789abcdef" for c in key)


class TestTokenPath:
    def test_unique_per_scope(self, manager):
        gsc_path = manager._token_path(GSC_SCOPES)
        ga4_path = manager._token_path(GA4_SCOPES)
        assert gsc_path != ga4_path

    def test_path_within_auth_dir(self, manager):
        path = manager._token_path(GSC_SCOPES)
        # Must live in the same directory as the base credentials file
        assert path.parent == manager._settings.credentials_file.parent


class TestLoadToken:
    def test_returns_none_when_no_file(self, manager):
        result = manager._load_token(GSC_SCOPES)
        assert result is None

    def test_loads_valid_token(self, manager, tmp_path):
        """A well-formed token JSON is loaded correctly."""
        from google.oauth2.credentials import Credentials

        fake_token_data = {
            "token": "ya29.test",
            "refresh_token": "1//test",
            "token_uri": "https://oauth2.googleapis.com/token",
            "client_id": "test-client-id",
            "client_secret": "test-client-secret",
            "scopes": GSC_SCOPES,
        }
        path = manager._token_path(GSC_SCOPES)
        path.write_text(json.dumps(fake_token_data))

        with patch.object(
            Credentials,
            "from_authorized_user_info",
            return_value=MagicMock(spec=Credentials, valid=True),
        ) as mock_loader:
            result = manager._load_token(GSC_SCOPES)
            assert result is not None
            mock_loader.assert_called_once()

    def test_returns_none_on_corrupt_file(self, manager):
        path = manager._token_path(GA4_SCOPES)
        path.write_text("not valid json !!!")
        result = manager._load_token(GA4_SCOPES)
        assert result is None


class TestPersistToken:
    def test_file_created_with_restricted_permissions(self, manager):
        fake_creds = MagicMock()
        fake_creds.scopes = GSC_SCOPES
        fake_creds.to_json.return_value = '{"token": "test"}'

        manager._persist_token(fake_creds, GSC_SCOPES)
        path = manager._token_path(GSC_SCOPES)
        assert path.exists()
        # Check mode is owner-only read/write (0o600)
        assert oct(path.stat().st_mode)[-3:] == "600"


class TestServiceAccountFlow:
    def test_raises_when_key_file_missing(self, manager):
        with pytest.raises(FileNotFoundError, match="Service account key not found"):
            manager._get_service_account_credentials(GSC_SCOPES)

    def test_loads_service_account_when_file_exists(self, manager, tmp_path):
        key_file = manager._settings.service_account_file
        # Write a minimal-looking (fake) service account JSON
        key_file.write_text(
            json.dumps(
                {
                    "type": "service_account",
                    "project_id": "test",
                    "private_key_id": "key1",
                    "private_key": "fake",
                    "client_email": "sa@test.iam.gserviceaccount.com",
                    "client_id": "1234",
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                }
            )
        )
        from google.oauth2 import service_account as sa_module

        with patch.object(
            sa_module.Credentials,
            "from_service_account_file",
            return_value=MagicMock(),
        ) as mock_load:
            manager._get_service_account_credentials(GSC_SCOPES)
            mock_load.assert_called_once()


class TestGetCredentials:
    def test_dispatches_to_service_account_when_flag_set(self, manager):
        with patch.object(
            manager,
            "_get_service_account_credentials",
            return_value=MagicMock(),
        ) as mock_sa, patch.object(
            manager,
            "_get_oauth_credentials",
            return_value=MagicMock(),
        ) as mock_oauth:
            manager.get_credentials(GSC_SCOPES, use_service_account=True)
            mock_sa.assert_called_once_with(GSC_SCOPES)
            mock_oauth.assert_not_called()

    def test_dispatches_to_oauth_by_default(self, manager):
        with patch.object(
            manager,
            "_get_oauth_credentials",
            return_value=MagicMock(),
        ) as mock_oauth:
            manager.get_credentials(GSC_SCOPES)
            mock_oauth.assert_called_once_with(GSC_SCOPES)

    def test_get_gsc_credentials_uses_gsc_scopes(self, manager):
        with patch.object(manager, "get_credentials") as mock_get:
            manager.get_gsc_credentials()
            mock_get.assert_called_once_with(GSC_SCOPES, use_service_account=False)

    def test_get_ga4_credentials_uses_ga4_scopes(self, manager):
        with patch.object(manager, "get_credentials") as mock_get:
            manager.get_ga4_credentials()
            mock_get.assert_called_once_with(GA4_SCOPES, use_service_account=False)
