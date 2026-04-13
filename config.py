"""
Application configuration.

All values are loaded from environment variables / .env file via
pydantic-settings.  Call ``get_settings()`` anywhere in the codebase
to obtain the singleton Settings instance.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Absolute path to the repo root
BASE_DIR = Path(__file__).parent.resolve()

# Credentials are stored here and gitignored
AUTH_DIR = BASE_DIR / "auth" / "credentials"


class Settings(BaseSettings):
    """Centralised, type-safe settings.

    Every field maps to an environment variable of the same name (case
    insensitive).  Values are also read from a ``.env`` file when present.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    # ── Anthropic ─────────────────────────────────────────────────────────
    anthropic_api_key: str = Field(..., alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(
        default="claude-sonnet-4-6",
        alias="ANTHROPIC_MODEL",
    )

    # ── Google OAuth 2.0 ──────────────────────────────────────────────────
    google_client_id: str = Field(..., alias="GOOGLE_CLIENT_ID")
    google_client_secret: str = Field(..., alias="GOOGLE_CLIENT_SECRET")

    # ── Google property identifiers ───────────────────────────────────────
    ga4_property_id: str = Field(..., alias="GA4_PROPERTY_ID")
    gsc_property_url: str = Field(..., alias="GSC_PROPERTY_URL")

    # ── Optional service account key path ────────────────────────────────
    google_service_account_key: Optional[Path] = Field(
        default=None,
        alias="GOOGLE_SERVICE_ACCOUNT_KEY",
    )

    # ── Ahrefs MCP ────────────────────────────────────────────────────────
    ahrefs_api_key: str = Field(..., alias="AHREFS_API_KEY")
    # Numeric Ahrefs project ID — used for Rank Tracker and Site Audit calls
    ahrefs_project_id: int = Field(..., alias="AHREFS_PROJECT_ID")
    # Shell command that starts the Ahrefs MCP stdio server
    ahrefs_mcp_command: str = Field(
        default="ahrefs-mcp",
        alias="AHREFS_MCP_COMMAND",
    )
    # Set this to use HTTP/SSE transport instead of stdio
    ahrefs_mcp_http_url: Optional[str] = Field(
        default=None,
        alias="AHREFS_MCP_HTTP_URL",
    )

    # ── Output ────────────────────────────────────────────────────────────
    output_dir: Path = Field(default=Path("outputs"), alias="OUTPUT_DIR")

    # ── Validators ────────────────────────────────────────────────────────

    @field_validator("ga4_property_id")
    @classmethod
    def strip_properties_prefix(cls, v: str) -> str:
        """Normalise to bare numeric ID (strips ``properties/`` prefix)."""
        return v.replace("properties/", "").strip()

    @field_validator("gsc_property_url")
    @classmethod
    def normalise_gsc_url(cls, v: str) -> str:
        """Ensure URL ends with '/' unless using sc-domain: format."""
        v = v.strip()
        if v.startswith("sc-domain:"):
            return v
        return v.rstrip("/") + "/"

    # ── Computed properties ───────────────────────────────────────────────

    @property
    def ga4_property_name(self) -> str:
        """Full GA4 resource name accepted by the Data API."""
        return f"properties/{self.ga4_property_id}"

    @property
    def credentials_file(self) -> Path:
        """Default path for persisted OAuth tokens."""
        return AUTH_DIR / "google_oauth_token.json"

    @property
    def service_account_file(self) -> Path:
        """Default path for a service-account JSON key."""
        return AUTH_DIR / "service_account.json"

    def ensure_dirs(self) -> None:
        """Create all required directories if they do not yet exist."""
        AUTH_DIR.mkdir(parents=True, exist_ok=True)
        for subdir in ("html", "pptx", "pdf"):
            (self.output_dir / subdir).mkdir(parents=True, exist_ok=True)
        logger.debug("Output directories ready under %s", self.output_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the application-wide Settings singleton."""
    settings = Settings()  # type: ignore[call-arg]
    settings.ensure_dirs()
    return settings
