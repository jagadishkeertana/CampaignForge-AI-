"""Central, validated configuration. The ONLY place that reads environment variables."""
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["gemini", "openai", "anthropic"]


class ConfigError(RuntimeError):
    """Raised when required configuration (e.g. an API key) is missing."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    default_provider: Provider = "gemini"
    gemini_model: str = "gemini-3.5-flash-lite"
    max_retries: int = Field(default=3, ge=0, le=10)
    request_timeout_s: float = Field(default=60.0, gt=0)

    # Optional: real banner backgrounds via Cloudflare Workers AI (FLUX)
    cloudflare_account_id: str | None = None
    cloudflare_api_token: SecretStr | None = None

    def require_key(self, provider: Provider) -> str:
        """Return the raw key for a provider, or fail with an actionable message."""
        secret: SecretStr | None = getattr(self, f"{provider}_api_key")
        if secret is None or not secret.get_secret_value().strip():
            raise ConfigError(
                f"Missing {provider.upper()}_API_KEY. Add it to your .env file "
                f"(see .env.example)."
            )
        return secret.get_secret_value()


    def require_cloudflare(self) -> tuple[str, str]:
        """Return (account id, API token) for FLUX images, or fail with a clear message."""
        account = (self.cloudflare_account_id or "").strip()
        token = self.cloudflare_api_token.get_secret_value().strip() if self.cloudflare_api_token else ""
        if not account or not token:
            raise ConfigError(
                "Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN. Add both to your "
                ".env file (see .env.example), or use --images placeholder."
            )
        return account, token


@lru_cache
def get_settings() -> Settings:
    return Settings()
