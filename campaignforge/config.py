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

    def require_key(self, provider: Provider) -> str:
        """Return the raw key for a provider, or fail with an actionable message."""
        secret: SecretStr | None = getattr(self, f"{provider}_api_key")
        if secret is None or not secret.get_secret_value().strip():
            raise ConfigError(
                f"Missing {provider.upper()}_API_KEY. Add it to your .env file "
                f"(see .env.example)."
            )
        return secret.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()