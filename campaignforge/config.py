"""Central, validated configuration. The ONLY place that reads environment variables."""
from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["gemini", "openai", "anthropic"]


class ConfigError(RuntimeError):
    """Raised when required configuration (e.g. an API key) is missing."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True
    )

    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    # Claude key: ANTHROPIC_API_KEY (the SDK's standard name) or CLAUDE_API_KEY.
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("ANTHROPIC_API_KEY", "CLAUDE_API_KEY")
    )

    default_provider: Provider = "gemini"
    gemini_model: str = "gemini-3.5-flash-lite"
    anthropic_model: str = "claude-sonnet-5-5"
    # Claude needs an explicit output cap; adaptive thinking tokens count toward it.
    anthropic_max_tokens: int = Field(default=16000, ge=1024, le=128000)
    max_retries: int = Field(default=4, ge=0, le=10)
    # Waits before each transient-error retry (llm/client.py): "2,5,12,30" in .env.
    llm_backoff_s: str = "2,5,12,30"
    llm_backoff_jitter: float = Field(default=0.25, ge=0.0, le=0.9)
    request_timeout_s: float = Field(default=60.0, gt=0)

    # Optional: real banner backgrounds via Cloudflare Workers AI (FLUX)
    cloudflare_account_id: str | None = None
    cloudflare_api_token: SecretStr | None = None
    # API / UI banner backgrounds: placeholder or flux (checked in api/app.py). The CLI uses --images.
    campaignforge_images: str = "placeholder"
    # Logo watermark on every banner (API, studio CLI). Missing or unreadable = a run warning.
    # Default: the wordmark scripts/make_logo.py draws from the brand documents.
    campaignforge_logo: str = "data/brand/logo.png"
    # Optional: web research through Tavily first, DuckDuckGo as the backup (tools/search.py).
    # Empty -> DuckDuckGo only, as before. Never logged or written to any output.
    tavily_api_key: SecretStr | None = None

    @field_validator("llm_backoff_s")
    @classmethod
    def _backoff_list(cls, v: str) -> str:
        try:
            waits = [float(x) for x in v.split(",") if x.strip()]
        except ValueError:
            raise ValueError("LLM_BACKOFF_S must be seconds separated by commas, e.g. 2,5,12,30") from None
        if not waits or any(w < 0 or w > 300 for w in waits):
            raise ValueError("LLM_BACKOFF_S needs at least one wait, each 0-300 seconds")
        return ",".join(f"{w:g}" for w in waits)

    @property
    def backoff_schedule(self) -> tuple[float, ...]:
        return tuple(float(x) for x in self.llm_backoff_s.split(","))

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
