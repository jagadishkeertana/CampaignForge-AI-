import pytest
from pydantic import ValidationError

from campaignforge.config import ConfigError, Settings

KEYS = ["GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEFAULT_PROVIDER",
        "GEMINI_MODEL", "MAX_RETRIES", "REQUEST_TIMEOUT_S"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)


def test_defaults_without_any_env():
    s = Settings(_env_file=None)
    assert s.default_provider == "gemini"
    assert s.max_retries == 3
    assert s.gemini_api_key is None


def test_reads_key_from_env_var(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-123")
    s = Settings(_env_file=None)
    assert s.require_key("gemini") == "fake-key-123"


def test_reads_key_from_dotenv_file(tmp_path):
    f = tmp_path / ".env"
    f.write_text("GEMINI_API_KEY=from-file\nMAX_RETRIES=5\n")
    s = Settings(_env_file=f)
    assert s.require_key("gemini") == "from-file"
    assert s.max_retries == 5


def test_secret_never_appears_in_repr_or_str(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-value")
    s = Settings(_env_file=None)
    assert "super-secret-value" not in repr(s)
    assert "super-secret-value" not in str(s)


def test_missing_key_raises_clear_error():
    s = Settings(_env_file=None)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        s.require_key("gemini")


def test_blank_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    with pytest.raises(ConfigError):
        Settings(_env_file=None).require_key("gemini")


def test_invalid_values_are_rejected(monkeypatch):
    monkeypatch.setenv("MAX_RETRIES", "99")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.setenv("MAX_RETRIES", "2")
    monkeypatch.setenv("DEFAULT_PROVIDER", "grok")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_default_gemini_model_is_the_verified_one():
    assert Settings(_env_file=None).gemini_model == "gemini-3.5-flash-lite"