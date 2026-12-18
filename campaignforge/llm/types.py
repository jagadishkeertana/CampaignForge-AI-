"""Plain data shapes shared by every LLM provider and by the rest of the app."""

from pydantic import BaseModel, ConfigDict, Field


class Usage(BaseModel):
    """Token counts for one call. Frozen = immutable once created."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class StreamChunk(BaseModel):
    """One piece of a streamed answer. `usage` is set when the provider reports it."""

    text: str = ""
    usage: Usage | None = None


class LLMResponse(BaseModel):
    """The finished result of one generation, with telemetry."""

    text: str
    provider: str
    model: str
    usage: Usage
    latency_s: float = Field(ge=0)
    time_to_first_token_s: float | None = Field(default=None, ge=0)
    attempts: int = Field(default=1, ge=1)
    retry_waits_s: list[float] = Field(default_factory=list)  # backoff before each retry (v3)
    cost_usd: float | None = Field(default=None, ge=0)