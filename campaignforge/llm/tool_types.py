"""Provider-neutral types for tool calling. No SDK imports here."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ToolSpec(BaseModel):
    """What the model is told about a tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    description: str = Field(min_length=10)
    parameters: dict[str, Any]  # JSON Schema of the arguments


class ToolCall(BaseModel):
    """What the model asks for. The args are untrusted until validated."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    id: str | None = None


class ToolResult(BaseModel):
    """What we send back: either data or an error, never both."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    ok: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    call_id: str | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> "ToolResult":
        if self.ok and (self.data is None or self.error is not None):
            raise ValueError("a successful result needs data and no error")
        if not self.ok and (not self.error or self.data is not None):
            raise ValueError("a failed result needs an error and no data")
        return self

    def to_response(self) -> dict[str, Any]:
        """The dictionary the model will receive."""
        if self.ok:
            return {"result": self.data}
        return {"error": self.error}