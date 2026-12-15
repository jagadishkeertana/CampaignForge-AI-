"""Builds the configured LLM provider and the RAG embedder. One switch: DEFAULT_PROVIDER.

Embeddings always come from Gemini (`gemini-embedding-001`), whatever model writes the
copy: Anthropic has no embeddings endpoint, and an index must be queried with the same
embedding model that built it. Without a Gemini key, retrieval still runs on BM25 alone
and the run reports it as keyword-only.
"""

from typing import Any

from campaignforge.config import Provider, Settings
from campaignforge.llm.base import LLMError
from campaignforge.rag.embeddings import DIM, MODEL, Embedder, GeminiEmbedder, UnavailableEmbedder

PROVIDERS: tuple[Provider, ...] = ("gemini", "anthropic")


def build_tool_provider(settings: Settings, name: Provider | None = None) -> Any:
    """A provider with both `stream` (structured output) and `generate_turn` (tools)."""
    name = name or settings.default_provider
    if name == "gemini":
        from campaignforge.llm.gemini_tools import GeminiToolProvider

        return GeminiToolProvider(
            api_key=settings.require_key("gemini"),
            model=settings.gemini_model,
            timeout_s=settings.request_timeout_s,
        )
    if name == "anthropic":
        from campaignforge.llm.anthropic_tools import AnthropicToolProvider

        return AnthropicToolProvider(
            api_key=settings.require_key("anthropic"),
            model=settings.anthropic_model,
            timeout_s=settings.request_timeout_s,
            default_max_tokens=settings.anthropic_max_tokens,
        )
    raise LLMError(
        f"Provider '{name}' is not implemented yet (available: {', '.join(PROVIDERS)})."
    )


def build_embedder(settings: Settings, provider: Any | None = None) -> Embedder:
    """Gemini embeddings, reusing the Gemini SDK client when the provider already has one."""
    if getattr(provider, "name", None) == "gemini" and getattr(provider, "sdk_client", None):
        return GeminiEmbedder(provider.sdk_client)
    key = settings.gemini_api_key.get_secret_value().strip() if settings.gemini_api_key else ""
    if not key:
        return UnavailableEmbedder(
            f"{MODEL}:{DIM}", "GEMINI_API_KEY is not set (needed for embeddings)"
        )
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=int(settings.request_timeout_s * 1000)),
    )
    return GeminiEmbedder(client)
