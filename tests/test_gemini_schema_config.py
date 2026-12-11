from types import SimpleNamespace

from tests.test_gemini_provider import make_provider

SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}


def test_schema_turns_on_json_mode_and_is_passed_through():
    provider, models = make_provider([SimpleNamespace(text="{}", usage_metadata=None)])
    list(provider.stream("p", response_schema=SCHEMA))
    cfg = models.calls[0]["config"]
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_json_schema == SCHEMA


def test_without_schema_json_mode_stays_off():
    provider, models = make_provider([SimpleNamespace(text="hi", usage_metadata=None)])
    list(provider.stream("p"))
    cfg = models.calls[0]["config"]
    assert cfg.response_mime_type is None and cfg.response_json_schema is None