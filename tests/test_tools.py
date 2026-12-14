import pytest
from pydantic import Field, ValidationError

from campaignforge.llm.tool_types import ToolCall, ToolResult
from campaignforge.tools.registry import Tool, ToolArgs, ToolError, ToolRegistry


class CtrArgs(ToolArgs):
    clicks: int = Field(ge=0)
    impressions: int = Field(gt=0)


def ctr(args: CtrArgs) -> dict:
    if args.clicks > args.impressions:
        raise ToolError("clicks cannot exceed impressions")
    return {"ctr_pct": round(args.clicks / args.impressions * 100, 2)}


def make_registry(handler=ctr) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool("calculate_ctr", "Calculate click-through rate.", CtrArgs, handler)
    )
    return registry


def run(registry: ToolRegistry, **args) -> ToolResult:
    return registry.execute(ToolCall(name="calculate_ctr", args=args, id="c1"))


def test_spec_exposes_json_schema():
    spec = make_registry().specs()[0]
    assert spec.name == "calculate_ctr"
    assert set(spec.parameters["required"]) == {"clicks", "impressions"}
    assert spec.parameters["additionalProperties"] is False


def test_valid_call_returns_data_and_keeps_call_id():
    result = run(make_registry(), clicks=50, impressions=2000)
    assert result.ok
    assert result.call_id == "c1"
    assert result.to_response() == {"result": {"ctr_pct": 2.5}}


def test_unknown_tool_lists_available_tools():
    result = make_registry().execute(ToolCall(name="delete_everything"))
    assert not result.ok
    assert "calculate_ctr" in result.error


@pytest.mark.parametrize(
    "args, bad_field",
    [
        ({"clicks": 1}, "impressions"),
        ({"clicks": -1, "impressions": 10}, "clicks"),
        ({"clicks": 1, "impressions": 0}, "impressions"),
        ({"clicks": "many", "impressions": 10}, "clicks"),
        ({"clicks": 1, "impressions": 10, "extra": 1}, "extra"),
    ],
)
def test_bad_arguments_never_reach_handler(args, bad_field):
    calls = []
    result = run(make_registry(handler=calls.append), **args)
    assert not result.ok
    assert bad_field in result.error
    assert calls == []


def test_tool_error_message_is_shown():
    result = run(make_registry(), clicks=20, impressions=10)
    assert result.error == "clicks cannot exceed impressions"


def test_unexpected_crash_hides_details():
    def broken(args):
        raise RuntimeError("secret-api-key-123")

    result = run(make_registry(handler=broken), clicks=1, impressions=10)
    assert not result.ok
    assert "RuntimeError" in result.error
    assert "secret" not in result.error


@pytest.mark.parametrize("bad_output", ["text", {"x": object()}, {"x": float("nan")}])
def test_non_json_output_is_a_failure(bad_output):
    result = run(make_registry(handler=lambda a: bad_output), clicks=1, impressions=10)
    assert not result.ok


def test_duplicate_registration_rejected():
    registry = make_registry()
    with pytest.raises(ValueError):
        registry.register(
            Tool("calculate_ctr", "Calculate click-through rate.", CtrArgs, ctr)
        )


def test_bad_tool_name_rejected_at_registration():
    with pytest.raises(ValidationError):
        ToolRegistry().register(
            Tool("bad name!", "Calculate click-through rate.", CtrArgs, ctr)
        )


def test_result_cannot_be_both_success_and_error():
    with pytest.raises(ValidationError):
        ToolResult(name="x", ok=True, data={}, error="boom")