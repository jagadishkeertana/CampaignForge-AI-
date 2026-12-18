"""LLMClient plus tool turns, with the same retry and cost tracking."""

import time

from campaignforge.llm.base import LLMTransientError
from campaignforge.llm.client import LLMClient
from campaignforge.llm.pricing import estimate_cost
from campaignforge.llm.tool_types import ToolSpec
from campaignforge.llm.turns import Message, ModelTurn
from campaignforge.llm.types import LLMResponse


class ToolLLMClient(LLMClient):
    def generate_turn(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        system: str | None = None,
        label: str = "tools",
    ) -> ModelTurn:
        start = time.perf_counter()
        attempt = 0
        waits: list[float] = []
        while True:
            attempt += 1
            try:
                turn = self._provider.generate_turn(messages, tools, system=system)
                break
            except LLMTransientError as exc:
                if attempt > self._max_retries:
                    raise LLMTransientError(
                        f"{exc} (gave up after {attempt} attempts, waited {sum(waits):.0f} s)"
                    ) from exc
                self._wait(attempt - 1, waits)

        if self.tracker is not None:
            latency = time.perf_counter() - start
            names = ", ".join(c.name for c in turn.tool_calls)
            self.tracker.record(
                LLMResponse(
                    text=turn.message.text or f"[tool calls: {names}]",
                    provider=self._provider.name,
                    model=self._provider.model,
                    usage=turn.usage,
                    latency_s=latency,
                    time_to_first_token_s=latency,  # not streamed
                    attempts=attempt,
                    retry_waits_s=waits,
                    cost_usd=estimate_cost(
                        self._provider.name,
                        self._provider.model,
                        turn.usage,
                        self._prices,
                    ),
                ),
                label,
            )
        return turn