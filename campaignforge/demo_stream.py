"""Manual check: stream a real answer from your configured provider.

Run:  python -m campaignforge.demo_stream "your prompt here"
"""
import sys

from campaignforge.llm.client import build_client


def main() -> None:
    # Windows CMD often uses a legacy code page; force UTF-8 so model output can't crash printing.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    prompt = " ".join(sys.argv[1:]) or (
        "Write a two-sentence LinkedIn post announcing a new B2B analytics product."
    )
    client = build_client()
    resp = client.generate(prompt, on_token=lambda t: print(t, end="", flush=True))
    print("\n--- telemetry ---")
    print(f"provider/model : {resp.provider} / {resp.model}")
    print(f"first token    : {resp.time_to_first_token_s:.2f}s")
    print(f"total latency  : {resp.latency_s:.2f}s")
    print(f"attempts       : {resp.attempts}")
    print(
        f"tokens         : prompt={resp.usage.prompt_tokens} "
        f"completion={resp.usage.completion_tokens} total={resp.usage.total_tokens}"
    )


if __name__ == "__main__":
    main()
