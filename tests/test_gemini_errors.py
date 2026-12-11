"""Runs the REAL google-genai SDK against a tiny local fake Gemini server (no key, no internet)."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from google import genai
from google.genai import types

from campaignforge.llm.base import LLMError, LLMTransientError
from campaignforge.llm.client import LLMClient
from campaignforge.llm.gemini_provider import GeminiProvider

SSE_OK = (
    'data: {"candidates":[{"content":{"parts":[{"text":"Hello "}],"role":"model"}}]}\n\n'
    'data: {"candidates":[{"content":{"parts":[{"text":"world"}],"role":"model"}}],'
    '"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2,"totalTokenCount":5}}\n\n'
)


class FakeGemini:
    def __init__(self, script):
        self.script = list(script)  # one mode per request; the last one repeats
        self.hits = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length", 0)))
                mode = outer.script[min(outer.hits, len(outer.script) - 1)]
                outer.hits += 1
                if mode == "slow":
                    time.sleep(1.0)
                    mode = "ok"
                if mode == "ok":
                    body, code, ctype = SSE_OK.encode(), 200, "text/event-stream"
                else:
                    code = int(mode)
                    body = json.dumps(
                        {"error": {"code": code, "message": f"fake {mode}", "status": "X"}}
                    ).encode()
                    ctype = "application/json"
                try:
                    self.send_response(code)
                    self.send_header("content-type", ctype)
                    self.send_header("content-length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass  # client already gave up (timeout test)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_gemini(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    made = []

    def start(*script):
        srv = FakeGemini(script)
        made.append(srv)
        return srv

    yield start
    for s in made:
        s.stop()


def provider_for(srv, timeout_ms=2000):
    client = genai.Client(
        api_key="fake",
        http_options=types.HttpOptions(base_url=srv.url, timeout=timeout_ms),
    )
    return GeminiProvider(api_key="fake", model="m", client=client)


@pytest.mark.parametrize("status", ["429", "503"])
def test_retryable_http_statuses_become_transient_errors(fake_gemini, status):
    srv = fake_gemini(status)
    with pytest.raises(LLMTransientError, match=status):
        list(provider_for(srv).stream("hi"))


def test_permanent_http_status_is_not_transient(fake_gemini):
    srv = fake_gemini("404")
    with pytest.raises(LLMError) as info:
        list(provider_for(srv).stream("hi"))
    assert not isinstance(info.value, LLMTransientError)


def test_timeout_becomes_transient_error(fake_gemini):
    srv = fake_gemini("slow")
    with pytest.raises(LLMTransientError, match="Network problem"):
        list(provider_for(srv, timeout_ms=300).stream("hi"))


def test_full_chain_recovers_from_503_then_429_then_succeeds(fake_gemini):
    srv = fake_gemini("503", "429", "ok")
    client = LLMClient(provider_for(srv), max_retries=3, sleep=lambda s: None)
    resp = client.generate("hi")
    assert resp.text == "Hello world"
    assert resp.attempts == 3 and srv.hits == 3
    assert resp.usage.total_tokens == 5


def test_full_chain_does_not_retry_a_404(fake_gemini):
    srv = fake_gemini("404", "ok")
    client = LLMClient(provider_for(srv), max_retries=3, sleep=lambda s: None)
    with pytest.raises(LLMError):
        client.generate("hi")
    assert srv.hits == 1