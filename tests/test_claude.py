"""Claude provider tests - no network, no credentials.

A tiny local HTTP server pretends to be the Anthropic Messages API: it replays
scripted responses and records every request body. That exercises the real
chain (BIAgent -> LangChain -> official Anthropic SDK -> HTTP) and lets us
check exactly what would be sent to Anthropic."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from bi_copilot.agent import BIAgent, make_checkpointer
from bi_copilot.config import Settings
from bi_copilot.llm import _fix_fallback_blocks, make_llm, refusal_text, structured_output_method

BASE = dict(google_api_key=None, chat_model="gemini-x", embedding_model="e", temperature=0.1, max_upload_mb=5, max_rows=10)


def claude_settings(**kw) -> Settings:
    return Settings(**{**BASE, "anthropic_api_key": "sk-ant-test", "llm_provider": "claude", **kw})


def _msg(content, stop="tool_use", model="claude-opus-5-5", stop_details=None):
    return {"id": "msg_x", "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": stop, "stop_sequence": None, "stop_details": stop_details,
            "usage": {"input_tokens": 10, "output_tokens": 5}}


class FakeAnthropic:
    def __init__(self, responses):
        self.responses, self.requests = list(responses), []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                owner.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                data = json.dumps(owner.responses.pop(0)).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture()
def fake_claude(monkeypatch):
    servers = []

    def start(responses):
        srv = FakeAnthropic(responses)
        servers.append(srv)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", srv.url)
        return srv
    yield start
    for s in servers:
        s.close()


# ----------------------------------------------------------------- settings
def test_provider_resolution():
    assert Settings(**BASE).provider is None
    assert Settings(**{**BASE, "anthropic_api_key": "k"}).provider == "claude"
    assert Settings(**{**BASE, "google_api_key": "g"}).provider == "gemini"
    assert Settings(**{**BASE, "anthropic_api_key": "k", "google_api_key": "g"}).provider == "claude"
    # LLM_PROVIDER=claude without a key -> SDK uses `ant auth login` credentials
    assert Settings(**{**BASE, "llm_provider": "claude"}).provider == "claude"
    assert Settings(**{**BASE, "llm_provider": "gemini"}).provider is None
    assert Settings(**{**BASE, "anthropic_api_key": "k", "llm_provider": "none"}).provider is None


def test_claude_model_config():
    llm = make_llm(claude_settings())
    assert llm.model == "claude-opus-5-5"
    assert llm.thinking == {"type": "adaptive"}
    assert llm.temperature is None
    assert structured_output_method(claude_settings()) == "json_schema"
    # no key -> nothing passed, so the SDK can resolve env vars / `ant auth login` profile
    assert make_llm(claude_settings(anthropic_api_key=None)).anthropic_api_key.get_secret_value() == ""


# ------------------------------------------------------- fallback block fix
def test_fallback_block_echo_is_fixed():
    content = [
        {"type": "thinking", "thinking": "", "signature": "old"},
        {"type": "tool_use", "id": "t0", "name": "x", "input": {}},
        {"type": "text", "text": "partial"},
        {"type": "fallback", "from_": {"model": "a"}, "to": {"model": "b"}, "trigger": {"type": "refusal"}},
        {"type": "thinking", "thinking": "", "signature": "new"},
        {"type": "tool_use", "id": "t1", "name": "y", "input": {}},
    ]
    out = _fix_fallback_blocks(content)
    assert [b["type"] for b in out] == ["text", "fallback", "thinking", "tool_use"]
    assert out[1] == {"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}, "trigger": {"type": "refusal"}}
    assert out[2]["signature"] == "new"
    plain = [{"type": "text", "text": "hi"}]
    assert _fix_fallback_blocks(plain) is plain


# ------------------------------------------------- end-to-end over HTTP
def test_agent_end_to_end_over_http(fake_claude, analyzer, roles, profile, sales_df):
    srv = fake_claude([
        # Q1 step 1: the requested model declined, a fallback model answered with a tool call
        _msg([{"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-4-8"},
               "trigger": {"type": "refusal", "category": "cyber"}},
              {"type": "thinking", "thinking": "", "signature": "sig1"},
              {"type": "tool_use", "id": "toolu_1", "name": "sum_column", "input": {"column": "revenue"}}],
             model="claude-opus-4-8"),
        # Q1 step 2: final structured answer
        _msg([{"type": "thinking", "thinking": "", "signature": "sig2"},
              {"type": "tool_use", "id": "toolu_2", "name": "FinalAnswer",
               "input": {"answer": "Total revenue is computed.", "key_metrics": [{"label": "Revenue", "value": "1"}],
                         "follow_up_questions": ["By region?"]}}]),
        # Q2: model answers directly
        _msg([{"type": "tool_use", "id": "toolu_3", "name": "FinalAnswer", "input": {"answer": "Follow-up ok."}}]),
    ])
    agent = BIAgent(analyzer, roles, profile, "sales.csv", make_llm(claude_settings()), None, make_checkpointer())
    r1 = agent.ask("What is my total revenue?", "ds:claude:0")
    assert r1.answer == "Total revenue is computed."
    assert r1.tool_calls == [{"tool": "sum_column", "args": {"column": "revenue"}}]
    r2 = agent.ask("And by region?", "ds:claude:0")
    assert r2.answer == "Follow-up ok."

    first = srv.requests[0]
    assert first["path"].startswith("/v1/messages")
    b = first["body"]
    assert b["model"] == "claude-opus-5-5"
    assert "temperature" not in b and "top_p" not in b and "top_k" not in b
    assert b["thinking"] == {"type": "adaptive"}
    assert b["output_config"]["effort"] == "medium"
    assert b["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in first["headers"].get("anthropic-beta", "")
    assert b.get("tool_choice", {}).get("type") not in ("any", "tool")     # forced tool use is rejected by Opus 5.5
    assert {"sum_column", "FinalAnswer", "find_anomalies"} <= {t["name"] for t in b["tools"]}
    assert b["max_tokens"] == 16000

    # The tool result sent back contains the real pandas number
    tool_result = srv.requests[1]["body"]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result"
    assert f"{sales_df['revenue'].sum():.2f}"[:6] in json.dumps(tool_result)

    # Q2 request: history replayed append-only, fallback block echoed with "from", thinking unchanged
    history = srv.requests[2]["body"]["messages"]
    first_assistant = next(m for m in history if m["role"] == "assistant")
    types = [blk["type"] for blk in first_assistant["content"]]
    assert types == ["fallback", "thinking", "tool_use"]
    fb = first_assistant["content"][0]
    assert "from" in fb and "from_" not in fb and fb["from"] == {"model": "claude-opus-5-5"}
    assert first_assistant["content"][1]["signature"] == "sig1"
    assert [m["content"] for m in history if m["role"] == "user"][0] == "What is my total revenue?"


def test_refusal_is_reported(fake_claude, analyzer, roles, profile):
    fake_claude([_msg([], stop="refusal", stop_details={"type": "refusal", "category": "cyber", "explanation": None})])
    agent = BIAgent(analyzer, roles, profile, "sales.csv", make_llm(claude_settings()), None, make_checkpointer())
    reply = agent.ask("something declined", "t:claude:0")
    assert "declined" in reply.answer.lower()


def test_refusal_text_helper():
    class M:
        response_metadata = {"stop_reason": "refusal", "stop_details": {"category": "bio"}}
    assert "bio" in refusal_text(M())
    M.response_metadata = {"stop_reason": "end_turn"}
    assert refusal_text(M()) is None


def test_insight_report_uses_native_structured_output(fake_claude):
    from bi_copilot.agent import ai_insight_report
    from bi_copilot.insights import Insight
    report = {"executive_summary": "Sales fell.", "insights": [
        {"title": f"T{i}", "explanation": "e", "recommendation": "r"} for i in range(5)]}
    srv = fake_claude([_msg([{"type": "text", "text": json.dumps(report)}], stop="end_turn")])
    out = ai_insight_report(make_llm(claude_settings()), "sales.csv", [Insight("A", "b", "neutral")],
                            method="json_schema")
    assert out.executive_summary == "Sales fell." and len(out.insights) == 5
    body = srv.requests[0]["body"]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "tool_choice" not in body and "output_format" not in body
