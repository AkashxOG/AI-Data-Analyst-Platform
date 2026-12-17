"""Chat-model factory: Claude (Anthropic) or Gemini (Google).

The rest of the app never imports a provider directly; it asks `make_llm()`
for "the configured model". Both providers plug into the same LangChain
agent, tools, memory and structured outputs.

Claude-specific notes (current models such as Claude Opus 5.5):
- `temperature` is not sent: current Claude models reject sampling parameters.
- Thinking is always on for Claude Opus 5.5, so we set adaptive thinking
  explicitly and control depth with `effort` instead.
- Forced tool use (`tool_choice="any"`) is rejected by these models. With adaptive
  thinking enabled, langchain-anthropic drops the forced choice, and the system
  prompt tells the model to finish with the `FinalAnswer` tool.
- Server-side refusal fallbacks are on (`fallbacks: "default"`): if the model
  declines a request for policy reasons, the API retries it on a suitable
  fallback model inside the same call.
"""
from __future__ import annotations

from typing import Any

import warnings

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from .config import Settings

CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Expected, by design: LangChain's ToolStrategy asks for tool_choice="any", which current
# Claude models reject; langchain-anthropic drops it because thinking is on, and warns.
warnings.filterwarnings("ignore", message="tool_choice is forced but thinking is enabled")
# Block types from a declined partial that must not be echoed before a fallback boundary.
_PRE_BOUNDARY_DROP = {"thinking", "redacted_thinking", "tool_use"}


def _fix_fallback_blocks(content: list[Any]) -> list[Any]:
    """Make echoed `fallback` blocks match the API's request format.

    1. langchain-anthropic serialises the block's `from` field as `from_` (the
       Python-safe name), which the API doesn't accept, so we rename it.
    2. Following Anthropic's rules for continuing after a fallback, thinking /
       tool_use blocks that appear *before* the last fallback block belong to the
       declined attempt and are omitted. The fallback block itself stays exactly
       where it was.
    """
    if not any(isinstance(b, dict) and b.get("type") == "fallback" for b in content):
        return content
    last = max(i for i, b in enumerate(content) if isinstance(b, dict) and b.get("type") == "fallback")
    out = []
    for i, block in enumerate(content):
        if not isinstance(block, dict):
            out.append(block)
            continue
        if block.get("type") == "fallback":
            block = dict(block)
            if "from_" in block:
                block["from"] = block.pop("from_")
            out.append({k: block[k] for k in ("type", "from", "to", "trigger") if k in block})
        elif i < last and block.get("type") in _PRE_BOUNDARY_DROP:
            continue
        else:
            out.append(block)
    return out


def _claude_class():
    from langchain_anthropic import ChatAnthropic

    class BIChatAnthropic(ChatAnthropic):
        """ChatAnthropic plus correct echoing of server-side fallback blocks."""

        def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict:
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            for message in payload.get("messages", []):
                if message.get("role") == "assistant" and isinstance(message.get("content"), list):
                    message["content"] = _fix_fallback_blocks(message["content"])
            return payload

    return BIChatAnthropic


def make_llm(settings: Settings) -> BaseChatModel:
    """Build the chat model for the configured provider."""
    if settings.provider == "claude":
        cls = _claude_class()
        kwargs: dict[str, Any] = dict(
            model=settings.claude_model,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            output_config={"effort": settings.claude_effort},
            betas=[CLAUDE_FALLBACK_BETA],
            model_kwargs={"fallbacks": "default"},
            max_retries=2,
            default_request_timeout=180,
        )
        # Only pass a key when one is set. Otherwise the Anthropic SDK finds
        # credentials itself (ANTHROPIC_API_KEY, or an `ant auth login` profile).
        if settings.anthropic_api_key:
            kwargs["api_key"] = settings.anthropic_api_key
        return cls(**kwargs)
    if settings.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=settings.chat_model, temperature=settings.temperature,
                                      google_api_key=settings.google_api_key, max_retries=2, timeout=90)
    raise RuntimeError("No AI provider configured (demo mode).")


def structured_output_method(settings: Settings) -> str:
    """Claude: native JSON-schema structured outputs (no forced tool call).
    Gemini: function calling, which works well there."""
    return "json_schema" if settings.provider == "claude" else "function_calling"


def refusal_text(message: BaseMessage) -> str | None:
    """If a Claude response was declined for safety reasons (and no fallback model
    could answer), return a short user-facing explanation."""
    meta = getattr(message, "response_metadata", None) or {}
    if meta.get("stop_reason") != "refusal":
        return None
    details = meta.get("stop_details") or {}
    category = details.get("category") if isinstance(details, dict) else None
    extra = f" (category: {category})" if category else ""
    return ("Claude declined to answer this request for safety reasons" + extra +
            ". Try rephrasing the question in terms of the business data.")
