"""Central configuration.

Why a config module? Every setting (API key, model names, limits) lives in
one place and is read from environment variables / a `.env` file. The API
key is never hard-coded in the source code, so it can't leak via GitHub.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA_PATH = PROJECT_ROOT / "data" / "sample_ecommerce.csv"

# Load variables from .env (if present) into os.environ. Existing real
# environment variables win over the file.
load_dotenv(PROJECT_ROOT / ".env", override=False)


PROVIDERS = ("claude", "gemini")


@dataclass(frozen=True)
class Settings:
    google_api_key: str | None
    chat_model: str
    embedding_model: str
    temperature: float
    max_upload_mb: int
    max_rows: int
    anthropic_api_key: str | None = None
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = "medium"
    llm_provider: str = "auto"   # "auto" | "claude" | "gemini"

    @property
    def provider(self) -> str | None:
        """Which LLM answers questions: "claude", "gemini" or None (demo mode).

        - LLM_PROVIDER=claude works even without ANTHROPIC_API_KEY: the Anthropic
          SDK then uses the credentials from `ant auth login`.
        - LLM_PROVIDER=gemini needs a Google key.
        - auto: Claude if an Anthropic key is set, else Gemini if a Google key is set.
        """
        if self.llm_provider == "none":   # set by the UI when the chosen provider has no credentials
            return None
        if self.llm_provider == "claude":
            return "claude"
        if self.llm_provider == "gemini":
            return "gemini" if self.google_api_key else None
        if self.anthropic_api_key:
            return "claude"
        if self.google_api_key:
            return "gemini"
        return None

    @property
    def ai_enabled(self) -> bool:
        """True when an AI provider is configured (otherwise demo mode)."""
        return self.provider is not None

    @property
    def model_label(self) -> str:
        return self.claude_model if self.provider == "claude" else self.chat_model


def _clean(value: str | None) -> str | None:
    return value.strip() if value and value.strip() else None


def get_settings() -> Settings:
    # Note: BI_-prefixed names, because tools such as Claude Code set their own
    # CLAUDE_* variables in the shell, which must not change this app's behaviour.
    provider = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
    return Settings(
        google_api_key=_clean(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")),
        chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
        embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"),
        temperature=float(os.getenv("GEMINI_TEMPERATURE", "0.1")),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "50")),
        max_rows=int(os.getenv("MAX_ROWS", "1000000")),
        anthropic_api_key=_clean(os.getenv("ANTHROPIC_API_KEY")),
        claude_model=os.getenv("BI_CLAUDE_MODEL", "claude-opus-5-5"),
        claude_effort=os.getenv("BI_CLAUDE_EFFORT", "medium"),
        llm_provider=provider if provider in PROVIDERS else "auto",
    )
