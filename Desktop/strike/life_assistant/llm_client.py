from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI
except ImportError:  # pragma: no cover - handled at runtime if deps missing
    HumanMessage = None  # type: ignore[assignment]
    SystemMessage = None  # type: ignore[assignment]
    ChatOpenAI = None  # type: ignore[assignment]


DEFAULT_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
DEFAULT_BASE_URL = "https://api.x.ai/v1"


def _clean_env_value(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().strip('"').strip("'").strip()
    return cleaned or None


def _read_env_fallback(name: str) -> str | None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return None

    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        if key.strip() == name:
            return _clean_env_value(value)
    return None


def _get_env(name: str) -> str | None:
    return _clean_env_value(os.getenv(name)) or _read_env_fallback(name)


def _resolve_base_url() -> str:
    base_url = (_get_env("GROK_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    if base_url.endswith("/chat/completions"):
        return base_url[: -len("/chat/completions")]
    return base_url


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text_value = item.get("text")
                if isinstance(text_value, str):
                    parts.append(text_value)
                continue
            if hasattr(item, "text"):
                text_value = getattr(item, "text")
                if isinstance(text_value, str):
                    parts.append(text_value)
        return " ".join(parts).strip()
    return str(content).strip()


def call_grok(
    prompt: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 512,
    model: str | None = None,
    system_prompt: str | None = None,
) -> str:
    """
    Send a prompt to a Grok-compatible OpenAI endpoint using LangChain ChatOpenAI.
    """
    if ChatOpenAI is None or HumanMessage is None or SystemMessage is None:
        raise RuntimeError(
            "Missing LangChain dependencies. Install: "
            "langchain langchain-openai"
        )

    api_key = _get_env("GROK_API_KEY")
    if not api_key:
        raise ValueError("Missing GROK_API_KEY environment variable.")

    # REVISION: Robust model name lookup with fallback
    resolved_model = (
        model
        or _get_env("GROK_MODEL")
        or _get_env("grok_model")
        or DEFAULT_MODEL
    ).strip()
    # REVISION: Added max_retries and increased timeout for complex reasoning
    chat_model = ChatOpenAI(
        model=resolved_model,
        api_key=api_key,
        base_url=_resolve_base_url(),
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=float(_get_env("GROK_TIMEOUT_SECONDS") or "45"), 
        max_retries=3, # Standard DevOps practice for API resilience
    )

    messages = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=prompt))

    try:
        response = chat_model.invoke(messages)
        return _extract_text(response.content)
    except Exception as e:
        # REVISION: Surface the specific error for easier debugging
        error_msg = f"[LLM Client Error] {str(e)}"
        print(error_msg)
        return f"Error: The assistant is currently unavailable. ({str(e)})"
    
