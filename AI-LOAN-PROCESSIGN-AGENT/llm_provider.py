"""LLM Provider Factory — Local-first Ollama integration with graceful fallback.

Primary: Local Ollama (http://localhost:11434, default llama3.2:3b) — free, local, no paid API required.
Optional secondary: Google Gemini if GOOGLE_API_KEY is explicitly configured.
Fallback: Deterministic template/rule-based response when no LLM is reachable.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"


def get_ollama_config() -> tuple[str, str]:
    """Return configured (base_url, model) for local Ollama."""
    base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).rstrip("/")
    model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    return base_url, model


def get_available_ollama_models(base_url: str | None = None, timeout: float = 2.0) -> list[str]:
    """Return list of model names available on local Ollama server, or empty list."""
    try:
        import httpx

        url = (base_url or get_ollama_config()[0]).rstrip("/")
        resp = httpx.get(f"{url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", []) if "name" in m]
    except Exception:
        return []


def is_ollama_available(base_url: str | None = None, timeout: float = 2.0) -> bool:
    """Return True if local Ollama HTTP server is reachable."""
    try:
        import httpx

        url = (base_url or get_ollama_config()[0]).rstrip("/")
        resp = httpx.get(f"{url}/api/tags", timeout=timeout)
        return resp.status_code == 200
    except Exception:
        return False


def _try_ollama(model_override: str | None = None, base_url_override: str | None = None) -> BaseChatModel | None:
    """Attempt to connect to local Ollama instance."""
    try:
        from langchain_ollama import ChatOllama
        import httpx

        cfg_url, cfg_model = get_ollama_config()
        base_url = (base_url_override or cfg_url).rstrip("/")
        model = model_override or cfg_model

        resp = httpx.get(f"{base_url}/api/tags", timeout=2.5)
        resp.raise_for_status()

        available = [m["name"] for m in resp.json().get("models", []) if "name" in m]
        matched = any(model == m or model in m or m.startswith(model.split(":")[0]) for m in available)

        if not matched:
            logger.warning(f"Ollama running but '{model}' not found. Available: {available}")
            if available:
                model = available[0]
                logger.info(f"Using available Ollama model: {model}")
            else:
                return None

        llm = ChatOllama(model=model, base_url=base_url, temperature=0.1, num_ctx=4096)
        logger.info(f"Ollama provider ready: {model} at {base_url}")
        return llm
    except Exception as e:
        logger.warning(f"Ollama unavailable: {e}")
        return None


def _try_gemini() -> BaseChatModel | None:
    """Attempt to use Google Gemini only if GOOGLE_API_KEY is explicitly configured."""
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            return None

        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=0.1,
            convert_system_message_to_human=True,
        )
        logger.info(f"Gemini provider ready: {model}")
        return llm
    except Exception as e:
        logger.warning(f"Gemini unavailable: {e}")
        return None


def get_llm(preferred_provider: str | None = None, allow_fallback: bool = True) -> BaseChatModel:
    """Get the configured LLM provider.

    Defaults to local Ollama (`llama3.2:3b` at `http://localhost:11434`).
    If a provider is explicitly requested and fallback is disabled, only that
    provider will be attempted.
    """
    preferred = (preferred_provider or os.getenv("LLM_PROVIDER", "ollama")).lower()
    providers = {"ollama": _try_ollama, "gemini": _try_gemini}

    if preferred in providers:
        llm = providers[preferred]()
        if llm:
            return llm
        if not allow_fallback:
            raise RuntimeError(f"Selected LLM provider '{preferred}' is not available.")

    if allow_fallback:
        for name, factory in providers.items():
            if name != preferred:
                llm = factory()
                if llm:
                    return llm

    raise RuntimeError(
        "No LLM provider available. "
        f"Start Ollama (`ollama serve` and `ollama pull {DEFAULT_OLLAMA_MODEL}`) "
        "or use deterministic fallback mode."
    )


def coerce_llm_text(content: Any) -> str:
    """Normalize provider-specific message content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif item.get("type") == "text" and isinstance(item.get("content"), str):
                    parts.append(item["content"])
            else:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if isinstance(content.get("content"), str):
            return content["content"]
    return str(content)


def parse_json_response(text: Any) -> dict:
    """Extract JSON object from LLM response, stripping markdown fences."""
    raw = coerce_llm_text(text).strip()
    if raw.startswith("```"):
        lines = [line for line in raw.splitlines() if not line.strip().startswith("```")]
        raw = "\n".join(lines).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            return json.loads(match.group(0))
        raise


def invoke_structured_json(
    prompt: Any,
    variables: dict[str, Any],
    preferred_provider: str = "ollama",
    fallback_fn: Callable[[], dict] | None = None,
) -> tuple[dict, bool]:
    """Invoke prompt against local LLM and parse JSON, with graceful fallback.

    Returns:
        (parsed_dict, used_llm_bool)
    """
    if preferred_provider == "fallback":
        return (fallback_fn() if fallback_fn else {}, False)

    try:
        llm = get_llm(preferred_provider=preferred_provider, allow_fallback=False)
        chain = prompt | llm
        response = chain.invoke(variables)
        return parse_json_response(response.content), True
    except Exception as exc:
        logger.warning(f"LLM structured invocation failed ({preferred_provider}): {exc}")
        if fallback_fn is not None:
            return fallback_fn(), False
        return {}, False
