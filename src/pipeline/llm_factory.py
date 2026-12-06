"""
LLM factory for the CRAG pipeline.

    get_llm()           temperature = Settings.llm_temperature   (grader, rewriter, verifier)
    get_creative_llm()  alias of get_llm() kept for v0.1 imports
    get_generator_llm() temperature = Settings.generator_temperature

Provider, model, server URL, timeout and retry count come from
:mod:`src.config`. The default provider is a local Ollama server; ``openai``
targets any OpenAI-compatible local server (LM Studio, llama.cpp, vLLM) and
``gemini`` keeps the hosted Google model available as an opt-in.

For local providers the server is probed before use (and by ``is_configured``
for ``/ready``), so a stopped server or a model that was never pulled gives a
clear :class:`LLMNotConfiguredError` instead of a connection error mid-graph.

``override_llms(fake)`` is the seam tests (and offline demos) use to run the
whole graph without network access.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

import src.config as config

logger = logging.getLogger(__name__)

LLM_MODEL = config.LLM_MODEL
GEMINI_MODEL = LLM_MODEL  # v0.1 name

DEFAULT_BASE_URLS = {
    "ollama": "http://localhost:11434",
    "openai": "http://localhost:1234/v1",  # LM Studio; llama.cpp server uses :8080/v1
}
_PROBE_TIMEOUT_S = 2.0
_PROBE_TTL_S = 10.0  # /ready is polled by the UI; don't probe the server on every call

_lock = threading.Lock()
_instances: dict[str, Any] = {}
_override: Any | None = None


_probe_cache: dict[tuple, tuple[float, str | None]] = {}


class LLMNotConfiguredError(RuntimeError):
    """Raised when the LLM provider is unusable (server down, model missing, no API key)."""


def base_url(settings: config.Settings | None = None) -> str:
    settings = settings or config.get_settings()
    return (settings.llm_base_url or DEFAULT_BASE_URLS.get(settings.llm_provider, "")).rstrip("/")


def _ollama_has_model(available: list[str], model: str) -> bool:
    if model in available:
        return True
    # "llama3.1" is stored as "llama3.1:latest"
    return ":" not in model and f"{model}:latest" in available


def _probe(settings: config.Settings) -> str | None:
    """``None`` if the provider is usable, else a human-readable reason."""
    provider = settings.llm_provider
    if provider == "gemini":
        return None if settings.gemini_key() else "GEMINI_API_KEY is not set (CRAG_LLM_PROVIDER=gemini)"

    import requests

    url = base_url(settings)
    try:
        if provider == "ollama":
            r = requests.get(f"{url}/api/tags", timeout=_PROBE_TIMEOUT_S)
            r.raise_for_status()
            models = [m.get("name", "") for m in r.json().get("models", [])]
            if not _ollama_has_model(models, settings.llm_model):
                return f"model '{settings.llm_model}' is not pulled in Ollama (run: ollama pull {settings.llm_model})"
        else:
            headers = {"Authorization": f"Bearer {settings.llm_key()}"} if settings.llm_key() else {}
            r = requests.get(f"{url}/models", timeout=_PROBE_TIMEOUT_S, headers=headers)
            r.raise_for_status()
    except requests.RequestException as exc:
        hint = " (start it with: ollama serve)" if provider == "ollama" else ""
        logger.warning("LLM server probe failed at %s: %s", url, exc)
        return f"local LLM server not reachable at {url}{hint}"
    except ValueError:
        return f"unexpected response from LLM server at {url}"
    return None


def status() -> str | None:
    """Why the LLM cannot be used right now, or ``None`` if it can. Cached briefly."""
    if _override is not None:
        return None
    settings = config.get_settings()
    key = (settings.llm_provider, base_url(settings), settings.llm_model, bool(settings.gemini_key()))
    now = time.monotonic()
    cached = _probe_cache.get(key)
    if cached and now - cached[0] < _PROBE_TTL_S:
        return cached[1]
    reason = _probe(settings)
    _probe_cache[key] = (now, reason)
    return reason


class DeadlineTransport:
    """httpx transport that ends a request ``deadline_s`` after it starts.

    httpx's ``timeout`` is per read, and Ollama streams tokens, so a model that
    keeps trickling tokens (a Mac deep in swap) never trips it: one verifier call
    ran for 85 minutes. Raising mid-stream closes the connection, and Ollama
    stops generating when the client disconnects.
    """

    def __init__(self, deadline_s: float, inner: Any = None) -> None:
        import httpx

        self.deadline_s = deadline_s
        self.inner = inner or httpx.HTTPTransport()

    def handle_request(self, request: Any) -> Any:
        import httpx

        deadline = time.monotonic() + self.deadline_s
        response = self.inner.handle_request(request)
        body, limit = response.stream, self.deadline_s

        class Guarded(httpx.SyncByteStream):
            def __iter__(self) -> Iterator[bytes]:
                for chunk in body:
                    if time.monotonic() > deadline:
                        raise httpx.ReadTimeout(f"LLM call exceeded {limit:.0f} s", request=request)
                    yield chunk

            def close(self) -> None:
                body.close()

        return httpx.Response(response.status_code, headers=response.headers, stream=Guarded(), extensions=response.extensions)

    def close(self) -> None:
        self.inner.close()


def _build(temperature: float) -> Any:
    settings = config.get_settings()
    reason = status()
    if reason:
        raise LLMNotConfiguredError(reason)

    provider = settings.llm_provider
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        llm = ChatOllama(
            model=settings.llm_model,
            base_url=base_url(settings),
            temperature=temperature,
            num_ctx=settings.llm_num_ctx,
            reasoning=settings.llm_think,  # True/False = Ollama `think`; the trace goes to additional_kwargs
            client_kwargs={"timeout": settings.llm_timeout_s},
            sync_client_kwargs={"transport": DeadlineTransport(settings.llm_timeout_s)},  # graph nodes call the sync client
        )
    elif provider == "openai":
        llm = _local_openai_chat(settings, temperature)
    else:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:  # optional dependency since the switch to local models
            raise LLMNotConfiguredError("pip install langchain-google-genai to use CRAG_LLM_PROVIDER=gemini") from exc
        llm = ChatGoogleGenerativeAI(
            model=settings.llm_model,
            temperature=temperature,
            google_api_key=settings.gemini_key(),
            timeout=settings.llm_timeout_s,
            max_retries=settings.llm_max_retries,
        )
    logger.info("LLM loaded: %s/%s (temperature=%s)", provider, settings.llm_model, temperature)
    return llm


def _local_openai_chat(settings: config.Settings, temperature: float) -> Any:
    from langchain_openai import ChatOpenAI

    class LocalChatOpenAI(ChatOpenAI):
        """Structured output via ``response_format=json_schema``.

        LM Studio, llama.cpp and vLLM all enforce a JSON schema with constrained
        decoding; tool calling (ChatOpenAI's default) depends on the model's chat
        template and is often missing for local models.
        """

        def with_structured_output(self, schema, *, method="json_schema", **kwargs):  # type: ignore[override]
            return super().with_structured_output(schema, method=method, **kwargs)

    return LocalChatOpenAI(
        model=settings.llm_model,
        base_url=base_url(settings),
        api_key=settings.llm_key() or "not-needed",  # local servers ignore it; the client requires one
        temperature=temperature,
        timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )


def _get(kind: str, temperature: float) -> Any:
    if _override is not None:
        return _override
    if kind not in _instances:
        with _lock:
            if kind not in _instances:
                _instances[kind] = _build(temperature)
    return _instances[kind]


def get_llm() -> Any:
    return _get("default", config.get_settings().llm_temperature)


def get_creative_llm() -> Any:
    return get_llm()


def get_generator_llm() -> Any:
    return _get("generator", config.get_settings().generator_temperature)


def is_configured() -> bool:
    return status() is None


def reset_llms() -> None:
    """Drop cached clients and server probes (e.g. after changing settings)."""
    with _lock:
        _instances.clear()
        _probe_cache.clear()


@contextmanager
def override_llms(llm: Any) -> Iterator[Any]:
    """Route every ``get_*llm()`` call to ``llm`` inside the ``with`` block."""
    global _override
    previous, _override = _override, llm
    try:
        yield llm
    finally:
        _override = previous


_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)


def response_text(response: Any) -> str:
    """Text of a chat-model response.

    Gemini may return a list of content blocks; local reasoning models
    (qwen3, deepseek-r1…) may prefix the answer with a ``<think>`` block.
    """
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return _THINK_RE.sub("", str(content or "")).strip()
