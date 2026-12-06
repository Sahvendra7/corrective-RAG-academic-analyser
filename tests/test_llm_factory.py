"""Local-LLM provider selection and server probing (no real server needed)."""

from __future__ import annotations

import pytest
import requests

from src.config import get_settings
from src.pipeline import llm_factory
from src.pipeline.llm_factory import LLMNotConfiguredError


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


@pytest.fixture
def fake_server(settings_env, monkeypatch):
    """Answer the probe's GET with whatever ``calls['payload']`` holds."""
    calls: dict = {"urls": [], "payload": {"models": []}}

    def fake_get(url, timeout, headers=None):
        calls["urls"].append(url)
        if isinstance(calls["payload"], Exception):
            raise calls["payload"]
        return _Resp(calls["payload"])

    monkeypatch.setattr(requests, "get", fake_get)
    settings_env.delenv("CRAG_LLM_BASE_URL")
    get_settings.cache_clear()
    llm_factory.reset_llms()
    return calls


def test_default_provider_is_local_ollama(settings_env):
    settings_env.delenv("CRAG_LLM_PROVIDER")
    settings_env.delenv("CRAG_LLM_BASE_URL")
    settings_env.delenv("CRAG_LLM_MODEL", raising=False)
    get_settings.cache_clear()
    assert get_settings().llm_provider == "ollama"
    assert get_settings().llm_model == "qwen3.5:9b"
    assert llm_factory.base_url() == "http://localhost:11434"


def test_unreachable_server_is_reported(settings_env):
    problem = llm_factory.status()
    assert problem and "not reachable" in problem
    assert not llm_factory.is_configured()
    with pytest.raises(LLMNotConfiguredError):
        llm_factory.get_llm()


def test_ollama_model_must_be_pulled(fake_server, settings_env):
    settings_env.setenv("CRAG_LLM_MODEL", "llama3.1")
    get_settings.cache_clear()
    fake_server["payload"] = {"models": [{"name": "qwen3.5:9b"}]}
    assert "ollama pull llama3.1" in llm_factory.status()

    llm_factory.reset_llms()
    fake_server["payload"] = {"models": [{"name": "llama3.1:latest"}]}
    assert llm_factory.status() is None
    assert fake_server["urls"][-1] == "http://localhost:11434/api/tags"


def test_ollama_client_is_built(fake_server, settings_env):
    pytest.importorskip("langchain_ollama")
    fake_server["payload"] = {"models": [{"name": get_settings().llm_model}]}
    llm = llm_factory.get_llm()
    assert type(llm).__name__ == "ChatOllama"
    assert llm.num_ctx == get_settings().llm_num_ctx
    assert llm.reasoning is False  # thinking off by default


def test_openai_compatible_server(fake_server, settings_env):
    pytest.importorskip("langchain_openai")
    settings_env.setenv("CRAG_LLM_PROVIDER", "openai")
    settings_env.setenv("CRAG_LLM_BASE_URL", "http://localhost:8080/v1/")
    settings_env.setenv("CRAG_LLM_MODEL", "local-model")
    get_settings.cache_clear()
    fake_server["payload"] = {"data": [{"id": "local-model"}]}
    llm = llm_factory.get_llm()
    assert fake_server["urls"][-1] == "http://localhost:8080/v1/models"
    assert llm.model_name == "local-model"


def test_probe_is_cached(fake_server):
    fake_server["payload"] = requests.ConnectionError("refused")
    llm_factory.status()
    llm_factory.status()
    assert len(fake_server["urls"]) == 1


def test_gemini_needs_key(settings_env):
    settings_env.setenv("CRAG_LLM_PROVIDER", "gemini")
    get_settings.cache_clear()
    assert "GEMINI_API_KEY" in llm_factory.status()


def test_response_text_strips_reasoning():
    assert llm_factory.response_text("<think>hmm\nlet me see</think>\nThe answer [1].") == "The answer [1]."
    assert llm_factory.response_text("<think>never closed") == ""
    assert llm_factory.response_text([{"text": "a"}, {"text": "b"}]) == "ab"


def test_deadline_transport_ends_a_slow_stream():
    """A server that keeps trickling tokens must not outlive the deadline (the read timeout never fires)."""
    import time

    import httpx

    def trickle():
        for _ in range(50):
            time.sleep(0.05)
            yield b'{"message": {"content": "x"}}\n'

    inner = httpx.MockTransport(lambda req: httpx.Response(200, content=trickle()))
    client = httpx.Client(transport=llm_factory.DeadlineTransport(0.3, inner=inner))
    started = time.monotonic()
    with pytest.raises(httpx.ReadTimeout), client.stream("POST", "http://llm/api/chat") as resp:
        for _ in resp.iter_bytes():
            pass
    assert time.monotonic() - started < 1.0


def test_deadline_transport_passes_a_fast_response():
    import httpx

    inner = httpx.MockTransport(lambda req: httpx.Response(200, content=b"ok"))
    client = httpx.Client(transport=llm_factory.DeadlineTransport(5.0, inner=inner))
    assert client.post("http://llm/api/chat").content == b"ok"
