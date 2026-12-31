"""Unit tests for OllamaClient (mocked HTTP) and LLMRouter failover + privacy guard."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from spidy.core.config import ConfigManager, PrivacyConfig
from spidy.core.event_bus import EventBus
from spidy.core.events import LLMResponseEvent
from spidy.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse
from spidy.llm.ollama_client import OllamaClient
from spidy.llm.router import LLMRouter


class _MockHTTPResponse:
    def __init__(self, payload: dict[str, Any] | str, status: int = 200) -> None:
        self._body = payload if isinstance(payload, str) else json.dumps(payload)
        self.status = status

    def read(self) -> bytes:
        return self._body.encode("utf-8")

    def __enter__(self) -> _MockHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


async def test_ollama_client_chat_success_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_req: dict[str, Any] = {}

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _MockHTTPResponse:
        captured_req["url"] = req.full_url
        captured_req["body"] = json.loads(req.data.decode("utf-8"))
        return _MockHTTPResponse(
            {
                "model": "llama3.2:3b",
                "message": {"role": "assistant", "content": "Hello from mocked Ollama!"},
                "done": True,
            }
        )

    monkeypatch.setattr("spidy.llm.ollama_client.urllib.request.urlopen", _fake_urlopen)

    client = OllamaClient()
    resp = await client.chat([LLMMessage(role="user", content="Hi")])

    assert captured_req["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured_req["body"]["model"] == "llama3.2:3b"
    assert captured_req["body"]["stream"] is False
    assert captured_req["body"]["options"]["num_ctx"] == 2048
    assert captured_req["body"]["options"]["num_gpu"] == 0
    assert resp.content == "Hello from mocked Ollama!"
    assert resp.provider == "ollama"
    assert resp.model == "llama3.2:3b"


async def test_ollama_client_graceful_error_when_not_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_url_error(req: Any, timeout: float = 30.0) -> None:
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("spidy.llm.ollama_client.urllib.request.urlopen", _raise_url_error)

    client = OllamaClient()
    with pytest.raises(LLMProviderError, match="Is Ollama running"):
        await client.chat([LLMMessage(role="user", content="Hi")])

    assert await client.health_check() is False


async def test_ollama_client_invalid_json_raises_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "spidy.llm.ollama_client.urllib.request.urlopen",
        lambda req, timeout=30.0: _MockHTTPResponse("not-json"),
    )

    client = OllamaClient()
    with pytest.raises(LLMProviderError, match="invalid JSON"):
        await client.chat([LLMMessage(role="user", content="Hi")])


def test_config_reads_ollama_env_vars(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OLLAMA_BASE_URL=http://127.0.0.1:11435\nOLLAMA_MODEL=mistral:7b\n",
        encoding="utf-8",
    )
    mgr = ConfigManager(
        config_path=tmp_path / "missing.yaml",
        env_path=env_file,
        use_os_environ=False,
    )
    cfg = mgr.load()
    assert cfg.llm.ollama_base_url == "http://127.0.0.1:11435"
    assert cfg.llm.ollama_model == "mistral:7b"


class _StubProvider(LLMProvider):
    def __init__(self, name: str, *, is_local: bool, reply: str = "", fail: bool = False) -> None:
        self._name = name
        self._is_local = is_local
        self._reply = reply
        self._fail = fail
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_local(self) -> bool:
        return self._is_local

    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        model: str | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        self.calls += 1
        if self._fail:
            raise LLMProviderError(f"{self._name} down")
        return LLMResponse(content=self._reply, model="m1", provider=self._name)

    async def health_check(self) -> bool:
        return not self._fail


async def test_llm_router_defaults_to_ollama() -> None:
    router = LLMRouter()
    assert len(router.providers) == 1
    assert isinstance(router.providers[0], OllamaClient)


async def test_llm_router_blocks_cloud_failover_when_local_only() -> None:
    local_primary = _StubProvider("ollama", is_local=True, fail=True)
    cloud_backup = _StubProvider("openrouter", is_local=False, reply="cloud reply")

    router = LLMRouter(
        providers=[local_primary, cloud_backup],
        privacy_config=PrivacyConfig(local_only=True, allow_external_calls=False),
    )

    with pytest.raises(LLMProviderError, match="ollama down"):
        await router.chat([LLMMessage(role="user", content="hi")])

    assert local_primary.calls == 1
    assert cloud_backup.calls == 0  # blocked by local-first privacy


async def test_llm_router_failover_succeeds_when_external_allowed(event_bus: EventBus) -> None:
    events: list[LLMResponseEvent] = []
    event_bus.subscribe(LLMResponseEvent, lambda e: events.append(e))

    local_primary = _StubProvider("ollama", is_local=True, fail=True)
    cloud_backup = _StubProvider("openrouter", is_local=False, reply="cloud backup reply")

    router = LLMRouter(
        providers=[local_primary, cloud_backup],
        privacy_config=PrivacyConfig(local_only=False, allow_external_calls=True),
        event_bus=event_bus,
    )

    resp = await router.chat([LLMMessage(role="user", content="hi")], session_id="s-failover")
    assert resp.content == "cloud backup reply"
    assert resp.provider == "openrouter"
    assert len(events) == 1
    assert events[0].provider == "openrouter"
