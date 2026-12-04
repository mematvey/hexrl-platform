import os

import httpx2
import pytest
from pydantic import ValidationError

from hexrl_platform.agent import client as client_module
from hexrl_platform.agent.config import AgentSettings


def test_llm_client_uses_the_configured_local_address(monkeypatch):
    settings = AgentSettings(
        _env_file=None,
        llm_api_key="test",
        llm_base_url="https://llm.example.invalid/v1",
        llm_local_address="192.168.1.100",
    )
    addresses = []

    def handle(request):
        assert request.url.host == "llm.example.invalid"
        assert request.url.path == "/v1/models"
        return httpx2.Response(200, json={"object": "list", "data": []})

    def transport(*, local_address):
        addresses.append(local_address)
        return httpx2.MockTransport(handle)

    monkeypatch.setattr(client_module, "HTTPTransport", transport)
    environment = dict(os.environ)
    with client_module.create_llm(settings) as llm:
        assert llm.models.list().data == []

    assert addresses == ["192.168.1.100"]
    assert dict(os.environ) == environment


def test_llm_client_keeps_default_networking_without_local_address(monkeypatch):
    settings = AgentSettings(_env_file=None, llm_api_key="test", llm_local_address=None)

    def unexpected_transport(**kwargs):
        pytest.fail("default connection must not bind to a local interface")

    monkeypatch.setattr(client_module, "HTTPTransport", unexpected_transport)
    with client_module.create_llm(settings) as llm:
        assert str(llm.base_url) == settings.llm_base_url + "/"


def test_local_address_must_be_an_ip():
    with pytest.raises(ValidationError, match="llm_local_address"):
        AgentSettings(_env_file=None, llm_api_key="test", llm_local_address="Wi-Fi")
