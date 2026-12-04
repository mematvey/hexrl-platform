from httpx2 import HTTPTransport
from openai import DefaultHttpxClient, OpenAI

from hexrl_platform.agent.config import AgentSettings


def create_llm(settings: AgentSettings) -> OpenAI:
    http_client = None
    if settings.llm_local_address is not None:
        # Привязка только LLM-соединений: системные маршруты и VPN не меняются.
        http_client = DefaultHttpxClient(
            transport=HTTPTransport(local_address=str(settings.llm_local_address))
        )
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        http_client=http_client,
    )
