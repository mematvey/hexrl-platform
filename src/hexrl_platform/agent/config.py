from __future__ import annotations

from pydantic import IPvAnyAddress, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    # protected_namespaces отключён: поле model_name конфликтует с префиксом pydantic
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    llm_base_url: str = "https://ftii.llm.actcognitive.org/v1"
    llm_api_key: SecretStr
    llm_model: str = "bonsai2-27b"
    llm_local_address: IPvAnyAddress | None = None

    mlflow_tracking_uri: str = "http://127.0.0.1:5000"
    # та же модель, которую обслуживает воркер
    model_name: str = "hex-navigation-default"
