"""Чат с агентом в браузере: uv run streamlit run src/hexrl_platform/agent/ui.py"""

import json
from collections.abc import Mapping
from typing import Any

import streamlit as st
from mlflow import MlflowClient
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from hexrl_platform.agent.config import AgentSettings
from hexrl_platform.agent.loop import SYSTEM_PROMPT, ask


def show(message: Mapping[str, Any]) -> None:
    role = message["role"]
    if role == "user":
        st.chat_message("user").write(message["content"])
    elif role == "assistant" and message.get("tool_calls"):
        for call in message["tool_calls"]:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            st.chat_message("assistant").caption(f"вызывает {name}({arguments})")
    elif role == "assistant":
        st.chat_message("assistant").write(message["content"])
    elif role == "tool":
        with st.expander("результат инструмента"):
            try:
                st.json(json.loads(message["content"]))
            except ValueError:
                st.write(message["content"])


settings = AgentSettings()
llm = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key.get_secret_value())
client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

st.title("hexrl-agent")
st.caption(f"MLflow: {settings.mlflow_tracking_uri} · модель: {settings.model_name}")

# streamlit перезапускает скрипт на каждое действие, история живёт в session_state
system = SYSTEM_PROMPT.format(model_name=settings.model_name)
messages: list[ChatCompletionMessageParam] = st.session_state.setdefault(
    "messages", [{"role": "system", "content": system}]
)

for message in messages[1:]:
    show(message)

if question := st.chat_input("Например: какой вариант DQN лучше?"):
    messages.append({"role": "user", "content": question})
    with st.spinner("Агент думает..."):
        ask(llm, settings.llm_model, client, messages)
    st.rerun()
