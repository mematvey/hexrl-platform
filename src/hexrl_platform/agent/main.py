import sys

from mlflow import MlflowClient
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from hexrl_platform.agent.config import AgentSettings
from hexrl_platform.agent.loop import SYSTEM_PROMPT, ask


def main() -> None:
    settings = AgentSettings()
    llm = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key.get_secret_value())
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(model_name=settings.model_name)}
    ]

    # hexrl-agent "вопрос" - один ответ и выход
    if len(sys.argv) > 1:
        messages.append({"role": "user", "content": " ".join(sys.argv[1:])})
        print(ask(llm, settings.llm_model, client, messages))
        return

    # без аргументов - диалог, история сообщений сохраняется между вопросами
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if question:
            messages.append({"role": "user", "content": question})
            print(ask(llm, settings.llm_model, client, messages))
