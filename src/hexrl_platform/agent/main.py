import sys

from mlflow import MlflowClient
from openai.types.chat import ChatCompletionMessageParam

from hexrl_platform.agent.client import create_llm
from hexrl_platform.agent.config import AgentSettings
from hexrl_platform.agent.loop import SYSTEM_PROMPT, ask


def main() -> None:
    settings = AgentSettings()
    llm = create_llm(settings)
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
