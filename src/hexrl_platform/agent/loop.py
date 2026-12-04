import json

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from hexrl_platform.agent.tools import TOOLS, call_tool

# лимит шлюза 20 запросов в минуту: агент не должен крутиться бесконечно
MAX_STEPS = 8

SYSTEM_PROMPT = """Ты агент проекта hexrl-platform. Проект обучает DQN ходить по гексагональной
карте до цели. Запуски обучения лежат в MLflow, а воркер обслуживает версию модели
с alias champion из Model Registry.

Правила:
- отвечай по-русски и коротко;
- числа бери только из инструментов, не придумывай их;
- варианты сравнивай по среднему по seed, а не по одному лучшему запуску:
  champion выбран по test, поэтому его оценка завышена;
- перед тем как переставить champion, посмотри версии и объясни выбор;
- после смены champion напомни, что воркер подхватит модель только после перезапуска.

Модель по умолчанию: {model_name}."""


def run_tool(client: MlflowClient, name: str, raw_arguments: str) -> str:
    try:
        arguments = json.loads(raw_arguments or "{}")
        result = call_tool(client, name, arguments)
    except (MlflowException, ValueError, TypeError) as error:
        # ошибку отдаём модели, а не роняем агента: она может исправить аргументы
        return f"Ошибка: {error}"
    return json.dumps(result, ensure_ascii=False, default=str)


def ask(
    llm: OpenAI,
    model: str,
    client: MlflowClient,
    messages: list[ChatCompletionMessageParam],
) -> str:
    """Цикл агента: модель просит инструмент, мы его выполняем и возвращаем ей результат."""
    for _ in range(MAX_STEPS):
        response = llm.chat.completions.create(model=model, messages=messages, tools=TOOLS)
        message = response.choices[0].message
        if not message.tool_calls:
            answer = message.content or ""
            messages.append({"role": "assistant", "content": answer})
            return answer

        calls = [call for call in message.tool_calls if call.type == "function"]
        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in calls
                ],
            }
        )
        for call in calls:
            print(f"  -> {call.function.name}({call.function.arguments})")
            result = run_tool(client, call.function.name, call.function.arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return f"Агент не уложился в {MAX_STEPS} шагов, попробуй переформулировать вопрос"
