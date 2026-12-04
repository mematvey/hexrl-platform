import tempfile
from statistics import mean
from typing import Any

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from openai.types.chat import ChatCompletionToolParam

ALIAS = "champion"
SUCCESS = "test/success_rate"
PATH_RATIO = "test/path_ratio"


def list_experiments(client: MlflowClient) -> list[str]:
    return [e.name for e in client.search_experiments() if e.name != "Default"]


def experiment_id(client: MlflowClient, experiment: str) -> str:
    found = client.get_experiment_by_name(experiment)
    if found is None:
        raise ValueError(f"эксперимента '{experiment}' нет")
    return found.experiment_id


def list_runs(client: MlflowClient, experiment: str) -> list[dict[str, Any]]:
    runs = client.search_runs(
        [experiment_id(client, experiment)], filter_string="attributes.status = 'FINISHED'"
    )
    return [
        {
            "run_id": run.info.run_id,
            "name": run.info.run_name,
            "variant": run.data.tags.get("variant"),
            "seed": run.data.params.get("seed"),
            "test_success_rate": run.data.metrics.get(SUCCESS),
            "test_path_ratio": run.data.metrics.get(PATH_RATIO),
        }
        for run in runs
    ]


def compare_variants(client: MlflowClient, experiment: str) -> dict[str, dict[str, Any]]:
    """Среднее, минимум и максимум test/success_rate по seed для каждого варианта."""
    groups: dict[str, list[float]] = {}
    for run in list_runs(client, experiment):
        if run["test_success_rate"] is not None:
            groups.setdefault(run["variant"], []).append(run["test_success_rate"])
    return {
        variant: {
            "mean": round(mean(values), 3),
            "min": round(min(values), 3),
            "max": round(max(values), 3),
            "seeds": len(values),
        }
        for variant, values in groups.items()
    }


def learning_curves(client: MlflowClient, experiment: str) -> dict[str, str]:
    runs = client.search_runs(
        [experiment_id(client, experiment)],
        filter_string="tags.variant = 'comparison' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError(f"в эксперименте '{experiment}' нет завершённого запуска comparison")
    path = client.download_artifacts(
        runs[0].info.run_id,
        "comparison/learning_curves.png",
        dst_path=tempfile.mkdtemp(prefix="hexrl-learning-curves-"),
    )
    return {"image": path}


def champion_version(client: MlflowClient, model_name: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(model_name, ALIAS).version)
    except MlflowException:
        return None


def version_score(client: MlflowClient, model_name: str, version: str) -> float:
    model_version = client.get_model_version(model_name, version)
    if model_version.run_id is None:
        raise ValueError(f"у версии {version} нет run, не с чем сравнивать")
    metrics = client.get_run(model_version.run_id).data.metrics
    if SUCCESS not in metrics:
        raise ValueError(f"у версии {version} нет метрики {SUCCESS}")
    return metrics[SUCCESS]


def list_versions(client: MlflowClient, model_name: str) -> list[dict[str, Any]]:
    champion = champion_version(client, model_name)
    versions = client.search_model_versions(f"name = '{model_name}'")
    if not versions:
        raise ValueError(f"модели '{model_name}' нет в Registry")
    return [
        {
            "version": str(v.version),
            "champion": str(v.version) == champion,
            "variant": v.tags.get("variant"),
            "seed": v.tags.get("seed"),
            "test_success_rate": version_score(client, model_name, str(v.version)),
            "run_id": v.run_id,
        }
        for v in sorted(versions, key=lambda v: int(v.version))
    ]


def set_champion(client: MlflowClient, model_name: str, version: str) -> dict[str, Any]:
    """Единственное действие агента. Проверка в коде, а не в промпте: модель её не обойдёт."""
    current = champion_version(client, model_name)
    new_score = version_score(client, model_name, version)
    if current is not None and current != version:
        current_score = version_score(client, model_name, current)
        if new_score < current_score:
            return {
                "ok": False,
                "reason": f"v{version} хуже текущей v{current}: "
                f"{new_score:.2f} < {current_score:.2f} по {SUCCESS}",
            }
    client.set_registered_model_alias(model_name, ALIAS, version)
    return {
        "ok": True,
        "champion": version,
        "previous": current,
        "next_step": "воркер подхватит модель после docker compose restart worker",
    }


HANDLERS = {
    "list_experiments": list_experiments,
    "list_runs": list_runs,
    "compare_variants": compare_variants,
    "learning_curves": learning_curves,
    "list_versions": list_versions,
    "set_champion": set_champion,
}


def _tool(name: str, description: str, **params: str) -> ChatCompletionToolParam:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    param: {"type": "string", "description": text} for param, text in params.items()
                },
                "required": list(params),
            },
        },
    }


TOOLS = [
    _tool("list_experiments", "Список экспериментов в MLflow"),
    _tool(
        "list_runs",
        "Завершённые запуски эксперимента: вариант, seed и test-метрики",
        experiment="имя эксперимента",
    ),
    _tool(
        "compare_variants",
        "Сравнить варианты эксперимента по test/success_rate: среднее, минимум, максимум по seed",
        experiment="имя эксперимента",
    ),
    _tool(
        "learning_curves",
        "Посмотреть график обучения из последнего завершённого comparison: прогресс и плато",
        experiment="имя эксперимента",
    ),
    _tool(
        "list_versions",
        "Версии модели в Model Registry, какая из них champion и её test/success_rate",
        model_name="имя модели в Registry",
    ),
    _tool(
        "set_champion",
        "Переставить alias champion на версию. Откажет, если версия хуже текущей по test",
        model_name="имя модели в Registry",
        version="номер версии, например '2'",
    ),
]


def call_tool(client: MlflowClient, name: str, arguments: dict[str, Any]) -> object:
    if name not in HANDLERS:
        raise ValueError(f"инструмента '{name}' нет")
    return HANDLERS[name](client, **arguments)
