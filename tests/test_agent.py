import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from mlflow import MlflowClient
from openai import OpenAI
from openai.resources.chat.completions import Completions
from openai.types.chat import ChatCompletionMessageParam
from streamlit.testing.v1 import AppTest

from hexrl_platform.agent import loop, tools
from hexrl_platform.agent.tools import (
    champion_version,
    compare_variants,
    learning_curves,
    list_versions,
    set_champion,
)

EXPERIMENT = "hex-navigation-dqn-smoke"
MODEL = "hex-navigation-smoke"
UI = Path(__file__).resolve().parents[1] / "src" / "hexrl_platform" / "agent" / "ui.py"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


@pytest.fixture(autouse=True)
def artifact_downloads(tmp_path, monkeypatch):
    # Скачивания из MLflow принадлежат тесту и удаляются вместе с tmp_path.
    make_directory = tools.tempfile.mkdtemp
    monkeypatch.setattr(
        tools,
        "tempfile",
        SimpleNamespace(mkdtemp=lambda **kwargs: make_directory(dir=tmp_path, **kwargs)),
    )


@pytest.fixture
def tracking_uri(tmp_path):
    return f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


@pytest.fixture
def client(tmp_path, tracking_uri):
    """MLflow на sqlite: два варианта по два seed, первые два запуска зарегистрированы."""
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment_id = client.create_experiment(EXPERIMENT, artifact_location=tmp_path.as_uri())
    client.create_registered_model(MODEL)
    scores = [("dqn-explore-0.1", 1, 0.7), ("dqn-explore-0.5", 1, 0.9),
              ("dqn-explore-0.1", 2, 0.8), ("dqn-explore-0.5", 2, 0.6)]  # fmt: skip
    for index, (variant, seed, success) in enumerate(scores):
        run = client.create_run(experiment_id, tags={"variant": variant})
        client.log_param(run.info.run_id, "seed", seed)
        client.log_metric(run.info.run_id, "test/success_rate", success)
        client.set_terminated(run.info.run_id)
        if index < 2:
            client.create_model_version(
                MODEL,
                f"{run.info.artifact_uri}/model",
                run_id=run.info.run_id,
                tags={"variant": variant, "seed": str(seed)},
            )
    client.set_registered_model_alias(MODEL, "champion", "1")
    run = client.create_run(experiment_id, tags={"variant": "comparison"}, start_time=1000)
    image = tmp_path / "learning_curves.png"
    image.write_bytes(PNG)
    client.log_artifact(run.info.run_id, str(image), artifact_path="comparison")
    client.set_terminated(run.info.run_id)
    return client


def test_compare_variants_averages_over_seeds(client):
    summary = compare_variants(client, EXPERIMENT)
    assert summary["dqn-explore-0.1"] == {"mean": 0.75, "min": 0.7, "max": 0.8, "seeds": 2}
    assert summary["dqn-explore-0.5"]["mean"] == 0.75


def test_list_versions_marks_the_champion(client):
    versions = list_versions(client, MODEL)
    assert [(v["version"], v["champion"]) for v in versions] == [("1", True), ("2", False)]
    assert versions[1]["test_success_rate"] == 0.9


def test_set_champion_moves_alias_to_a_better_version(client):
    result = set_champion(client, MODEL, "2")
    assert result["ok"] and result["previous"] == "1"
    assert champion_version(client, MODEL) == "2"


def test_set_champion_refuses_a_worse_version(client):
    set_champion(client, MODEL, "2")
    result = set_champion(client, MODEL, "1")
    assert not result["ok"] and "хуже" in result["reason"]
    assert champion_version(client, MODEL) == "2"


def fake_llm(monkeypatch, replies):
    """Подменяет ответы шлюза: каждый вызов create отдаёт следующий ответ из списка."""
    llm = OpenAI(api_key="test", base_url="http://localhost:1")
    seen = []

    def create(**kwargs):
        seen.append(list(kwargs["messages"]))
        return SimpleNamespace(choices=[SimpleNamespace(message=replies.pop(0))])

    monkeypatch.setattr(llm.chat.completions, "create", create)
    return llm, seen


def tool_call(name, arguments):
    return SimpleNamespace(
        content=None,
        tool_calls=[
            SimpleNamespace(
                id=f"call-{name}",
                type="function",
                function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
            )
        ],
    )


def answer(text):
    return SimpleNamespace(content=text, tool_calls=None)


def test_agent_calls_a_tool_and_answers_with_its_result(client, monkeypatch):
    llm, seen = fake_llm(
        monkeypatch,
        [tool_call("list_versions", {"model_name": MODEL}), answer("champion сейчас v1")],
    )
    question: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": "какая версия champion?"}
    ]

    assert loop.ask(llm, "test-model", client, question) == "champion сейчас v1"
    tool_message = seen[1][-1]
    assert tool_message["role"] == "tool"
    assert json.loads(tool_message["content"])[0]["champion"] is True


def test_agent_switches_champion_on_request(client, monkeypatch):
    llm, _ = fake_llm(
        monkeypatch,
        [tool_call("set_champion", {"model_name": MODEL, "version": "2"}), answer("готово")],
    )
    loop.ask(llm, "test-model", client, [{"role": "user", "content": "поставь v2"}])
    assert champion_version(client, MODEL) == "2"


def test_tool_error_goes_back_to_the_model(client, monkeypatch):
    llm, seen = fake_llm(
        monkeypatch,
        [tool_call("list_versions", {"model_name": "no-such-model"}), answer("такой модели нет")],
    )
    loop.ask(llm, "test-model", client, [{"role": "user", "content": "версии?"}])
    assert seen[1][-1]["content"].startswith("Ошибка:")


def test_agent_stops_after_max_steps(client, monkeypatch):
    replies = [tool_call("list_experiments", {}) for _ in range(loop.MAX_STEPS)]
    llm, _ = fake_llm(monkeypatch, replies)
    result = loop.ask(llm, "test-model", client, [{"role": "user", "content": "?"}])
    assert "не уложился" in result


def test_learning_curves_downloads_latest_finished_comparison(client, tmp_path):
    experiment_id = client.get_experiment_by_name(EXPERIMENT).experiment_id
    latest = client.create_run(experiment_id, tags={"variant": "comparison"}, start_time=2000)
    image = tmp_path / "learning_curves.png"
    image.write_bytes(PNG + b"latest")
    client.log_artifact(latest.info.run_id, str(image), artifact_path="comparison")
    client.set_terminated(latest.info.run_id)
    client.create_run(experiment_id, tags={"variant": "comparison"}, start_time=3000)
    failed = client.create_run(experiment_id, tags={"variant": "comparison"}, start_time=4000)
    client.set_terminated(failed.info.run_id, status="FAILED")

    result = learning_curves(client, EXPERIMENT)

    assert Path(result["image"]).read_bytes() == PNG + b"latest"
    assert Path(result["image"]) != image


def test_agent_sends_image_after_all_tool_responses(client, monkeypatch):
    calls = tool_call("learning_curves", {"experiment": EXPERIMENT})
    calls.tool_calls.extend(tool_call("compare_variants", {"experiment": EXPERIMENT}).tool_calls)
    llm, seen = fake_llm(monkeypatch, [calls, answer("на графике видно плато")])

    result = loop.ask(llm, "test-model", client, [{"role": "user", "content": "как шло обучение?"}])

    assert result == "на графике видно плато"
    assert [m["role"] for m in seen[1]] == ["user", "assistant", "tool", "tool", "user"]
    assert [m["tool_call_id"] for m in seen[1][2:4]] == [c.id for c in calls.tool_calls]
    assert "image" in json.loads(seen[1][2]["content"])
    assert "base64" not in seen[1][2]["content"]
    text, image = seen[1][-1]["content"]
    assert EXPERIMENT in text["text"] and calls.tool_calls[0].id in text["text"]
    assert image["type"] == "image_url"
    url = image["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == PNG


def test_agent_keeps_multiple_images_after_tool_responses(client, monkeypatch):
    calls = tool_call("learning_curves", {"experiment": EXPERIMENT})
    second = tool_call("learning_curves", {"experiment": EXPERIMENT}).tool_calls[0]
    second.id = "call-second-image"
    calls.tool_calls.append(second)
    llm, seen = fake_llm(monkeypatch, [calls, answer("два графика")])

    loop.ask(llm, "test-model", client, [{"role": "user", "content": "графики?"}])

    assert [m["role"] for m in seen[1]] == ["user", "assistant", "tool", "tool", "user", "user"]
    for call, image in zip(calls.tool_calls, seen[1][-2:], strict=True):
        assert call.id in image["content"][0]["text"]


@pytest.mark.parametrize("missing", ["experiment", "comparison", "artifact"])
def test_missing_learning_curves_returns_error_without_image(client, monkeypatch, missing):
    name = "no-curves"
    if missing != "experiment":
        experiment_id = client.create_experiment(name)
        if missing == "artifact":
            run = client.create_run(experiment_id, tags={"variant": "comparison"})
            client.set_terminated(run.info.run_id)
    llm, seen = fake_llm(
        monkeypatch, [tool_call("learning_curves", {"experiment": name}), answer("графика нет")]
    )

    assert loop.ask(llm, "test-model", client, []) == "графика нет"
    assert [m["role"] for m in seen[1]] == ["assistant", "tool"]
    assert seen[1][-1]["content"].startswith("Ошибка:")


@pytest.mark.parametrize("failure", ["download", "read"])
def test_image_io_error_goes_back_to_model(client, tmp_path, monkeypatch, failure):
    def download(*args, **kwargs):
        if failure == "download":
            raise OSError("скачивание прервано")
        return str(tmp_path / "missing.png")

    monkeypatch.setattr(client, "download_artifacts", download)
    llm, seen = fake_llm(
        monkeypatch,
        [tool_call("learning_curves", {"experiment": EXPERIMENT}), answer("график недоступен")],
    )

    assert loop.ask(llm, "test-model", client, []) == "график недоступен"
    assert seen[1][-1]["role"] == "tool"
    assert seen[1][-1]["content"].startswith("Ошибка:")


def test_ui_shows_the_tool_call_and_the_answer(client, tracking_uri, monkeypatch):
    replies = [tool_call("list_versions", {"model_name": MODEL}), answer("champion сейчас v1")]
    monkeypatch.setattr(
        Completions,
        "create",
        lambda self, **kwargs: SimpleNamespace(choices=[SimpleNamespace(message=replies.pop(0))]),
    )
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)

    app = AppTest.from_file(str(UI), default_timeout=30).run()
    app.chat_input[0].set_value("какая версия champion?").run()

    assert not app.exception
    assert "вызывает list_versions" in app.caption[1].value
    assert app.chat_message[-1].markdown[0].value == "champion сейчас v1"


def test_ui_displays_learning_curves_after_rerun(client, tracking_uri, monkeypatch):
    replies = [
        tool_call("learning_curves", {"experiment": EXPERIMENT}),
        answer("на графике видно плато"),
    ]
    monkeypatch.setattr(
        Completions,
        "create",
        lambda self, **kwargs: SimpleNamespace(choices=[SimpleNamespace(message=replies.pop(0))]),
    )
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    app = AppTest.from_file(str(UI), default_timeout=30).run()
    app.chat_input[0].set_value("как шло обучение?").run()

    for _ in range(2):
        assert not app.exception
        assert len(app.image) == 1
        assert app.image[0].captions == ["график, который смотрит агент"]
        assert app.chat_message[-1].markdown[0].value == "на графике видно плато"
        app.run()
