import json
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import httpx
import httpx2
import pytest
from cohere import ClientV2
from openai import OpenAI
from pydantic import BaseModel, ConfigDict

from web_research_agent.config import ProviderCredentials, ProviderSettings
from web_research_agent.schemas import ExecutionBudget, ModelBudget
from web_research_agent.tools.providers import (
    ErrorKind,
    ExecutionController,
    ModelCall,
    ModelProvider,
    Provider,
    ProviderError,
)

Sdk = Literal["openai", "cohere"]
SECRET = "synthetic-phase3b-key"


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str


def body(sdk: Sdk, text: str = '{"answer":"synthetic"}', *, usage: bool = True) -> dict:
    if sdk == "openai":
        return {
            "id": "resp_synthetic",
            "object": "response",
            "created_at": 1,
            "model": "synthetic-model",
            "status": "completed",
            "output": [
                {
                    "id": "msg_synthetic",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": text, "annotations": []}
                    ],
                }
            ],
            "usage": {
                "input_tokens": 29,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 19,
                "output_tokens_details": {"reasoning_tokens": 8},
                "total_tokens": 48,
            }
            if usage
            else None,
        }
    return {
        "id": "synthetic-chat",
        "finish_reason": "COMPLETE",
        "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
        "usage": {
            "tokens": {"input_tokens": 27.0, "output_tokens": 18.0},
            "billed_units": {"input_tokens": 5, "output_tokens": 2},
        }
        if usage
        else ({"billed_units": {"input_tokens": 5, "output_tokens": 2}}),
    }


def adapter(
    sdk: Sdk, handler: Callable[[dict, float], tuple[int, dict, dict[str, str]]]
) -> ModelProvider:
    if sdk == "openai":
        from web_research_agent.tools.openai_provider import OpenAIProvider

        def send(request: httpx2.Request) -> httpx2.Response:
            assert request.url.path == "/v1/responses"
            status, data, headers = handler(
                json.loads(request.content), request.extensions["timeout"]["read"]
            )
            return httpx2.Response(status, json=data, headers=headers)

        client = OpenAI(
            api_key=SECRET,
            base_url="https://mock-openai.example/v1",
            max_retries=4,
            http_client=httpx2.Client(transport=httpx2.MockTransport(send)),
        )
        return OpenAIProvider(client, model="synthetic-model")

    from web_research_agent.tools.cohere_provider import CohereProvider

    def send_cohere(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/chat"
        status, data, headers = handler(
            json.loads(request.content), request.extensions["timeout"]["read"]
        )
        return httpx.Response(status, json=data, headers=headers)

    sdk_client = ClientV2(
        api_key=SECRET,
        base_url="https://mock-cohere.example",
        max_retries=4,
        httpx_client=httpx.Client(transport=httpx.MockTransport(send_cohere)),
    )
    return CohereProvider(sdk_client, model="synthetic-model")


@pytest.mark.parametrize("sdk", ["openai", "cohere"])
def test_structured_response_and_sdk_request_are_normalized(sdk: Sdk) -> None:
    def handle(payload: dict, timeout: float) -> tuple[int, dict, dict[str, str]]:
        assert payload["model"] == "synthetic-model"
        assert 0 < timeout <= 7
        if sdk == "openai":
            assert payload["store"] is False
            assert payload["max_output_tokens"] == 1024
            fmt = payload["text"]["format"]
            assert fmt["type"] == "json_schema" and fmt["strict"] is True
            assert fmt["schema"]["additionalProperties"] is False
        else:
            assert payload["max_tokens"] == 1024
            fmt = payload["response_format"]
            assert fmt["type"] == "json_object"
            assert "answer" in fmt["json_schema"]["properties"]
            assert "JSON" in payload["messages"][0]["content"]
        return 200, body(sdk), {}

    controller = ExecutionController(
        ExecutionBudget(), ProviderSettings(model_timeout_seconds=7)
    )
    reply = controller.complete(
        Provider(sdk),
        adapter(sdk, handle),
        ModelCall(
            prompt="synthetic request", estimated_input_tokens=45, output_type=Answer
        ),
    )
    assert reply.structured == Answer(answer="synthetic")
    assert "synthetic" not in reply.model_dump_json()
    usage = controller.usage.openai if sdk == "openai" else controller.usage.cohere
    expected = (29, 19, 8) if sdk == "openai" else (27, 18, None)
    assert (usage.input_tokens, usage.output_tokens, usage.reasoning_tokens) == expected


@pytest.mark.parametrize("sdk", ["openai", "cohere"])
def test_missing_usage_keeps_reservation(sdk: Sdk) -> None:
    controller = ExecutionController(ExecutionBudget(), ProviderSettings())
    controller.complete(
        Provider(sdk),
        adapter(sdk, lambda *_: (200, body(sdk, usage=False), {})),
        ModelCall(prompt="synthetic", estimated_input_tokens=31),
    )
    usage = controller.usage.openai if sdk == "openai" else controller.usage.cohere
    assert (usage.input_tokens, usage.output_tokens) == (31, 1024)
    assert usage.usage_estimated and usage.missing_usage


@pytest.mark.parametrize("sdk", ["openai", "cohere"])
def test_malformed_structured_response_preserves_usage_without_retry(sdk: Sdk) -> None:
    calls = 0

    def handle(payload: dict, timeout: float) -> tuple[int, dict, dict[str, str]]:
        nonlocal calls
        calls += 1
        return 200, body(sdk, '{"answer":123,"private":"synthetic-private-value"}'), {}

    controller = ExecutionController(ExecutionBudget(), ProviderSettings())
    with pytest.raises(ProviderError) as captured:
        controller.complete(
            Provider(sdk),
            adapter(sdk, handle),
            ModelCall(
                prompt="synthetic", estimated_input_tokens=45, output_type=Answer
            ),
        )
    assert captured.value.kind is ErrorKind.INVALID_RESPONSE
    assert "synthetic-private-value" not in "".join(
        traceback.format_exception(captured.value)
    )
    assert calls == 1
    usage = controller.usage.openai if sdk == "openai" else controller.usage.cohere
    assert usage.input_tokens == (29 if sdk == "openai" else 27)


@pytest.mark.parametrize("sdk", ["openai", "cohere"])
@pytest.mark.parametrize(
    ("status", "kind", "attempts"),
    [
        (401, ErrorKind.AUTHENTICATION, 1),
        (429, ErrorKind.RATE_LIMIT, 2),
        (503, ErrorKind.TRANSIENT, 2),
    ],
)
def test_sdk_retry_is_disabled_and_controller_maps_errors(
    sdk: Sdk, status: int, kind: ErrorKind, attempts: int
) -> None:
    calls = 0
    delays: list[float] = []

    def handle(payload: dict, timeout: float) -> tuple[int, dict, dict[str, str]]:
        nonlocal calls
        calls += 1
        return (
            status,
            {"message": SECRET, "error": {"message": SECRET}},
            {"Retry-After": "1.25"},
        )

    controller = ExecutionController(
        ExecutionBudget(
            max_retries=1,
            openai=ModelBudget(
                max_calls=2,
                input_tokens=6000,
                output_tokens=2048,
                max_output_per_call=1024,
            ),
        ),
        ProviderSettings(),
        wait=delays.append,
    )
    with pytest.raises(ProviderError) as captured:
        controller.complete(
            Provider(sdk),
            adapter(sdk, handle),
            ModelCall(prompt="synthetic", estimated_input_tokens=20),
        )
    assert captured.value.kind is kind
    assert SECRET not in "".join(traceback.format_exception(captured.value))
    assert calls == attempts
    assert delays == ([] if status == 401 else [1.25])


@pytest.mark.parametrize("sdk", ["openai", "cohere"])
def test_sdk_timeout_is_typed(sdk: Sdk) -> None:
    def handle(payload: dict, timeout: float) -> tuple[int, dict, dict[str, str]]:
        assert 0 < timeout <= 3
        if sdk == "openai":
            raise httpx2.ReadTimeout(SECRET)
        raise httpx.ReadTimeout(SECRET)

    controller = ExecutionController(
        ExecutionBudget(max_retries=0),
        ProviderSettings(model_timeout_seconds=3),
    )
    with pytest.raises(ProviderError) as captured:
        controller.complete(
            Provider(sdk),
            adapter(sdk, handle),
            ModelCall(prompt="synthetic", estimated_input_tokens=20),
        )
    assert captured.value.kind is ErrorKind.TIMEOUT
    assert SECRET not in "".join(traceback.format_exception(captured.value))


@pytest.mark.parametrize("sdk", ["openai", "cohere"])
def test_token_budget_blocks_attempts_and_withholds_overrun(sdk: Sdk) -> None:
    calls = 0

    def handle(payload: dict, timeout: float) -> tuple[int, dict, dict[str, str]]:
        nonlocal calls
        calls += 1
        return 200, body(sdk), {}

    limits = ModelBudget(
        max_calls=2, input_tokens=25, output_tokens=15, max_output_per_call=10
    )
    controller = ExecutionController(
        ExecutionBudget(openai=limits, cohere=limits), ProviderSettings()
    )
    model = adapter(sdk, handle)
    for estimate, called in ((30, 0), (10, 1), (10, 1)):
        with pytest.raises(ProviderError) as captured:
            controller.complete(
                Provider(sdk),
                model,
                ModelCall(prompt="synthetic", estimated_input_tokens=estimate),
            )
        assert captured.value.kind is ErrorKind.BUDGET
        assert calls == called


def test_live_factories_require_explicit_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from web_research_agent.tools.cohere_provider import CohereProvider
    from web_research_agent.tools.openai_provider import OpenAIProvider

    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setenv("COHERE_API_KEY", SECRET)
    empty = ProviderCredentials(openai_api_key=None, cohere_api_key=None)
    settings = ProviderSettings(
        openai_model="configured-openai", cohere_model="configured-cohere"
    )
    for factory in (OpenAIProvider, CohereProvider):
        with pytest.raises(ProviderError) as captured:
            factory.from_settings(settings, empty)
        assert captured.value.kind is ErrorKind.AUTHENTICATION
        assert SECRET not in str(captured.value)
    assert empty.model_dump() == {}


@pytest.mark.parametrize("sdk", ["openai", "cohere"])
def test_direct_adapter_failure_does_not_retain_raw_sdk_exception(sdk: Sdk) -> None:
    model = adapter(
        sdk, lambda *_: (401, {"error": {"message": SECRET}, "message": SECRET}, {})
    )
    with pytest.raises(ProviderError) as captured:
        model.complete(
            ModelCall(prompt="synthetic", estimated_input_tokens=20),
            timeout_seconds=2,
            max_output_tokens=20,
        )
    assert captured.value.kind is ErrorKind.AUTHENTICATION
    assert captured.value.__context__ is None


def test_controller_rejects_mismatched_adapter_without_using_provider_attempt() -> None:
    def unexpected(*args: object) -> tuple[int, dict, dict[str, str]]:
        pytest.fail("A mismatched adapter cannot make an SDK call")

    controller = ExecutionController(ExecutionBudget(), ProviderSettings())
    with pytest.raises(ProviderError) as captured:
        controller.complete(
            Provider.COHERE,
            adapter("openai", unexpected),
            ModelCall(prompt="synthetic", estimated_input_tokens=20),
        )
    assert captured.value.kind is ErrorKind.INVALID_REQUEST
    assert controller.usage.cohere.attempts == controller.usage.openai.attempts == 0


def test_fixture_cli_never_constructs_live_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_phase2 import inputs, page, read_report, run

    def forbid_credentials(*args: object, **kwargs: object) -> None:
        pytest.fail("Fixture execution cannot load a live credential container")

    monkeypatch.setattr(ProviderCredentials, "__init__", forbid_credentials)
    paths = inputs(tmp_path, [page("alpha")])
    assert run(paths) == 0
    report = read_report(paths[3])
    assert (
        report.summary.usage.openai.attempts
        == report.summary.usage.cohere.attempts
        == 0
    )


@pytest.mark.parametrize("sdk", ["openai", "cohere"])
def test_incomplete_text_is_rejected_even_if_valid_json(sdk: Sdk) -> None:
    payload = body(sdk)
    if sdk == "openai":
        payload["status"] = "incomplete"
        payload["incomplete_details"] = {"reason": "max_output_tokens"}
    else:
        payload["finish_reason"] = "MAX_TOKENS"
    model = adapter(sdk, lambda *_: (200, payload, {}))
    with pytest.raises(ProviderError) as failure:
        model.complete(
            ModelCall(
                prompt="synthetic", estimated_input_tokens=20, output_type=Answer
            ),
            timeout_seconds=2,
            max_output_tokens=100,
        )
    assert failure.value.kind is ErrorKind.INVALID_RESPONSE
    assert failure.value.usage is not None


@pytest.mark.parametrize("sdk", ["openai", "cohere"])
def test_permanent_transport_configuration_error_is_not_retried(sdk: Sdk) -> None:
    calls = 0

    def handle(payload: dict, timeout: float) -> tuple[int, dict, dict[str, str]]:
        nonlocal calls
        calls += 1
        if sdk == "openai":
            raise httpx2.UnsupportedProtocol(SECRET)
        raise httpx.UnsupportedProtocol(SECRET)

    controller = ExecutionController(
        ExecutionBudget(max_retries=1), ProviderSettings(), wait=lambda _: None
    )
    with pytest.raises(ProviderError) as failure:
        controller.complete(
            Provider(sdk),
            adapter(sdk, handle),
            ModelCall(prompt="synthetic", estimated_input_tokens=10),
        )
    assert failure.value.kind is ErrorKind.INVALID_REQUEST
    assert calls == 1
