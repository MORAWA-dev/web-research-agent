import traceback
from pathlib import Path

import pytest

from web_research_agent.schemas import ExecutionBudget


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_settings_use_process_environment_and_ignore_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from web_research_agent.config import ProviderCredentials, ProviderSettings

    (tmp_path / ".env").write_text(
        "RESEARCH_RETRIEVAL_TIMEOUT_SECONDS=2\nCOHERE_API_KEY=fixture-file-value\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.setenv("RESEARCH_RETRIEVAL_TIMEOUT_SECONDS", "7")
    assert ProviderSettings().retrieval_timeout_seconds == 7
    assert ProviderCredentials().cohere_api_key is None
    forced_file = ProviderCredentials(_env_file=tmp_path / ".env")  # type: ignore[call-arg]
    assert forced_file.cohere_api_key is None
    monkeypatch.setenv("COHERE_API_KEY", "synthetic-environment-token")
    credentials = ProviderCredentials()
    assert credentials.cohere_api_key is not None
    assert "synthetic-environment-token" not in repr(credentials)
    assert credentials.model_dump() == {}


def test_transient_retries_use_backoff_and_shared_attempt_budget() -> None:
    from web_research_agent.config import ProviderSettings
    from web_research_agent.tools.providers import (
        ErrorKind,
        ExecutionController,
        Provider,
        ProviderError,
    )

    clock = Clock()
    controller = ExecutionController(
        ExecutionBudget(max_retrieval_attempts=2),
        ProviderSettings(retry_initial_seconds=0.25),
        clock=clock,
        wait=clock.sleep,
    )
    timeouts: list[float] = []

    def retrieve(timeout: float) -> str:
        timeouts.append(timeout)
        if len(timeouts) == 1:
            raise ProviderError(Provider.FIXTURE, ErrorKind.TRANSIENT)
        return "fixture"

    assert controller.retrieve(Provider.FIXTURE, retrieve) == "fixture"
    assert clock.sleeps == [0.25]
    assert controller.usage.fixture.attempts == 2
    assert controller.usage.fixture.retries == 1
    with pytest.raises(ProviderError) as failure:
        controller.retrieve(Provider.FIRECRAWL, retrieve)
    assert failure.value.kind is ErrorKind.BUDGET
    assert len(timeouts) == 2


def test_rate_limit_delay_cannot_consume_finalization_reserve() -> None:
    from web_research_agent.config import ProviderSettings
    from web_research_agent.tools.providers import (
        ErrorKind,
        ExecutionController,
        Provider,
        ProviderError,
    )

    clock = Clock()
    controller = ExecutionController(
        ExecutionBudget(runtime_seconds=40, finalization_seconds=30),
        ProviderSettings(retrieval_timeout_seconds=45),
        clock=clock,
        wait=clock.sleep,
    )

    def retrieve(timeout: float) -> None:
        assert timeout == 10
        raise ProviderError(
            Provider.FIRECRAWL, ErrorKind.RATE_LIMIT, retry_after_seconds=12
        )

    with pytest.raises(ProviderError) as failure:
        controller.retrieve(Provider.FIRECRAWL, retrieve)
    assert failure.value.kind is ErrorKind.DEADLINE
    assert clock.sleeps == []
    assert controller.usage.firecrawl.attempts == 1


def test_late_provider_response_cannot_escape_timeout() -> None:
    from web_research_agent.config import ProviderSettings
    from web_research_agent.tools.providers import (
        ErrorKind,
        ExecutionController,
        Provider,
        ProviderError,
    )

    clock = Clock()
    controller = ExecutionController(
        ExecutionBudget(max_retries=0),
        ProviderSettings(retrieval_timeout_seconds=3),
        clock=clock,
        wait=clock.sleep,
    )

    def retrieve(timeout: float) -> str:
        clock.now += timeout + 1
        return "late"

    with pytest.raises(ProviderError) as failure:
        controller.retrieve(Provider.FIRECRAWL, retrieve)
    assert failure.value.kind is ErrorKind.TIMEOUT
    assert controller.usage.firecrawl.latency_seconds == 4


def test_authentication_error_is_not_retried_and_raw_error_is_redacted() -> None:
    from web_research_agent.config import ProviderSettings
    from web_research_agent.tools.providers import (
        ErrorKind,
        ExecutionController,
        Provider,
        ProviderError,
    )

    clock = Clock()
    controller = ExecutionController(
        ExecutionBudget(), ProviderSettings(), clock=clock, wait=clock.sleep
    )

    def retrieve(timeout: float) -> None:
        try:
            raise RuntimeError("synthetic-secret-in-sdk-error")
        except RuntimeError:
            raise ProviderError(Provider.FIRECRAWL, ErrorKind.AUTHENTICATION) from None

    with pytest.raises(ProviderError) as failure:
        controller.retrieve(Provider.FIRECRAWL, retrieve)
    assert failure.value.kind is ErrorKind.AUTHENTICATION
    assert "synthetic-secret-in-sdk-error" not in "".join(
        traceback.format_exception(failure.value)
    )
    assert controller.usage.firecrawl.attempts == 1
    assert clock.sleeps == []


def test_usage_reconciles_reserved_tokens_and_includes_reasoning_once() -> None:
    from web_research_agent.config import ProviderSettings
    from web_research_agent.schemas import ModelBudget
    from web_research_agent.tools.providers import (
        ErrorKind,
        ExecutionController,
        ModelCall,
        ModelReply,
        Provider,
        ProviderError,
        TokenUsage,
    )

    clock = Clock()
    budget = ModelBudget(
        max_calls=3, input_tokens=100, output_tokens=100, max_output_per_call=60
    )
    controller = ExecutionController(
        ExecutionBudget(cohere=budget, openai=budget),
        ProviderSettings(),
        clock=clock,
        wait=clock.sleep,
    )

    class Model:
        def complete(
            self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
        ) -> ModelReply:
            assert timeout_seconds > 0
            assert max_output_tokens == 60
            return ModelReply(
                text="fixture",
                usage=TokenUsage(
                    input_tokens=10,
                    output_tokens=20,
                    reasoning_tokens=8,
                    reasoning_in_output=call.prompt == "included",
                ),
            )

    model = Model()
    controller.complete(
        Provider.OPENAI, model, ModelCall(prompt="included", estimated_input_tokens=45)
    )
    controller.complete(
        Provider.OPENAI, model, ModelCall(prompt="separate", estimated_input_tokens=45)
    )
    usage = controller.usage.openai
    assert (
        usage.attempts,
        usage.input_tokens,
        usage.output_tokens,
        usage.reasoning_tokens,
    ) == (2, 20, 48, 16)
    assert usage.usage_estimated is False
    with pytest.raises(ProviderError) as failure:
        controller.complete(
            Provider.OPENAI,
            model,
            ModelCall(prompt="included", estimated_input_tokens=45),
        )
    assert failure.value.kind is ErrorKind.BUDGET
    assert controller.usage.openai.attempts == 2
    assert controller.usage.cohere.attempts == 0


def test_missing_usage_and_retries_retain_conservative_reservations() -> None:
    from web_research_agent.config import ProviderSettings
    from web_research_agent.schemas import ModelBudget
    from web_research_agent.tools.providers import (
        ErrorKind,
        ExecutionController,
        ModelCall,
        ModelReply,
        Provider,
        ProviderError,
    )

    clock = Clock()
    controller = ExecutionController(
        ExecutionBudget(
            cohere=ModelBudget(
                max_calls=3, input_tokens=80, output_tokens=120, max_output_per_call=60
            )
        ),
        ProviderSettings(),
        clock=clock,
        wait=clock.sleep,
    )

    class Model:
        calls = 0

        def complete(
            self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
        ) -> ModelReply:
            self.calls += 1
            if self.calls == 1:
                raise ProviderError(Provider.COHERE, ErrorKind.TIMEOUT)
            return ModelReply(text="fixture")

    model = Model()
    call = ModelCall(prompt="fixture", estimated_input_tokens=40)
    controller.complete(Provider.COHERE, model, call)
    usage = controller.usage.cohere
    assert (usage.attempts, usage.retries, usage.input_tokens, usage.output_tokens) == (
        2,
        1,
        80,
        120,
    )
    assert usage.usage_estimated and usage.missing_usage
    with pytest.raises(ProviderError) as failure:
        controller.complete(Provider.COHERE, model, call)
    assert failure.value.kind is ErrorKind.BUDGET
    assert model.calls == 2


def test_fixture_retry_is_persisted_in_workflow_report(tmp_path: Path) -> None:
    from test_phase2 import BASE, page

    from web_research_agent.config import ProviderSettings
    from web_research_agent.schemas import ResearchRequest
    from web_research_agent.tools.providers import ErrorKind, Provider, ProviderError
    from web_research_agent.tools.search import FixturePage
    from web_research_agent.tools.storage import Store
    from web_research_agent.workflow import execute

    class Fixtures:
        calls = 0

        def discover(self) -> tuple[str, ...]:
            return (f"{BASE}/alpha",)

        def fetch(self, url: str) -> FixturePage:
            self.calls += 1
            if self.calls == 1:
                raise ProviderError(Provider.FIXTURE, ErrorKind.TRANSIENT)
            return FixturePage.model_validate(page("alpha"))

    clock = Clock()
    request = ResearchRequest(
        question="Who uses Service A?",
        finding_description="Documented use",
        permitted_domains=("research.example",),
    )
    with Store(tmp_path / "runs.sqlite") as store:
        result = execute(
            request,
            Fixtures(),
            store,
            tmp_path / "out",
            settings=ProviderSettings(),
            elapsed_clock=clock,
            wait=clock.sleep,
        )
        persisted = store.report(result.summary.run_id).summary.usage.fixture
    assert result.exit_code == 0
    assert (persisted.attempts, persisted.retries) == (2, 1)


def test_actual_usage_overrun_is_recorded_and_reply_is_withheld() -> None:
    from web_research_agent.config import ProviderSettings
    from web_research_agent.schemas import ModelBudget
    from web_research_agent.tools.providers import (
        ErrorKind,
        ExecutionController,
        ModelCall,
        ModelReply,
        Provider,
        ProviderError,
        TokenUsage,
    )

    controller = ExecutionController(
        ExecutionBudget(
            cohere=ModelBudget(
                max_calls=2, input_tokens=30, output_tokens=20, max_output_per_call=10
            )
        ),
        ProviderSettings(),
    )

    class Model:
        def complete(
            self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
        ) -> ModelReply:
            return ModelReply(
                text="oversized fixture",
                usage=TokenUsage(
                    input_tokens=32,
                    output_tokens=12,
                    cost_usd=0.01,
                    cost_kind="measured",
                ),
            )

    with pytest.raises(ProviderError) as failure:
        controller.complete(
            Provider.COHERE,
            Model(),
            ModelCall(prompt="fixture", estimated_input_tokens=5),
        )
    assert failure.value.kind is ErrorKind.BUDGET
    usage = controller.usage.cohere
    assert (usage.input_tokens, usage.output_tokens, usage.attempts) == (32, 12, 1)
    assert (usage.cost_usd, usage.cost_kind, usage.missing_cost) == (
        0.01,
        "measured",
        False,
    )


@pytest.mark.parametrize("max_calls,expected", [(1, "budget"), (2, "deadline")])
def test_blocked_retry_preserves_failed_attempt_usage(
    max_calls: int, expected: str
) -> None:
    from web_research_agent.config import ProviderSettings
    from web_research_agent.schemas import ModelBudget
    from web_research_agent.tools.providers import (
        ErrorKind,
        ExecutionController,
        ModelCall,
        ModelReply,
        Provider,
        ProviderError,
        TokenUsage,
    )

    class RateLimited:
        def complete(
            self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
        ) -> ModelReply:
            raise ProviderError(
                Provider.COHERE,
                ErrorKind.RATE_LIMIT,
                retry_after_seconds=11,
                usage=TokenUsage(input_tokens=40, output_tokens=2),
            )

    clock = Clock()
    controller = ExecutionController(
        ExecutionBudget(
            runtime_seconds=40,
            finalization_seconds=30,
            cohere=ModelBudget(
                max_calls=max_calls,
                input_tokens=200,
                output_tokens=30,
                max_output_per_call=10,
            ),
        ),
        ProviderSettings(),
        clock=clock,
        wait=clock.sleep,
    )
    with pytest.raises(ProviderError) as failure:
        controller.complete(
            Provider.COHERE,
            RateLimited(),
            ModelCall(prompt="fixture", estimated_input_tokens=50),
        )
    assert failure.value.kind.value == expected
    assert failure.value.usage == TokenUsage(input_tokens=40, output_tokens=2)
    assert controller.usage.cohere.attempts == 1
    assert controller.usage.cohere.reported_input_tokens == 40
    assert not clock.sleeps
