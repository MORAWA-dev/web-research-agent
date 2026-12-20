from pathlib import Path

import pytest

from web_research_agent import benchmark_live
from web_research_agent.evaluation import _FixedModel
from web_research_agent.tools.providers import ModelCall, Provider, ProviderError

DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "phase4-v1.0.json"


def test_frozen_benchmark_offline_preflight(capsys) -> None:
    import json

    assert benchmark_live.main([str(DATA)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["requests_verified_offline"] == {"cohere": 10, "openai": 5}
    assert plan["provider_timeout_seconds"] == 15
    assert plan["per_case_budget"]["max_retries"] == 0
    assert plan["per_case_budget"]["runtime_seconds"] == 45


@pytest.mark.parametrize(
    ("reservation", "output", "timeout"),
    [(2049, 32, 15), (2048, 33, 15), (2048, 32, 16)],
)
def test_guard_blocks_out_of_plan_calls(
    reservation: int, output: int, timeout: int
) -> None:
    model = benchmark_live._LimitedModel(Provider.COHERE, _FixedModel(), 1)
    with pytest.raises(ProviderError, match="budget"):
        model.complete(
            ModelCall(prompt="fixture", estimated_input_tokens=reservation),
            timeout_seconds=timeout,
            max_output_tokens=output,
        )
    assert model.requests == 0
    call = ModelCall(prompt="fixture", estimated_input_tokens=2048)
    model.complete(call, timeout_seconds=15, max_output_tokens=32)
    with pytest.raises(ProviderError, match="budget"):
        model.complete(call, timeout_seconds=15, max_output_tokens=32)
    assert model.requests == 1
