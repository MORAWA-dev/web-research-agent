"""Controlled experiment for the frozen Phase 4 held-out benchmark."""

import argparse
import json
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from web_research_agent.config import ProviderSettings
from web_research_agent.evaluation import Benchmark, _FixedModel, evaluate
from web_research_agent.nodes.classifier import AdvisoryProvider
from web_research_agent.schemas import ExecutionBudget, ModelBudget
from web_research_agent.tools.advisory_config import (
    AdvisoryPlan,
    ProviderPlan,
    build_routing,
)
from web_research_agent.tools.providers import (
    ErrorKind,
    ModelCall,
    ModelProvider,
    ModelReply,
    Provider,
    ProviderError,
)

BENCHMARK_SHA256 = "920b62410d386e83eace3483b96e4f9a184a3166d93d2ca3b164fa157fc722b1"
_LIMIT = ModelBudget(
    max_calls=1, input_tokens=2048, output_tokens=32, max_output_per_call=32
)
BUDGET = ExecutionBudget(
    max_candidates=2,
    max_retrieval_attempts=2,
    max_retries=0,
    runtime_seconds=45,
    finalization_seconds=5,
    cohere=_LIMIT,
    openai=_LIMIT,
)
SETTINGS = ProviderSettings(
    retrieval_timeout_seconds=15,
    model_timeout_seconds=15,
    retry_initial_seconds=0,
    retry_max_seconds=0,
    openai_model=None,
    cohere_model=None,
)
COHERE = ProviderPlan(
    model="command-r7b-12-2024", input_reservation=2048, usd_per_million=(0.0375, 0.15)
)
OPENAI = ProviderPlan(
    model="gpt-5.4-mini-2026-03-17",
    input_reservation=2048,
    usd_per_million=(0.75, 4.50),
)
_PLAN = AdvisoryPlan(cohere=COHERE, openai=OPENAI, review_mode="all_unresolved")


class _LimitedModel:
    def __init__(
        self, provider: Provider, adapter: ModelProvider, maximum: int
    ) -> None:
        self.provider = provider
        self._adapter = adapter
        self._maximum = maximum
        self.requests = 0

    def prepare(self) -> None:
        if self.requests >= self._maximum:
            raise ProviderError(self.provider, ErrorKind.BUDGET)
        setup = getattr(self._adapter, "prepare", None)
        if callable(setup):
            setup()

    def complete(
        self,
        call: ModelCall,
        *,
        timeout_seconds: float,
        max_output_tokens: int,
    ) -> ModelReply:
        if (
            self.requests >= self._maximum
            or call.estimated_input_tokens != 2048
            or max_output_tokens != 32
            or not 0 < timeout_seconds <= 15
        ):
            raise ProviderError(self.provider, ErrorKind.BUDGET)
        self.requests += 1
        return self._adapter.complete(
            call,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
        )


def _experiment(
    benchmark: Benchmark,
    cohere: AdvisoryProvider,
    openai: AdvisoryProvider,
    directory: Path | None = None,
) -> tuple[dict[str, object], dict[str, int]]:
    primary = _LimitedModel(Provider.COHERE, cohere.adapter, 10)
    reviewer = _LimitedModel(Provider.OPENAI, openai.adapter, 5)
    results = evaluate(
        benchmark,
        "held_out",
        cohere=replace(cohere, adapter=primary),
        openai=replace(openai, adapter=reviewer),
        budget=BUDGET,
        settings=SETTINGS,
        artifact_directory=directory,
    )
    return results, {"cohere": primary.requests, "openai": reviewer.requests}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    options = parser.parse_args(argv)
    if options.live and options.output_dir is None:
        parser.error("--live requires a new --output-dir")
    content = options.benchmark.read_bytes()
    if sha256(content).hexdigest() != BENCHMARK_SHA256:
        parser.error("benchmark does not match the frozen approved digest")
    benchmark = Benchmark.model_validate_json(content)
    _, planned_requests = _experiment(
        benchmark,
        AdvisoryProvider(_FixedModel(), COHERE.model, 2048, COHERE.usd_per_million),
        AdvisoryProvider(_FixedModel(), OPENAI.model, 2048, OPENAI.usd_per_million),
    )
    if planned_requests != {"cohere": 10, "openai": 5}:
        parser.error(
            "offline request limits verification failed; no live requests attempted"
        )
    plan = {
        "benchmark_sha256": BENCHMARK_SHA256,
        "requests_verified_offline": planned_requests,
        "per_case_budget": BUDGET.model_dump(),
        "provider_timeout_seconds": SETTINGS.model_timeout_seconds,
        "models": {"cohere": COHERE.model, "openai": OPENAI.model},
    }
    if not options.live:
        print(json.dumps(plan, indent=2))
        return 0
    # An existing directory signals an experiment that may already have incurred charges.
    options.output_dir.mkdir(parents=False, exist_ok=False)
    (options.output_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    with ExitStack() as lifecycle:
        routing = build_routing(_PLAN, lifecycle)
        assert routing.openai is not None
        results, requests = _experiment(
            benchmark, routing.cohere, routing.openai, options.output_dir
        )
    results.update(plan=plan, requests=requests, provider_mode="live")
    (options.output_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    print(
        json.dumps(
            {"requests": requests, "results": str(options.output_dir / "results.json")}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
