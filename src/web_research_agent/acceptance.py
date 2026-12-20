"""Opt-in end-to-end smoke with fixed synthetic evidence and bounded model calls."""

import argparse
import json
import sqlite3
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp

from pydantic import ValidationError

from web_research_agent.config import ProviderSettings
from web_research_agent.nodes.classifier import AdvisoryProvider, AdvisoryRouting
from web_research_agent.nodes.reporter import ExportResult
from web_research_agent.schemas import (
    ClaimScope,
    Evidence,
    ExecutionBudget,
    Finding,
    ModelBudget,
    ResearchReport,
    ResearchRequest,
    SourceType,
    latest_decisions,
)
from web_research_agent.tools.advisory_config import (
    AdvisoryPlan,
    ProviderPlan,
    build_routing,
)
from web_research_agent.tools.providers import (
    BilledUnits,
    ModelCall,
    ModelReply,
    TokenUsage,
)
from web_research_agent.tools.search import (
    FixtureCorpus,
    FixtureObservation,
    FixturePage,
    LocalFixtures,
)
from web_research_agent.tools.storage import Store
from web_research_agent.workflow import execute

_LIMIT = ModelBudget(
    max_calls=1, input_tokens=2048, output_tokens=32, max_output_per_call=32
)
_COHERE = ProviderPlan(
    model="command-r7b-12-2024",
    input_reservation=_LIMIT.input_tokens,
    usd_per_million=(0.0375, 0.15),
)
_OPENAI = ProviderPlan(
    model="gpt-5.4-mini-2026-03-17",
    input_reservation=_LIMIT.input_tokens,
    usd_per_million=(0.75, 4.50),
)
_PLAN = AdvisoryPlan(cohere=_COHERE, openai=_OPENAI, review_mode="all_unresolved")


class _MockModel:
    def __init__(self, usage: TokenUsage) -> None:
        self._usage = usage

    def complete(
        self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
    ) -> ModelReply:
        return ModelReply(text='{"judgment":"uncertain"}', usage=self._usage)


def _mock_routing() -> AdvisoryRouting:
    return AdvisoryRouting(
        cohere=AdvisoryProvider(
            _MockModel(
                TokenUsage(
                    input_tokens=629,
                    output_tokens=8,
                    billed_units=BilledUnits(input_tokens=21, output_tokens=5),
                )
            ),
            _COHERE.model,
            _COHERE.input_reservation,
            _COHERE.usd_per_million,
        ),
        openai=AdvisoryProvider(
            _MockModel(
                TokenUsage(input_tokens=52, output_tokens=13, reasoning_tokens=0)
            ),
            _OPENAI.model,
            _OPENAI.input_reservation,
            _OPENAI.usd_per_million,
        ),
        review_mode="all_unresolved",
    )


def _fixtures() -> LocalFixtures:
    pages = []
    for name, excerpt in (
        ("Alpha", "Alpha uses Example Service."),
        ("Beta", "Beta may use Example Service."),
    ):
        url = f"https://research.example/{name.lower()}"
        pages.append(
            FixturePage(
                url=url,
                observations=(
                    FixtureObservation(
                        finding=Finding(
                            canonical_subject=name,
                            predicate="uses",
                            claim_object="Example Service",
                        ),
                        evidence=Evidence(
                            evidence_id=name.lower(),
                            source_url=url,
                            source_type=SourceType.PRIMARY,
                            excerpt=excerpt,
                            extraction_method="synthetic fixture",
                            observed_at=datetime(2024, 1, 1, tzinfo=UTC),
                            publisher=name,
                            lineage=name,
                        ),
                    ),
                ),
            )
        )
    return LocalFixtures(
        FixtureCorpus(discovery_urls=tuple(p.url for p in pages), pages=tuple(pages))
    )


def _comparison(result: ExportResult, report: ResearchReport) -> dict[str, object]:
    decisions = latest_decisions(report.summary.run_id, report.decisions)
    return {
        "exit_code": result.exit_code,
        "status": report.summary.research_status.value,
        "deterministic_decisions": {
            finding.canonical_subject: decisions[
                finding.finding_id
            ].classification.value
            for finding in report.findings
        },
        "assessment_count": len(report.assessments),
        "routes": [
            route.model_dump(mode="json") for route in report.summary.model_routing
        ],
        "usage": {
            "cohere": report.summary.usage.cohere.model_dump(mode="json"),
            "openai": report.summary.usage.openai.model_dump(mode="json"),
        },
        "reports": {"markdown": str(result.markdown), "json": str(result.json)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Opt in to up to two paid requests."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    request = ResearchRequest(
        question="Which fixture companies use Example Service?",
        finding_description="Explicit use of Example Service",
        permitted_domains=("research.example",),
        claim_scope=ClaimScope(predicate="uses", claim_object="Example Service"),
        independent_review=True,
        budget=ExecutionBudget(
            max_candidates=2,
            max_retrieval_attempts=2,
            max_retries=0,
            runtime_seconds=45,
            finalization_seconds=5,
            cohere=_LIMIT,
            openai=_LIMIT,
        ),
    )
    settings = ProviderSettings(
        retrieval_timeout_seconds=15,
        model_timeout_seconds=15,
        retry_initial_seconds=0,
        retry_max_seconds=0,
    )
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        root = Path(mkdtemp(prefix="phase3-acceptance-", dir=args.output_dir))
        with ExitStack() as lifecycle, Store(root / "runs.sqlite") as store:
            source = _fixtures()
            baseline = execute(request, source, store, root, settings=settings)
            if baseline.exit_code != 0:
                print("Deterministic baseline failed. Model routes were skipped.")
                return baseline.exit_code
            baseline_report = store.report(baseline.summary.run_id)
            baseline_data = _comparison(baseline, baseline_report)
            expected = {"Alpha": "confirmed", "Beta": "unconfirmed"}
            if baseline_data["deterministic_decisions"] != expected:
                print(
                    "Deterministic baseline differed from the fixture expectations. Model routes were skipped."
                )
                return 1
            routing = build_routing(_PLAN, lifecycle) if args.live else _mock_routing()
            assisted = execute(
                request, source, store, root, settings=settings, advisory=routing
            )
            assisted_report = store.report(assisted.summary.run_id)
    except (OSError, sqlite3.Error, ValidationError):
        print("Acceptance smoke could not persist or validate its results.")
        return 1

    assisted_data = _comparison(assisted, assisted_report)
    evidence_preserved = (
        baseline_report.evidence == assisted_report.evidence
        and baseline_report.claim_bindings == assisted_report.claim_bindings
    )
    decisions_preserved = (
        baseline_data["deterministic_decisions"]
        == assisted_data["deterministic_decisions"]
        == expected
    )
    print(
        json.dumps(
            {
                "mode": "live" if args.live else "mocked",
                "baseline": baseline_data,
                "assisted": assisted_data,
                "evidence_preserved": evidence_preserved,
                "expected_decisions_preserved": decisions_preserved,
            },
            indent=2,
        )
    )
    if not decisions_preserved or not evidence_preserved:
        return 1
    return assisted.exit_code or (0 if assisted_data["assessment_count"] == 2 else 2)


if __name__ == "__main__":
    raise SystemExit(main())
