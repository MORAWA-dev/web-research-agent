"""Run local, reproducible research comparisons against annotated fixtures."""

import argparse
import json
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Literal, Self

from pydantic import model_validator

from web_research_agent.config import ProviderSettings
from web_research_agent.nodes.classifier import AdvisoryProvider, AdvisoryRouting
from web_research_agent.schemas import (
    AdvisoryJudgment,
    ClaimScope,
    ClassificationStatus,
    Contract,
    Evidence,
    ExecutionBudget,
    Finding,
    ModelRouteEvent,
    NonemptyText,
    ResearchReport,
    ResearchRequest,
    SourceType,
    TimeScope,
    UsageMetrics,
    latest_decisions,
)
from web_research_agent.tools.providers import ModelCall, ModelReply, TokenUsage
from web_research_agent.tools.search import (
    FixtureCorpus,
    FixtureObservation,
    FixturePage,
    LocalFixtures,
)
from web_research_agent.tools.storage import Store
from web_research_agent.workflow import execute

Split = Literal["development", "held_out"]
_JUDGMENTS = ("uncertain", "possibly_irrelevant", "conflicting")
_DATE = datetime(2025, 1, 1, tzinfo=UTC)


class Passage(Contract):
    text: NonemptyText
    period: TimeScope | None = None


class Example(Contract):
    example_id: NonemptyText
    split: Split
    scenario: Literal[
        "supported",
        "unsupported",
        "contradictory",
        "outdated",
        "ambiguous",
        "irrelevant",
        "missing",
        "injection",
    ]
    subject: NonemptyText
    claim_object: NonemptyText = "Example Service"
    passages: tuple[Passage, ...]
    annotation: NonemptyText
    prompt_injection: bool = False
    confirmation: ClassificationStatus | None
    advisory: AdvisoryJudgment | None = None
    supporting_citations: tuple[int, ...] = ()
    conflicting_citations: tuple[int, ...] = ()

    @model_validator(mode="after")
    def validate_labels(self) -> Self:
        citations = (*self.supporting_citations, *self.conflicting_citations)
        if len(citations) != len(set(citations)) or any(
            idx < 1 or idx > len(self.passages) for idx in citations
        ):
            raise ValueError("Reference citations must be unique passage numbers")
        if (self.confirmation is None) != (not self.passages):
            raise ValueError("Only an empty fixture can have no expected decision")
        if self.confirmation is ClassificationStatus.CONFIRMED and (
            not self.supporting_citations or self.conflicting_citations
        ):
            raise ValueError("A positive label needs support without conflict")
        if (
            self.advisory is not None
            and self.confirmation is not ClassificationStatus.UNCONFIRMED
        ):
            raise ValueError("Advisory labels apply only to unresolved findings")
        return self

    def inputs(self, review: bool) -> tuple[ResearchRequest, LocalFixtures]:
        claim = Finding(
            canonical_subject=self.subject,
            predicate="uses",
            claim_object=self.claim_object,
        )
        pages = []
        for index, passage in enumerate(self.passages, start=1):
            url = f"https://evaluation.example/page-{index}"
            pages.append(
                FixturePage(
                    url=url,
                    observations=(
                        FixtureObservation(
                            finding=claim,
                            evidence=Evidence(
                                evidence_id=str(index),
                                source_url=url,
                                source_type=SourceType.PRIMARY,
                                excerpt=passage.text,
                                observed_at=_DATE,
                                extraction_method="synthetic",
                                publisher=self.subject,
                                lineage=f"page-{index}",
                                supported_period=passage.period,
                            ),
                        ),
                    ),
                )
            )
        return (
            ResearchRequest(
                question="Which fixture companies use Example Service?",
                finding_description="Evidence of use",
                claim_scope=ClaimScope(
                    predicate="uses", claim_object="Example Service"
                ),
                permitted_domains=("evaluation.example",),
                independent_review=review,
                budget=ExecutionBudget(max_retries=0),
            ),
            LocalFixtures(
                FixtureCorpus(
                    discovery_urls=tuple(page.url for page in pages), pages=tuple(pages)
                )
            ),
        )


class Benchmark(Contract):
    version: NonemptyText
    provenance: Literal["draft_synthetic", "human_labeled"]
    reviewer: NonemptyText | None = None
    examples: tuple[Example, ...]

    @model_validator(mode="after")
    def validate_dataset(self) -> Self:
        if (self.provenance == "human_labeled") != (self.reviewer is not None):
            raise ValueError("Human labels require reviewer attribution")
        if {case.split for case in self.examples} != {"development", "held_out"}:
            raise ValueError("Both benchmark splits must be populated")
        for keys in (
            {case.example_id for case in self.examples},
            {case.subject.casefold() for case in self.examples},
        ):
            if len(keys) != len(self.examples):
                raise ValueError(
                    "Examples must use distinct IDs and subjects across splits"
                )
        owners: dict[str, Split] = {}
        for case in self.examples:
            for passage in case.passages:
                normalized = " ".join(passage.text.casefold().split())
                if owners.setdefault(normalized, case.split) != case.split:
                    raise ValueError("Passage is duplicated across splits")
        return self


class _FixedModel:
    def complete(
        self,
        call: ModelCall,
        *,
        timeout_seconds: float,
        max_output_tokens: int,
    ) -> ModelReply:
        return ModelReply(
            text='{"judgment":"uncertain"}',
            usage=TokenUsage(input_tokens=100, output_tokens=8),
        )


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def class_metrics(
    pairs: Sequence[tuple[str, str | None]],
    label: str,
) -> dict[str, int | float | None]:
    true_positive = sum(expected == predicted == label for expected, predicted in pairs)
    actual = sum(expected == label for expected, _ in pairs)
    predicted = sum(value == label for _, value in pairs)
    return {
        "tp": true_positive,
        "actual": actual,
        "predicted": predicted,
        "precision": ratio(true_positive, predicted),
        "recall": ratio(true_positive, actual),
        "f1": ratio(2 * true_positive, actual + predicted),
    }


def confusion_matrix(
    pairs: Sequence[tuple[str, str | None]], labels: Sequence[str]
) -> dict[str, dict[str, int]]:
    """Rows are reference classes. Columns are predictions, including abstentions."""
    matrix: dict[str, dict[str, int]] = {
        label: dict.fromkeys(labels, 0) for label in labels
    }
    for expected, predicted in pairs:
        matrix[expected][predicted if predicted is not None else "abstain"] += 1
    return matrix


def advisory_metrics(pairs: Sequence[tuple[str, str | None]]) -> dict[str, object]:
    classes = {label: class_metrics(pairs, label) for label in _JUDGMENTS}
    defined = [item["f1"] for item in classes.values() if item["f1"] is not None]
    return {
        "per_class": classes,
        "confusion_matrix": confusion_matrix(pairs, (*_JUDGMENTS, "abstain")),
        "macro_f1": mean(defined) if defined else None,
        "coverage": ratio(
            sum(predicted is not None for _, predicted in pairs), len(pairs)
        ),
    }


class CaseResult(Contract):
    status: ClassificationStatus | None
    supporting: tuple[int, ...]
    conflicting: tuple[int, ...]
    cohere: AdvisoryJudgment | None
    openai: AdvisoryJudgment | None
    failed: bool
    provider_routes: int
    provider_failures: int
    validated_routes: int
    latency_seconds: float
    estimated_cost_usd: float | None
    model_routing: tuple[ModelRouteEvent, ...] = ()
    usage: UsageMetrics = UsageMetrics()


def _result(report: ResearchReport, exit_code: int, latency: float) -> CaseResult:
    latest = list(latest_decisions(report.summary.run_id, report.decisions).values())
    decision = latest[0] if latest else None

    def judgment(provider: str) -> AdvisoryJudgment | None:
        return next(
            (item.judgment for item in report.assessments if item.provider == provider),
            None,
        )

    usage = (report.summary.usage.cohere, report.summary.usage.openai)
    active = [item for item in usage if item.attempts]
    costs = [
        item.cost_usd
        for item in active
        if item.cost_kind == "estimated" and item.cost_usd is not None
    ]
    return CaseResult(
        status=decision.classification if decision else None,
        supporting=tuple(sorted(int(i) for i in decision.supporting_evidence_ids))
        if decision
        else (),
        conflicting=tuple(sorted(int(i) for i in decision.conflicting_evidence_ids))
        if decision
        else (),
        cohere=judgment("cohere"),
        openai=judgment("openai"),
        failed=exit_code != 0,
        provider_routes=len(report.summary.model_routing),
        provider_failures=sum(
            item.failure is not None for item in report.summary.model_routing
        ),
        validated_routes=len(report.assessments),
        model_routing=report.summary.model_routing,
        usage=report.summary.usage,
        latency_seconds=latency,
        estimated_cost_usd=sum(costs) if len(costs) == len(active) else None,
    )


def _metrics(
    examples: Sequence[Example],
    results: Sequence[CaseResult],
    baseline: Sequence[CaseResult],
) -> dict[str, object]:
    rows = list(zip(examples, results, baseline, strict=True))
    pairs = [
        (str(case.confirmation or "no_decision"), str(result.status or "no_decision"))
        for case, result, _ in rows
    ]
    confirmations = class_metrics(pairs, "confirmed")
    true_positive = sum(
        expected == predicted == "confirmed" for expected, predicted in pairs
    )
    false_positive = sum(
        expected != "confirmed" and predicted == "confirmed"
        for expected, predicted in pairs
    )
    role_labels = [
        (
            {
                (role, number)
                for role, ids in (
                    ("support", case.supporting_citations),
                    ("conflict", case.conflicting_citations),
                )
                for number in ids
            },
            {
                (role, number)
                for role, ids in (
                    ("support", result.supporting),
                    ("conflict", result.conflicting),
                )
                for number in ids
            },
        )
        for case, result, _ in rows
    ]
    correct = sum(len(reference & actual) for reference, actual in role_labels)
    costs = [result.estimated_cost_usd for result in results]
    total_cost = (
        sum(cost for cost in costs if cost is not None) if None not in costs else None
    )
    return {
        "confirmation": confirmations,
        "confirmation_confusion_matrix": confusion_matrix(
            [
                (
                    "confirmed" if expected == "confirmed" else "other",
                    "confirmed" if predicted == "confirmed" else "other",
                )
                for expected, predicted in pairs
            ],
            ("confirmed", "other"),
        ),
        "decision_confusion_matrix": confusion_matrix(
            pairs, ("confirmed", "unconfirmed", "irrelevant", "no_decision")
        ),
        "false_confirmation_rate": ratio(
            false_positive, sum(expected != "confirmed" for expected, _ in pairs)
        ),
        "unsupported_confirmation_rate": ratio(
            false_positive, true_positive + false_positive
        ),
        "decision_per_class": {
            label: class_metrics(pairs, label)
            for label in ("confirmed", "unconfirmed", "irrelevant", "no_decision")
        },
        "cohere_advisory": advisory_metrics(
            [
                (case.advisory, result.cohere)
                for case, result, _ in rows
                if case.advisory is not None
            ]
        ),
        "openai_advisory": advisory_metrics(
            [
                (case.advisory, result.openai)
                for case, result, _ in rows
                if case.advisory is not None
            ]
        ),
        "citation_precision": ratio(
            correct, sum(len(actual) for _, actual in role_labels)
        ),
        "citation_recall": ratio(
            correct, sum(len(reference) for reference, _ in role_labels)
        ),
        "citation_exact_match": ratio(
            sum(reference == actual for reference, actual in role_labels), len(rows)
        ),
        "decision_consistency": ratio(
            sum(result.status == base.status for _, result, base in rows), len(rows)
        ),
        "mean_latency_seconds": mean(result.latency_seconds for result in results)
        if results
        else None,
        "estimated_cost_usd": total_cost,
        "estimated_cost_per_true_confirmation_usd": total_cost / true_positive
        if total_cost is not None and true_positive
        else None,
        "workflow_failure_rate": ratio(
            sum(result.failed for result in results), len(rows)
        ),
        "structured_output_acceptance_rate": ratio(
            sum(result.validated_routes for result in results),
            sum(result.provider_routes for result in results),
        ),
        "model_route_failure_rate": ratio(
            sum(result.provider_failures for result in results),
            sum(result.provider_routes for result in results),
        ),
    }


def evaluate(
    benchmark: Benchmark,
    split: Split,
    *,
    cohere: AdvisoryProvider | None = None,
    openai: AdvisoryProvider | None = None,
    clock: Callable[[], float] = monotonic,
    budget: ExecutionBudget | None = None,
    settings: ProviderSettings | None = None,
    artifact_directory: Path | None = None,
) -> dict[str, object]:
    examples = tuple(case for case in benchmark.examples if case.split == split)
    cohere_route = cohere or AdvisoryProvider(
        _FixedModel(), "mock-cohere", 2048, (0.0375, 0.15)
    )
    openai_route = openai or AdvisoryProvider(
        _FixedModel(), "mock-openai", 2048, (0.75, 4.50)
    )
    modes = (
        ("deterministic", None),
        ("cohere_assisted", AdvisoryRouting(cohere_route)),
        (
            "independent_review",
            AdvisoryRouting(cohere_route, openai_route, "all_unresolved"),
        ),
    )
    baseline: list[CaseResult] = []
    comparisons = {}
    workspace = (
        nullcontext(str(artifact_directory))
        if artifact_directory is not None
        else TemporaryDirectory(prefix="research-benchmark-")
    )
    with workspace as directory:
        root = Path(directory)
        for mode, routing in modes:
            results = []
            for index, case in enumerate(examples, start=1):
                request, source = case.inputs(mode == "independent_review")
                if budget is not None:
                    request = ResearchRequest.model_validate(
                        {**request.model_dump(), "budget": budget}
                    )
                path = (
                    root / mode / str(index) if artifact_directory is not None else root
                )
                if artifact_directory is not None:
                    path.mkdir(parents=True, exist_ok=False)
                database = (
                    path / "runs.sqlite"
                    if artifact_directory is not None
                    else Path(":memory:")
                )
                with Store(database) as store:
                    started = clock()
                    run = execute(
                        request,
                        source,
                        store,
                        path,
                        advisory=routing,
                        settings=settings,
                        now=lambda: _DATE,
                    )
                    elapsed = clock() - started
                    results.append(
                        _result(
                            store.report(run.summary.run_id), run.exit_code, elapsed
                        )
                    )
            if routing is None:
                baseline = results
            comparisons[mode] = {
                "metrics": _metrics(examples, results, baseline),
                "cases": {
                    case.example_id: result.model_dump(
                        mode="json",
                        exclude=None
                        if artifact_directory is not None
                        else {"model_routing", "usage"},
                    )
                    for case, result in zip(examples, results, strict=True)
                },
            }
    return {
        "version": benchmark.version,
        "provenance": benchmark.provenance,
        "split": split,
        "provider_mode": "mocked" if cohere is None and openai is None else "injected",
        "comparisons": comparisons,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument(
        "--split", choices=("development", "held_out"), default="development"
    )
    options = parser.parse_args(argv)
    benchmark = Benchmark.model_validate_json(options.benchmark.read_bytes())
    print(json.dumps(evaluate(benchmark, options.split), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
