from datetime import UTC, date, datetime

import pytest


def test_default_execution_budgets() -> None:
    from web_research_agent.schemas import ResearchRequest

    request = ResearchRequest(
        question="What is publicly documented?",
        finding_description="Documented use",
        permitted_domains=("research.example",),
    )
    budget = request.budget
    assert (
        budget.max_candidates,
        budget.max_retrieval_attempts,
        budget.max_retries,
    ) == (20, 30, 2)
    assert (budget.runtime_seconds, budget.finalization_seconds) == (300, 30)
    assert (
        budget.cohere.max_calls,
        budget.cohere.input_tokens,
        budget.cohere.output_tokens,
        budget.cohere.max_output_per_call,
    ) == (10, 30_000, 10_000, 1_024)
    assert (
        budget.openai.max_calls,
        budget.openai.input_tokens,
        budget.openai.output_tokens,
        budget.openai.max_output_per_call,
    ) == (2, 6_000, 2_000, 1_024)
    assert request.independent_review is False


def test_impossible_finalization_reserve_rejected() -> None:
    from pydantic import ValidationError

    from web_research_agent.schemas import ExecutionBudget

    with pytest.raises(ValidationError):
        ExecutionBudget(runtime_seconds=20, finalization_seconds=30)


def test_finding_identity_preserves_meaningful_case_and_time() -> None:
    from web_research_agent.schemas import Finding, TimeScope

    values = {
        "canonical_subject": "Example Co",
        "predicate": "uses",
        "claim_object": "Product X",
    }
    base = Finding.model_validate(values)
    assert (
        base.finding_id
        == Finding.model_validate(
            {**values, "canonical_subject": "  Example Co  "}
        ).finding_id
    )
    assert (
        base.finding_id
        != Finding.model_validate({**values, "claim_object": "Product x"}).finding_id
    )
    assert (
        base.finding_id
        != Finding.model_validate(
            {**values, "supported_time_scope": TimeScope(start=date(2023, 1, 1))}
        ).finding_id
    )


def test_latest_revision_demotes_target_count_and_preserves_history() -> None:
    from web_research_agent.schemas import (
        ClassificationStatus,
        EvidenceStrength,
        FindingDecision,
    )
    from web_research_agent.workflow import confirmed_count

    original = FindingDecision(
        decision_id="d1",
        run_id="run",
        finding_id="finding",
        revision=1,
        classification=ClassificationStatus.CONFIRMED,
        evidence_strength=EvidenceStrength.STRONG,
        supporting_evidence_ids=("e1",),
        rationale="Direct evidence",
    )
    revised = FindingDecision(
        decision_id="d2",
        run_id="run",
        finding_id="finding",
        revision=2,
        classification=ClassificationStatus.UNCONFIRMED,
        evidence_strength=EvidenceStrength.STRONG,
        supporting_evidence_ids=("e1",),
        conflicting_evidence_ids=("e2",),
        rationale="Conflict",
    )
    assert confirmed_count("run", (original, original)) == 1
    assert confirmed_count("run", (revised, original)) == 0
    assert original.classification == ClassificationStatus.CONFIRMED


def test_empty_completed_report_round_trips_with_separate_export_status() -> None:
    from web_research_agent.schemas import ResearchReport

    instant = datetime(2026, 12, 19, tzinfo=UTC)
    report = ResearchReport.model_validate(
        {
            "request": {
                "question": "Who is documented?",
                "finding_description": "Documented use",
                "permitted_domains": ["research.example"],
            },
            "summary": {
                "run_id": "run",
                "started_at": instant,
                "ended_at": instant,
                "research_status": "completed",
                "export_status": "failed",
                "stop_reason": "queue_exhausted",
            },
        }
    )
    assert ResearchReport.model_validate_json(report.model_dump_json()) == report
    assert report.schema_version == "1.0"
    assert report.summary.research_status == "completed"
    assert report.summary.export_status == "failed"


def test_report_rejects_model_citation_to_missing_evidence() -> None:
    from pydantic import ValidationError

    from web_research_agent.schemas import ResearchReport

    instant = datetime(2026, 12, 19, tzinfo=UTC)
    payload = {
        "request": {
            "question": "Who is documented?",
            "finding_description": "Documented use",
            "permitted_domains": ["research.example"],
        },
        "summary": {
            "run_id": "run",
            "started_at": instant,
            "ended_at": instant,
            "research_status": "completed",
            "export_status": "pending",
            "stop_reason": "queue_exhausted",
        },
        "assessments": [
            {
                "assessment_id": "a1",
                "provider": "cohere",
                "model": "synthetic",
                "prompt_version": "1",
                "rationale": "References evidence absent from the report",
                "cited_evidence_ids": ["missing"],
            }
        ],
    }
    with pytest.raises(ValidationError, match="unknown evidence"):
        ResearchReport.model_validate(payload)
