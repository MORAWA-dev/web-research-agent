from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from web_research_agent.nodes.classifier import assess_evidence
from web_research_agent.schemas import (
    ClassificationStatus,
    Evidence,
    Finding,
    FindingDecision,
    ResearchReport,
    TimeScope,
)
from web_research_agent.source_policy import is_permitted_url
from web_research_agent.workflow import WorkflowState, confirmed_count

NOW = datetime(2026, 12, 19, tzinfo=UTC)
HOSTS = ("research.example", "directory.example")
HISTORICAL = TimeScope(start=date(2023, 1, 1), end=date(2023, 12, 31))


def make_evidence(**overrides: object) -> Evidence:
    return Evidence.model_validate(
        {
            "evidence_id": "e1",
            "source_url": "https://research.example/article",
            "source_type": "primary",
            "excerpt": "Example Company uses Service A.",
            "extraction_method": "fixture",
            "observed_at": NOW,
            "publisher": "Example Company",
            "lineage": "first",
            "explicit": True,
            "credible": True,
            **overrides,
        }
    )


def finding(scope: TimeScope | None = None) -> Finding:
    return Finding(
        canonical_subject="Example Company",
        predicate="uses",
        claim_object="Service A",
        supported_time_scope=scope,
    )


def decision(claim: Finding, **overrides: object) -> FindingDecision:
    return FindingDecision.model_validate(
        {
            "decision_id": "d1",
            "run_id": "r1",
            "finding_id": claim.finding_id,
            "revision": 1,
            "classification": "confirmed",
            "evidence_strength": "strong",
            "supporting_evidence_ids": ["e1"],
            "rationale": "Synthetic case",
            **overrides,
        }
    )


def report(
    claim: Finding,
    evidence: tuple[Evidence, ...],
    decisions: tuple[FindingDecision, ...],
    **summary: object,
) -> ResearchReport:
    return ResearchReport.model_validate(
        {
            "request": {
                "question": "Who uses Service A?",
                "finding_description": "Documented use",
                "permitted_domains": HOSTS,
            },
            "summary": {
                "run_id": "r1",
                "started_at": NOW,
                "ended_at": NOW,
                "research_status": "completed",
                "stop_reason": "queue_exhausted",
                "export_status": "pending",
                "confirmed_count": 1,
                **summary,
            },
            "findings": [claim],
            "decisions": decisions,
            "evidence": evidence,
        }
    )


@pytest.mark.parametrize(
    "override",
    [
        {"excerpt": "Another Company uses Service B."},
        {"source_url": "https://outside.example/article"},
        {"publisher": None},
        {"excerpt": "A rumor claims: Example Company uses Service A."},
    ],
)
def test_confirmation_requires_admissible_claim_bound_evidence(
    override: dict[str, object],
) -> None:
    evidence = make_evidence(**override)
    result = assess_evidence(finding(), (evidence,), HOSTS)
    assert result.classification is ClassificationStatus.UNCONFIRMED


def test_report_cannot_confirm_with_unrelated_citation() -> None:
    claim = finding()
    wrong = make_evidence(excerpt="Another Company uses Service B.")
    with pytest.raises(ValidationError, match="confirmation gate"):
        report(claim, (wrong,), (decision(claim),))


def test_different_metadata_does_not_prove_independence() -> None:
    first = make_evidence(
        source_type="secondary", excerpt="Example Company uses Service A."
    )
    second = make_evidence(
        evidence_id="e2",
        source_type="secondary",
        source_url="https://directory.example/article",
        excerpt="Directory B reports that Example Company uses Service A.",
        publisher="Directory B",
        lineage="second",
    )
    result = assess_evidence(finding(), (first, second), HOSTS)
    assert result.classification is ClassificationStatus.UNCONFIRMED


def test_historical_report_cannot_assert_known_current_status() -> None:
    claim = finding(HISTORICAL)
    evidence = make_evidence(
        supported_period=HISTORICAL,
        excerpt="From 2023-01-01 through 2023-12-31, Example Company uses Service A.",
    )
    with pytest.raises(ValidationError, match="current status"):
        report(claim, (evidence,), (decision(claim, current_status_unknown=False),))


def test_rejects_bracketed_non_dns_authority() -> None:
    assert not is_permitted_url(
        "https://[v1.research.example]/", ("v1.research.example",)
    )


def test_finding_identity_and_nested_scope_are_immutable() -> None:
    claim = finding(HISTORICAL)
    assert claim.supported_time_scope is not None
    with pytest.raises(ValidationError):
        claim.claim_object = "Service B"
    with pytest.raises(ValidationError):
        claim.supported_time_scope.end = NOW.date()


def test_equal_revision_conflict_is_rejected_in_either_order() -> None:
    claim = finding()
    confirmed = decision(claim)
    conflict = decision(
        claim,
        decision_id="d2",
        classification="unconfirmed",
        conflicting_evidence_ids=["e2"],
    )
    assert confirmed_count("r1", (confirmed, confirmed)) == 1
    for pair in ((confirmed, conflict), (conflict, confirmed)):
        with pytest.raises(ValueError, match="revision"):
            confirmed_count("r1", pair)


@pytest.mark.parametrize(
    ("summary", "error"),
    [
        ({}, "confirmed count"),
        ({"confirmed_count": 0, "stop_reason": "provider_failure"}, "stop reason"),
        (
            {
                "confirmed_count": 0,
                "research_status": "partial",
                "stop_reason": "interrupted",
            },
            "usable",
        ),
    ],
)
def test_report_checks_terminal_outcomes_against_records(
    summary: dict[str, object], error: str
) -> None:
    with pytest.raises(ValidationError, match=error):
        report(finding(), (), (), **summary)


def test_state_references_review_items_by_decision_id() -> None:
    assert "review_decision_ids" in WorkflowState.__required_keys__
    assert "review_item_ids" not in WorkflowState.__required_keys__


def test_evidence_fixture_rejects_unvalidated_overrides() -> None:
    with pytest.raises(ValidationError):
        make_evidence(source_url="invalid://research.example")


def test_report_rejects_a_collected_conflict_even_if_omitted_from_decision() -> None:
    claim = finding()
    direct = make_evidence()
    conflict = make_evidence(
        evidence_id="e2", excerpt="It is false that Example Company uses Service A."
    )
    with pytest.raises(ValidationError, match="confirmation gate"):
        report(claim, (direct, conflict), (decision(claim),))


def test_report_retains_original_confirmation_and_accepts_later_demotion() -> None:
    claim = finding()
    direct = make_evidence()
    conflict = make_evidence(
        evidence_id="e2", excerpt="It is false that Example Company uses Service A."
    )
    original = decision(claim)
    revised = decision(
        claim,
        decision_id="d2",
        revision=2,
        classification="unconfirmed",
        conflicting_evidence_ids=["e2"],
    )
    validated = report(
        claim,
        (direct, conflict),
        (revised, original, original),
        confirmed_count=0,
        unresolved_finding_ids=[claim.finding_id],
    )
    assert validated.summary.confirmed_count == 0
    assert validated.decisions[1].classification is ClassificationStatus.CONFIRMED


def test_report_rejects_current_status_that_does_not_match_evidence() -> None:
    period = TimeScope(start=NOW.date(), end=NOW.date())
    claim = finding(period)
    evidence = make_evidence(
        supported_period=period,
        excerpt=f"On {NOW.date()}, Example Company uses Service A.",
    )
    with pytest.raises(ValidationError, match="current status"):
        report(claim, (evidence,), (decision(claim),))
    validated = report(
        claim, (evidence,), (decision(claim, current_status_unknown=False),)
    )
    assert validated.decisions[0].current_status_unknown is False
