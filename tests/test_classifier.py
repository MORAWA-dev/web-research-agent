from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from web_research_agent.nodes.classifier import assess_evidence
from web_research_agent.schemas import Evidence, Finding, TimeScope

HOSTS = ("research.example", "directory.example")
CLAIM = Finding(
    canonical_subject="Example Company", predicate="uses", claim_object="Service A"
)
STATEMENT = "Example Company uses Service A"
YEAR = TimeScope(start=date(2023, 1, 1), end=date(2023, 12, 31))
OBSERVED = datetime(2026, 12, 19, tzinfo=UTC)


def _observation(**overrides: object) -> Evidence:
    return Evidence.model_validate(
        {
            "evidence_id": "e1",
            "source_url": "https://research.example/case-study",
            "source_type": "primary",
            "excerpt": f"{STATEMENT}.",
            "extraction_method": "fixture",
            "observed_at": OBSERVED,
            "publisher": "Example Company",
            **overrides,
        }
    )


@pytest.mark.parametrize(
    ("excerpt", "status", "strength"),
    [
        (STATEMENT, "confirmed", "strong"),
        ("Example Company may use Service A", "unconfirmed", "weak"),
        ("Another Company uses Service B", "unconfirmed", None),
    ],
)
def test_literal_first_party_evidence(
    excerpt: str, status: str, strength: str | None
) -> None:
    result = assess_evidence(CLAIM, (_observation(excerpt=excerpt),), HOSTS)
    assert (result.classification, result.strength) == (status, strength)
    assert result.current_status_unknown


@pytest.mark.parametrize(
    ("second_source", "status"),
    [
        ({}, "confirmed"),
        ({"lineage": "view-a"}, "unconfirmed"),
        ({"lineage": " VIEW-A "}, "unconfirmed"),
        ({"lineage": None}, "unconfirmed"),
        (
            {"source_url": "https://RESEARCH.example:443/case-study#summary"},
            "unconfirmed",
        ),
        ({"excerpt": f"{STATEMENT}."}, "unconfirmed"),
    ],
)
def test_second_source_must_affirm_distinct_direct_observation(
    second_source: dict[str, object], status: str
) -> None:
    first = _observation(
        source_type="secondary",
        publisher="Directory A",
        excerpt=f"Directory A independently observed: {STATEMENT}.",
        lineage="view-a",
        credible=True,
    )
    second = _observation(
        **{
            "evidence_id": "e2",
            "source_type": "secondary",
            "source_url": "https://directory.example/record",
            "publisher": "Directory B",
            "excerpt": f"Directory B independently observed: {STATEMENT}.",
            "lineage": "view-b",
            "credible": True,
            **second_source,
        }
    )
    verdict = assess_evidence(CLAIM, (first, second), HOSTS)
    assert verdict.classification == status
    assert verdict.strength == "moderate"
    assert assess_evidence(CLAIM, (first,), HOSTS).classification == "unconfirmed"


def test_dated_claim_can_be_confirmed_but_current_status_stays_unknown() -> None:
    claim = Finding(
        canonical_subject="Example Company",
        predicate="uses",
        claim_object="Service A",
        supported_time_scope=YEAR,
    )
    evidence = _observation(
        supported_period=YEAR,
        excerpt=f"From 2023-01-01 through 2023-12-31, {STATEMENT}.",
    )
    historical = assess_evidence(claim, (evidence,), HOSTS, as_of=OBSERVED.date())
    assert historical.classification == "confirmed"
    assert historical.current_status_unknown
    assert assess_evidence(CLAIM, (evidence,), HOSTS).classification == "unconfirmed"


def test_date_metadata_without_literal_temporal_support_is_insufficient() -> None:
    claim = Finding(
        canonical_subject="Example Company",
        predicate="uses",
        claim_object="Service A",
        supported_time_scope=YEAR,
    )
    verdict = assess_evidence(claim, (_observation(supported_period=YEAR),), HOSTS)
    assert verdict.classification == "unconfirmed"


def test_explicit_current_day_evidence_can_establish_current_status() -> None:
    day = OBSERVED.date()
    period = TimeScope(start=day, end=day)
    claim = Finding(
        canonical_subject="Example Company",
        predicate="uses",
        claim_object="Service A",
        supported_time_scope=period,
    )
    evidence = _observation(supported_period=period, excerpt=f"On {day}, {STATEMENT}.")
    result = assess_evidence(claim, (evidence,), HOSTS, as_of=day)
    assert result.classification == "confirmed"
    assert result.current_status_unknown is False


def test_material_conflict_is_found_even_outside_selected_support() -> None:
    contradiction = _observation(
        evidence_id="e2", excerpt=f"It is false that {STATEMENT}."
    )
    verdict = assess_evidence(
        CLAIM, (_observation(), contradiction), HOSTS, supporting_ids=("e1",)
    )
    assert verdict.classification == "unconfirmed"
    assert verdict.conflicting_ids == {"e2"}


def test_empty_evidence_is_unconfirmed() -> None:
    assert assess_evidence(CLAIM, (), HOSTS).classification == "unconfirmed"


def test_observation_is_utc_and_timestamp_must_be_aware() -> None:
    from pydantic import ValidationError

    from web_research_agent.schemas import Evidence

    row = {
        "evidence_id": "e1",
        "source_url": "https://research.example",
        "source_type": "primary",
        "excerpt": "A statement",
        "extraction_method": "fixture",
    }
    with pytest.raises(ValidationError):
        Evidence.model_validate({**row, "observed_at": "2026-12-19T12:00:00"})
    offset = datetime(2026, 12, 19, 12, tzinfo=timezone(timedelta(hours=1)))
    item = Evidence.model_validate({**row, "observed_at": offset})
    assert item.observed_at.isoformat() == "2026-12-19T11:00:00+00:00"


@pytest.mark.parametrize("published", ["2024", "2024-03", "2024-03-05"])
def test_publication_date_preserves_source_precision(published: str) -> None:
    from web_research_agent.schemas import Evidence

    evidence = Evidence.model_validate(
        {
            "evidence_id": "e1",
            "source_url": "https://research.example/record",
            "source_type": "primary",
            "excerpt": "Documented use",
            "extraction_method": "fixture",
            "observed_at": "2026-12-19T12:00:00Z",
            "publication_date": published,
        }
    )
    assert evidence.model_dump(mode="json")["publication_date"] == published
    assert evidence.supported_period is None


def test_confirmation_cannot_extend_outside_requested_temporal_window() -> None:
    claim = Finding(
        canonical_subject="Example Company",
        predicate="uses",
        claim_object="Service A",
        supported_time_scope=YEAR,
    )
    evidence = _observation(
        supported_period=YEAR,
        excerpt=f"From 2023-01-01 through 2023-12-31, {STATEMENT}.",
    )
    request_period = TimeScope(start=date(2023, 7, 1))
    verdict = assess_evidence(claim, (evidence,), HOSTS, request_period=request_period)
    assert verdict.classification == "unconfirmed"
