from collections.abc import Collection, Sequence
from datetime import UTC, date, datetime
from itertools import combinations
from typing import NamedTuple

from web_research_agent.schemas import (
    HTML_EXTRACTION_METHOD,
    ClaimEvidenceBinding,
    ClassificationStatus,
    Evidence,
    EvidenceStrength,
    Finding,
    ResearchRequest,
    SourceType,
    TimeScope,
)
from web_research_agent.source_policy import is_permitted_url, normalize_retrieval_url


class EvidenceVerdict(NamedTuple):
    classification: ClassificationStatus
    strength: EvidenceStrength | None
    current_status_unknown: bool
    conflicting_ids: frozenset[str]
    supporting_ids: frozenset[str]


def evidence_for_claim(
    claim: Finding,
    findings: Sequence[Finding],
    evidence: Sequence[Evidence],
    bindings: Sequence[ClaimEvidenceBinding],
) -> tuple[tuple[Evidence, ...], set[str]]:
    identity = (claim.canonical_subject, claim.predicate, claim.claim_object)
    related = {
        item.finding_id
        for item in findings
        if (item.canonical_subject, item.predicate, item.claim_object) == identity
    }
    relevant = {item.evidence_id for item in bindings if item.finding_id in related}
    supporting = {
        item.evidence_id for item in bindings if item.finding_id == claim.finding_id
    }
    return tuple(item for item in evidence if item.evidence_id in relevant), supporting


def _dated(statement: str, period: TimeScope | None) -> str | None:
    if period is None or period.start is None or period.end is None:
        return None
    if period.start == period.end:
        return f"On {period.start}, {statement}"
    return f"From {period.start} through {period.end}, {statement}"


def _overlaps(first: TimeScope | None, second: TimeScope | None) -> bool:
    if first is None or second is None:
        return True
    return not (
        (
            first.end is not None
            and second.start is not None
            and first.end < second.start
        )
        or (
            second.end is not None
            and first.start is not None
            and second.end < first.start
        )
    )


def _covers(supported: TimeScope | None, required: TimeScope | None) -> bool:
    if required is None:
        return supported is None
    return (
        supported is not None
        and supported.start is not None
        and supported.end is not None
        and required.start is not None
        and required.end is not None
        and supported.start <= required.start <= required.end <= supported.end
    )


def _within_request(claim: TimeScope | None, request: TimeScope | None) -> bool:
    return request is None or (
        claim is not None
        and claim.start is not None
        and claim.end is not None
        and (request.start is None or request.start <= claim.start)
        and (request.end is None or claim.end <= request.end)
    )


def _independent(first: Evidence, second: Evidence) -> bool:
    # Called only for sources whose excerpts explicitly attest to independent observation.
    return (
        " ".join((first.publisher or "").casefold().split())
        != " ".join((second.publisher or "").casefold().split())
        and " ".join((first.lineage or "").casefold().split())
        != " ".join((second.lineage or "").casefold().split())
        and first.evidence_id != second.evidence_id
        and normalize_retrieval_url(first.source_url)
        != normalize_retrieval_url(second.source_url)
    )


def assess_evidence(
    claim: Finding,
    evidence: Sequence[Evidence],
    permitted_domains: Collection[str],
    *,
    as_of: date | datetime | None = None,
    request_period: TimeScope | None = None,
    supporting_ids: Collection[str] | None = None,
    request: ResearchRequest | None = None,
) -> EvidenceVerdict:
    """Verify a bounded set of literal, attributable assertions.

    A dated assertion must state its period in the excerpt. Interpretations that
    need paraphrase, inference, or ambiguous attribution require human review.
    Passing supporting_ids limits which citations can prove the claim, while all
    admissible evidence is still checked for conflicts.
    """
    instant = as_of if isinstance(as_of, datetime) else None
    if instant is not None:
        if instant.utcoffset() is None:
            raise ValueError("Evidence evaluation timestamp must be timezone-aware")
        instant = instant.astimezone(UTC)
    evaluation_day = instant.date() if instant is not None else as_of
    if request is not None:
        relevant = request.claim_in_scope(claim)
        if relevant is not True:
            return EvidenceVerdict(
                ClassificationStatus.IRRELEVANT
                if relevant is False
                else ClassificationStatus.UNCONFIRMED,
                None,
                True,
                frozenset(),
                frozenset(),
            )
    statement = " ".join(
        f"{claim.canonical_subject} {claim.predicate} {claim.claim_object}".split()
    )
    claim_period = claim.supported_time_scope
    if not _overlaps(claim_period, request_period):
        return EvidenceVerdict(
            ClassificationStatus.IRRELEVANT, None, True, frozenset(), frozenset()
        )
    primary = False
    independent: list[Evidence] = []
    conflicts: set[str] = set()
    supporters: set[str] = set()
    weak = moderate = unresolved = False

    for item in evidence:
        if (
            not is_permitted_url(item.source_url, permitted_domains)
            or not item.publisher
        ):
            continue
        if instant is not None and item.observed_at > instant:
            continue
        if (
            instant is None
            and evaluation_day is not None
            and item.observed_at.date() > evaluation_day
        ):
            continue
        reviewed_html = (
            item.extraction_method == HTML_EXTRACTION_METHOD
            and request is not None
            and item.document_sha256 is not None
            and request.html_publisher(item.source_url) == item.publisher
            and item.source_type is SourceType.PRIMARY
        )
        if item.extraction_method == HTML_EXTRACTION_METHOD and not reviewed_html:
            continue
        subject = " ".join(claim.canonical_subject.split())
        excerpt = " ".join(item.excerpt.split()).removesuffix(".")
        publisher = " ".join(item.publisher.split())
        direct_prefix = f"{publisher} directly observed: "
        independent_prefix = f"{publisher} independently observed: "
        attributed_direct = excerpt.startswith(direct_prefix)
        attributed_independent = excerpt.startswith(independent_prefix)
        if attributed_direct:
            excerpt = excerpt.removeprefix(direct_prefix)
        elif attributed_independent:
            excerpt = excerpt.removeprefix(independent_prefix)

        negative = f"It is false that {statement}"
        dated_negative = _dated(negative, item.supported_period)
        if excerpt == negative or (
            excerpt == dated_negative and _overlaps(item.supported_period, claim_period)
        ):
            conflicts.add(item.evidence_id)
            continue
        if dated_negative is not None and excerpt == dated_negative:
            continue

        dated_positive = _dated(statement, item.supported_period)
        literal = excerpt == statement or excerpt == dated_positive
        if not literal:
            # A claim-specific passage with an unclear stance cannot settle the claim.
            if subject in excerpt and " ".join(claim.claim_object.split()) in excerpt:
                unresolved = True
            continue

        period = item.supported_period if excerpt == dated_positive else None
        if supporting_ids is not None and item.evidence_id not in supporting_ids:
            continue
        if (
            not _covers(period, claim_period)
            or (item.supported_period is not None and period is None)
            or (
                period is not None
                and period.end is not None
                and period.end > item.observed_at.date()
            )
        ):
            weak = True
            continue
        if item.source_type is SourceType.PRIMARY and (
            reviewed_html
            or attributed_direct
            or (publisher == subject and not attributed_independent)
        ):
            primary = True
            supporters.add(item.evidence_id)
        elif item.source_type is SourceType.SECONDARY and item.credible:
            moderate = True
            supporters.add(item.evidence_id)
            if attributed_independent and item.lineage:
                independent.append(item)
        else:
            weak = True

    corroborated = any(
        _independent(first, second) for first, second in combinations(independent, 2)
    )
    strength = (
        EvidenceStrength.STRONG
        if primary
        else EvidenceStrength.MODERATE
        if moderate
        else EvidenceStrength.WEAK
        if weak or unresolved or conflicts
        else None
    )
    if (
        conflicts
        or unresolved
        or not (primary or corroborated)
        or not _within_request(claim_period, request_period)
    ):
        return EvidenceVerdict(
            ClassificationStatus.UNCONFIRMED,
            strength,
            True,
            frozenset(conflicts),
            frozenset(supporters),
        )

    current = (
        evaluation_day is not None
        and claim_period is not None
        and claim_period.start is not None
        and claim_period.end is not None
        and claim_period.start <= evaluation_day <= claim_period.end
    )
    return EvidenceVerdict(
        ClassificationStatus.CONFIRMED,
        strength,
        not current,
        frozenset(),
        frozenset(supporters),
    )
