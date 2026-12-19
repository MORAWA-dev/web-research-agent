import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from hashlib import sha256

from web_research_agent.evidence_gate import assess_evidence, evidence_for_claim
from web_research_agent.schemas import (
    ClaimEvidenceBinding,
    ClassificationStatus,
    Evidence,
    Finding,
    FindingDecision,
    ResearchRequest,
    ReviewItem,
    latest_decisions,
)
from web_research_agent.source_policy import is_permitted_url, normalize_retrieval_url
from web_research_agent.tools.search import FixtureObservation
from web_research_agent.tools.storage import Snapshot, Store


@dataclass(frozen=True)
class Changes:
    findings: tuple[Finding, ...]
    evidence: tuple[Evidence, ...]
    decisions: tuple[FindingDecision, ...]
    reviews: tuple[ReviewItem, ...]
    bindings: tuple[ClaimEvidenceBinding, ...]
    rejected: int


def organize(
    store: Store,
    run_id: str,
    url: str,
    request: ResearchRequest,
    observations: tuple[FixtureObservation, ...],
    as_of: date | datetime,
) -> int:
    evaluation = (
        as_of if isinstance(as_of, datetime) else datetime.combine(as_of, time.max, UTC)
    )
    url = normalize_retrieval_url(url)
    input_key = sha256(
        json.dumps(sorted(item.model_dump_json() for item in observations)).encode()
    ).hexdigest()
    if store.candidate_replayed(run_id, url, input_key):
        return 0
    changes = plan(store.snapshot(run_id), run_id, request, evaluation, observations)
    store.commit_candidate(
        run_id,
        url,
        changes.findings,
        changes.evidence,
        changes.decisions,
        changes.reviews,
        input_key=input_key,
        bindings=changes.bindings,
        evaluated_at=evaluation,
    )
    return changes.rejected


def plan(
    snapshot: Snapshot,
    run_id: str,
    request: ResearchRequest,
    as_of: datetime,
    observations: tuple[FixtureObservation, ...] = (),
) -> Changes:
    latest = latest_decisions(run_id, snapshot.decisions)
    findings = {finding.finding_id: finding for finding in snapshot.findings}
    evidence = {item.evidence_id: item for item in snapshot.evidence}
    observed_by_finding: dict[str, set[str]] = {}
    new_evidence: dict[str, Evidence] = {}
    rejected = 0
    for observation in observations:
        finding, item = observation.finding, observation.evidence
        if item.observed_at > as_of or not is_permitted_url(
            item.source_url, request.permitted_domains
        ):
            rejected += 1
            continue
        if evidence.setdefault(item.evidence_id, item) != item:
            raise sqlite3.IntegrityError(
                "Evidence identifier has inconsistent fixture data"
            )
        findings[finding.finding_id] = finding
        new_evidence[item.evidence_id] = item
        observed_by_finding.setdefault(finding.finding_id, set()).add(item.evidence_id)
    added = tuple(
        ClaimEvidenceBinding(finding_id=finding_id, evidence_id=evidence_id)
        for finding_id, ids in observed_by_finding.items()
        for evidence_id in sorted(ids)
    )
    bindings = snapshot.bindings + added
    all_findings, all_evidence = tuple(findings.values()), tuple(evidence.values())

    decisions: list[FindingDecision] = []
    reviews: list[ReviewItem] = []
    for finding_id, finding in findings.items():
        prior = latest.get(finding_id)
        relevant, supporters = evidence_for_claim(
            finding, all_findings, all_evidence, bindings
        )
        verdict = assess_evidence(
            finding,
            relevant,
            request.permitted_domains,
            as_of=as_of,
            request_period=request.temporal_constraint,
            supporting_ids=supporters,
            request=request,
        )
        cited = set(observed_by_finding.get(finding_id, ()))
        if prior is not None:
            cited.update(prior.supporting_evidence_ids)
            cited.update(prior.conflicting_evidence_ids)
            cited.update(prior.contextual_evidence_ids)
        rationale = {
            ClassificationStatus.IRRELEVANT: "The finding is outside the requested scope.",
            ClassificationStatus.CONFIRMED: "Attributable fixture evidence confirms the structured claim.",
            ClassificationStatus.UNCONFIRMED: (
                "Admissible evidence materially conflicts."
                if verdict.conflicting_ids
                else "Available evidence does not establish the claim."
            ),
        }[verdict.classification]
        revision = 1 if prior is None else prior.revision + 1
        draft = FindingDecision(
            run_id=run_id,
            finding_id=finding_id,
            classification=verdict.classification,
            evidence_strength=verdict.strength,
            supporting_evidence_ids=tuple(sorted(verdict.supporting_ids)),
            conflicting_evidence_ids=tuple(sorted(verdict.conflicting_ids)),
            contextual_evidence_ids=tuple(
                sorted(cited - verdict.supporting_ids - verdict.conflicting_ids)
            ),
            rationale=rationale,
            current_status_unknown=verdict.current_status_unknown,
            decision_id=f"{finding_id}:{revision}",
            revision=revision,
            evaluated_on=as_of.date(),
            evaluated_at=as_of,
        )
        revision_fields = {"decision_id", "revision", "evaluated_on", "evaluated_at"}
        if prior is not None and draft.model_dump(
            exclude=revision_fields
        ) == prior.model_dump(exclude=revision_fields):
            continue
        decisions.append(draft)
        if draft.classification is ClassificationStatus.UNCONFIRMED:
            reviews.append(
                ReviewItem(
                    run_id=run_id,
                    finding_id=finding_id,
                    decision_id=draft.decision_id,
                    claim=f"{finding.canonical_subject} {finding.predicate} {finding.claim_object}",
                    supporting_evidence_ids=draft.supporting_evidence_ids,
                    conflicting_evidence_ids=draft.conflicting_evidence_ids,
                    uncertainty_reason=rationale,
                    suggested_next_step="Find an attributable, in-scope source that resolves the claim.",
                )
            )
    return Changes(
        all_findings,
        tuple(new_evidence.values()),
        tuple(decisions),
        tuple(reviews),
        added,
        rejected,
    )
