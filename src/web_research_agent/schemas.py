import json
import re
from collections.abc import Sequence
from datetime import UTC, date
from enum import StrEnum
from hashlib import sha256
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from web_research_agent.source_policy import (
    is_permitted_url,
    normalize_hostname,
    normalize_retrieval_url,
    url_hostname,
)

PositiveInt = Annotated[int, Field(strict=True, gt=0)]
NonnegativeInt = Annotated[int, Field(strict=True, ge=0)]
NonemptyText = Annotated[str, Field(min_length=1)]
NonnegativeNumber = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
        revalidate_instances="always",
    )


class ClassificationStatus(StrEnum):
    CONFIRMED = "confirmed"
    UNCONFIRMED = "unconfirmed"
    IRRELEVANT = "irrelevant"


class EvidenceStrength(StrEnum):
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"


class SourceType(StrEnum):
    PRIMARY = "primary"
    SECONDARY = "secondary"
    OTHER = "other"
    UNKNOWN = "unknown"


class ExecutionStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"


class ExportStatus(StrEnum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"


class StopReason(StrEnum):
    QUEUE_EXHAUSTED = "queue_exhausted"
    TARGET_REACHED = "target_reached"
    BUDGET_EXHAUSTED = "budget_exhausted"
    DEADLINE_REACHED = "deadline_reached"
    PROVIDER_FAILURE = "provider_failure"
    SOURCE_POLICY = "source_policy"
    INTERRUPTED = "interrupted"
    FATAL_ERROR = "fatal_error"


class TimeScope(Contract):
    start: date | None = None
    end: date | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.start is None and self.end is None:
            raise ValueError("A time scope needs at least one bound")
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError("Time scope ends before it starts")
        return self


class ModelBudget(Contract):
    max_calls: NonnegativeInt
    input_tokens: PositiveInt
    output_tokens: PositiveInt
    max_output_per_call: PositiveInt

    @model_validator(mode="after")
    def validate_output_limit(self) -> Self:
        if self.max_output_per_call > self.output_tokens:
            raise ValueError("Per-call output allowance exceeds the total allowance")
        return self


class ExecutionBudget(Contract):
    max_candidates: PositiveInt = 20
    max_retrieval_attempts: PositiveInt = 30
    max_retries: NonnegativeInt = 2
    runtime_seconds: PositiveInt = 300
    finalization_seconds: PositiveInt = 30
    cohere: ModelBudget = ModelBudget(
        max_calls=10,
        input_tokens=30_000,
        output_tokens=10_000,
        max_output_per_call=1_024,
    )
    openai: ModelBudget = ModelBudget(
        max_calls=2, input_tokens=6_000, output_tokens=2_000, max_output_per_call=1_024
    )

    @model_validator(mode="after")
    def validate_runtime(self) -> Self:
        if self.finalization_seconds >= self.runtime_seconds:
            raise ValueError("The runtime must leave time for external operations")
        return self


class ResearchRequest(Contract):
    question: NonemptyText
    finding_description: NonemptyText
    permitted_domains: Annotated[tuple[NonemptyText, ...], Field(min_length=1)]
    seed_urls: tuple[NonemptyText, ...] = ()
    temporal_constraint: TimeScope | None = None
    target_confirmed: PositiveInt | None = None
    budget: ExecutionBudget = ExecutionBudget()
    independent_review: bool = False

    @field_validator("permitted_domains")
    @classmethod
    def normalize_domains(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(normalize_hostname(value) for value in values))

    @model_validator(mode="after")
    def validate_seeds(self) -> Self:
        if any(
            url_hostname(url) not in self.permitted_domains for url in self.seed_urls
        ):
            raise ValueError("Seed URL is outside the permitted domains")
        return self


class Candidate(Contract):
    candidate_id: NonemptyText
    url: NonemptyText
    discovery_origin: Literal["seed", "search", "static"]
    referring_url: NonemptyText | None = None

    @field_validator("url")
    @classmethod
    def normalize_url(cls, value: str) -> str:
        return normalize_retrieval_url(value)

    @field_validator("referring_url")
    @classmethod
    def validate_url(cls, value: str | None) -> str | None:
        if value is not None:
            url_hostname(value)
        return value


class Evidence(Contract):
    evidence_id: NonemptyText
    source_url: NonemptyText
    source_type: SourceType
    excerpt: NonemptyText
    extraction_method: NonemptyText
    observed_at: AwareDatetime
    publication_date: str | date | None = None
    supported_period: TimeScope | None = None
    publisher: NonemptyText | None = None
    lineage: NonemptyText | None = None
    explicit: bool = False
    credible: bool = False

    @field_validator("publication_date", mode="before")
    @classmethod
    def validate_publication_date(cls, value: object) -> object:
        if value is None or type(value) is date:
            return value
        if not isinstance(value, str) or not re.fullmatch(
            r"[0-9]{4}(?:-[0-9]{2}(?:-[0-9]{2})?)?", value
        ):
            raise ValueError("Publication date must be YYYY, YYYY-MM, or YYYY-MM-DD")
        # Check the calendar without storing invented month or day values.
        date.fromisoformat(value + {4: "-01-01", 7: "-01", 10: ""}[len(value)])
        return value

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: str) -> str:
        url_hostname(value)
        return value

    @field_validator("observed_at")
    @classmethod
    def normalize_observation_time(cls, value: AwareDatetime) -> AwareDatetime:
        return value.astimezone(UTC)


class Finding(Contract):
    finding_id: str = ""
    canonical_subject: NonemptyText
    predicate: NonemptyText
    claim_object: NonemptyText
    supported_time_scope: TimeScope | None = None

    @model_validator(mode="after")
    def assign_identity(self) -> Self:
        scope = self.supported_time_scope
        fields = [
            self.canonical_subject,
            self.predicate,
            self.claim_object,
            scope.start.isoformat() if scope and scope.start else None,
            scope.end.isoformat() if scope and scope.end else None,
        ]
        expected_id = sha256(
            json.dumps(fields, ensure_ascii=False).encode()
        ).hexdigest()
        if self.finding_id and self.finding_id != expected_id:
            raise ValueError("Finding ID does not match its structured identity")
        object.__setattr__(self, "finding_id", expected_id)
        return self


class ModelAssessment(Contract):
    assessment_id: NonemptyText
    provider: Literal["cohere", "openai"]
    model: NonemptyText
    prompt_version: NonemptyText
    proposed_classification: ClassificationStatus | None = None
    rationale: NonemptyText
    cited_evidence_ids: tuple[NonemptyText, ...] = ()


class FindingDecision(Contract):
    decision_id: NonemptyText
    run_id: NonemptyText
    finding_id: NonemptyText
    revision: PositiveInt
    classification: ClassificationStatus
    evidence_strength: EvidenceStrength | None = None
    supporting_evidence_ids: tuple[NonemptyText, ...] = ()
    conflicting_evidence_ids: tuple[NonemptyText, ...] = ()
    contextual_evidence_ids: tuple[NonemptyText, ...] = ()
    rationale: NonemptyText
    limitations: tuple[NonemptyText, ...] = ()
    current_status_unknown: bool = True
    assessment_ids: tuple[NonemptyText, ...] = ()

    @model_validator(mode="after")
    def validate_confirmation(self) -> Self:
        if self.classification is ClassificationStatus.CONFIRMED and (
            self.evidence_strength
            not in {EvidenceStrength.MODERATE, EvidenceStrength.STRONG}
            or not self.supporting_evidence_ids
            or self.conflicting_evidence_ids
        ):
            raise ValueError(
                "Confirmation requires admissible support without material conflict"
            )
        return self


def latest_decisions(
    run_id: str, decisions: Sequence[FindingDecision]
) -> dict[str, FindingDecision]:
    latest: dict[str, FindingDecision] = {}
    revisions: dict[tuple[str, int], FindingDecision] = {}
    for decision in decisions:
        if decision.run_id != run_id:
            continue
        key = (decision.finding_id, decision.revision)
        previous = revisions.setdefault(key, decision)
        if previous != decision:
            raise ValueError("Conflicting decisions share the same revision key")
        current = latest.get(decision.finding_id)
        if current is None or decision.revision > current.revision:
            latest[decision.finding_id] = decision
    return latest


class ReviewItem(Contract):
    run_id: NonemptyText
    finding_id: NonemptyText
    decision_id: NonemptyText
    claim: NonemptyText
    supporting_evidence_ids: tuple[NonemptyText, ...] = ()
    conflicting_evidence_ids: tuple[NonemptyText, ...] = ()
    uncertainty_reason: NonemptyText
    assessment_ids: tuple[NonemptyText, ...] = ()
    suggested_next_step: NonemptyText


class ProviderUsage(Contract):
    attempts: NonnegativeInt = 0
    retries: NonnegativeInt = 0
    input_tokens: NonnegativeInt | None = None
    output_tokens: NonnegativeInt | None = None
    reasoning_tokens: NonnegativeInt | None = None
    usage_estimated: bool = False
    missing_usage: bool = False
    latency_seconds: NonnegativeNumber | None = None
    cost_usd: NonnegativeNumber | None = None
    cost_kind: Literal["measured", "estimated"] | None = None


class UsageMetrics(Contract):
    firecrawl: ProviderUsage = ProviderUsage()
    cohere: ProviderUsage = ProviderUsage()
    openai: ProviderUsage = ProviderUsage()


class ExecutionSummary(Contract):
    run_id: NonemptyText
    started_at: AwareDatetime
    ended_at: AwareDatetime
    research_status: ExecutionStatus
    export_status: ExportStatus
    stop_reason: StopReason
    achieved_scope: tuple[NonemptyText, ...] = ()
    candidates_processed: NonnegativeInt = 0
    confirmed_count: NonnegativeInt = 0
    non_exhaustive: bool = False
    unresolved_finding_ids: tuple[NonemptyText, ...] = ()
    issues: tuple[NonemptyText, ...] = ()
    skipped_operations: tuple[NonemptyText, ...] = ()
    usage: UsageMetrics = UsageMetrics()

    @field_validator("started_at", "ended_at")
    @classmethod
    def normalize_execution_time(cls, value: AwareDatetime) -> AwareDatetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_runtime(self) -> Self:
        if self.ended_at < self.started_at:
            raise ValueError("Execution ended before it started")
        if self.research_status is ExecutionStatus.RUNNING:
            raise ValueError("An execution summary requires a terminal research status")
        completed_scope = self.stop_reason in {
            StopReason.TARGET_REACHED,
            StopReason.QUEUE_EXHAUSTED,
        }
        if completed_scope != (self.research_status is ExecutionStatus.COMPLETED):
            raise ValueError("Research status is inconsistent with the stop reason")
        if self.stop_reason is StopReason.TARGET_REACHED and not self.non_exhaustive:
            raise ValueError("Target-based early stops must be marked non-exhaustive")
        return self


class ResearchReport(Contract):
    schema_version: Literal["1.0"] = "1.0"
    request: ResearchRequest
    summary: ExecutionSummary
    findings: tuple[Finding, ...] = ()
    decisions: tuple[FindingDecision, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    assessments: tuple[ModelAssessment, ...] = ()
    review_queue: tuple[ReviewItem, ...] = ()

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        findings = {item.finding_id: item for item in self.findings}
        evidence = {item.evidence_id: item for item in self.evidence}
        assessments = {item.assessment_id for item in self.assessments}
        decisions = {item.decision_id: item for item in self.decisions}
        if (
            len(findings) != len(self.findings)
            or len(evidence) != len(self.evidence)
            or len(assessments) != len(self.assessments)
            or any(decisions[item.decision_id] != item for item in self.decisions)
        ):
            raise ValueError("Report contains duplicate record IDs")
        latest = latest_decisions(self.summary.run_id, self.decisions)
        for assessment in self.assessments:
            if not evidence.keys() >= set(assessment.cited_evidence_ids):
                raise ValueError("Model assessment cites unknown evidence")
        for decision in self.decisions:
            if (
                decision.run_id != self.summary.run_id
                or decision.finding_id not in findings
            ):
                raise ValueError(
                    "Decision belongs to another run or references an unknown finding"
                )
            references = (
                decision.supporting_evidence_ids
                + decision.conflicting_evidence_ids
                + decision.contextual_evidence_ids
            )
            if not evidence.keys() >= set(references) or not assessments.issuperset(
                decision.assessment_ids
            ):
                raise ValueError("Decision references unknown evidence or assessments")
        for item in self.review_queue:
            target = decisions.get(item.decision_id)
            if (
                target is None
                or item.run_id != target.run_id
                or item.finding_id != target.finding_id
                or not set(item.supporting_evidence_ids)
                <= set(target.supporting_evidence_ids)
                or not set(item.conflicting_evidence_ids)
                <= set(target.conflicting_evidence_ids)
                or not assessments.issuperset(item.assessment_ids)
            ):
                raise ValueError(
                    "Review item references an unknown or inconsistent record"
                )
        self._validate_confirmation_and_summary(findings, evidence, latest)
        return self

    def _validate_confirmation_and_summary(
        self,
        findings: dict[str, Finding],
        evidence: dict[str, Evidence],
        latest: dict[str, FindingDecision],
    ) -> None:
        from web_research_agent.evidence_gate import assess_evidence

        domains = self.request.permitted_domains
        as_of = self.summary.ended_at.date()
        usable = False
        for decision in self.decisions:
            is_latest = decision == latest[decision.finding_id]
            cited_ids = (
                decision.supporting_evidence_ids
                + decision.conflicting_evidence_ids
                + decision.contextual_evidence_ids
            )
            cited = tuple(evidence[key] for key in cited_ids)
            if any(not is_permitted_url(item.source_url, domains) for item in cited):
                raise ValueError(
                    "Decision cites evidence outside the permitted source policy"
                )
            verdict = assess_evidence(
                findings[decision.finding_id],
                self.evidence if is_latest else cited,
                domains,
                as_of=as_of,
                request_period=self.request.temporal_constraint,
                supporting_ids=decision.supporting_evidence_ids,
            )
            if decision.classification is ClassificationStatus.CONFIRMED and (
                verdict.classification is not ClassificationStatus.CONFIRMED
                or verdict.strength != decision.evidence_strength
                or not set(decision.supporting_evidence_ids) <= verdict.supporting_ids
            ):
                raise ValueError(
                    "Confirmed decision does not pass the evidence confirmation gate"
                )
            current_status_unknown = (
                decision.classification is not ClassificationStatus.CONFIRMED
                or verdict.current_status_unknown
            )
            if decision.current_status_unknown != current_status_unknown:
                raise ValueError(
                    "Reported current status does not match the cited temporal evidence"
                )
            if is_latest and not verdict.conflicting_ids <= set(
                decision.conflicting_evidence_ids
            ):
                raise ValueError(
                    "Latest decision omits collected material conflicting evidence"
                )
            usable |= bool(cited)
        confirmed = sum(
            item.classification is ClassificationStatus.CONFIRMED
            for item in latest.values()
        )
        unresolved = {
            item.finding_id
            for item in latest.values()
            if item.classification is ClassificationStatus.UNCONFIRMED
        }
        if self.summary.confirmed_count != confirmed:
            raise ValueError("Summary confirmed count does not match latest decisions")
        if set(self.summary.unresolved_finding_ids) != unresolved:
            raise ValueError(
                "Summary unresolved findings do not match latest decisions"
            )
        target = self.request.target_confirmed
        if self.summary.stop_reason is StopReason.TARGET_REACHED and (
            target is None or confirmed < target
        ):
            raise ValueError(
                "Target stop reason requires a satisfied confirmation target"
            )
        if self.summary.research_status is ExecutionStatus.PARTIAL and not usable:
            raise ValueError("Partial research requires usable committed results")
        if self.summary.research_status is ExecutionStatus.FAILED and usable:
            raise ValueError(
                "Research with usable committed results must be partial or completed"
            )
