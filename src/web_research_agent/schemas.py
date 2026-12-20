import json
import re
from collections.abc import Sequence
from datetime import UTC, date, datetime, time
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
    direct_url,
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
        hide_input_in_errors=True,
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
    TARGET_NOT_MET = "target_not_met_after_reconciliation"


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


class ClaimScope(Contract):
    predicate: NonemptyText
    claim_object: NonemptyText
    canonical_subject: NonemptyText | None = None


HTML_EXTRACTION_METHOD = "direct-html-paragraph-v1"
PLAINTEXT_EXTRACTION_METHOD = "direct-plaintext-literal-context-v1"


class HtmlPublisher(Contract):
    url: NonemptyText
    publisher: NonemptyText

    @field_validator("url")
    @classmethod
    def normalize_source(cls, value: str) -> str:
        return direct_url(value, (url_hostname(value),))


class ResearchRequest(Contract):
    question: NonemptyText
    finding_description: NonemptyText
    permitted_domains: Annotated[tuple[NonemptyText, ...], Field(min_length=1)]
    seed_urls: tuple[NonemptyText, ...] = ()
    temporal_constraint: TimeScope | None = None
    target_confirmed: PositiveInt | None = None
    budget: ExecutionBudget = ExecutionBudget()
    independent_review: bool = False
    claim_scope: ClaimScope | None = None
    html_publishers: tuple[HtmlPublisher, ...] = ()

    def html_publisher(self, url: str) -> str | None:
        return next(
            (source.publisher for source in self.html_publishers if source.url == url),
            None,
        )

    def claim_in_scope(self, finding: "Finding") -> bool | None:
        scope = self.claim_scope
        if scope is None:
            # The original offline fixtures use these literal usage question forms.
            match = re.fullmatch(
                r"(?:Who uses|Which (?:organizations|fictional companies) are documented "
                r"(?:as )?using) (.+)\?",
                self.question,
            )
            if match is None:
                return None
            scope = ClaimScope(predicate="uses", claim_object=match[1])
        return (
            finding.predicate == scope.predicate
            and finding.claim_object == scope.claim_object
            and (
                scope.canonical_subject is None
                or finding.canonical_subject == scope.canonical_subject
            )
        )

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
        if self.html_publishers:
            seeds = {direct_url(url, self.permitted_domains) for url in self.seed_urls}
            sources = {source.url for source in self.html_publishers}
            if len(sources) != len(self.html_publishers) or not sources <= seeds:
                raise ValueError(
                    "Reviewed HTML publishers must name distinct exact HTTPS seeds"
                )
            if self.claim_scope is None or self.claim_scope.canonical_subject is None:
                raise ValueError(
                    "Reviewed HTML publishers require an explicitly scoped subject"
                )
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
    document_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None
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


AdvisoryJudgment = Literal["uncertain", "possibly_irrelevant", "conflicting"]


class ModelAssessment(Contract):
    assessment_id: NonemptyText
    provider: Literal["cohere", "openai"]
    model: NonemptyText
    prompt_version: NonemptyText
    judgment: AdvisoryJudgment | None = None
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
    evaluated_on: date | None = None
    evaluated_at: AwareDatetime | None = None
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
    attempts: NonnegativeInt | None = 0
    retries: NonnegativeInt = 0
    input_tokens: NonnegativeInt | None = None
    output_tokens: NonnegativeInt | None = None
    reasoning_tokens: NonnegativeInt | None = None
    usage_estimated: bool = False
    missing_usage: bool = False
    latency_seconds: NonnegativeNumber | None = None
    cost_usd: NonnegativeNumber | None = None
    cost_kind: Literal["measured", "estimated"] | None = None
    missing_cost: bool = False
    reported_input_tokens: NonnegativeInt | None = None
    reported_output_tokens: NonnegativeInt | None = None
    billed_input_tokens: NonnegativeNumber | None = None
    billed_output_tokens: NonnegativeNumber | None = None
    missing_billed_units: bool = False
    cost_basis: Literal["billed_units", "reconciled_tokens"] | None = None


class UsageMetrics(Contract):
    fixture: ProviderUsage = ProviderUsage()
    firecrawl: ProviderUsage = ProviderUsage()
    direct: ProviderUsage = ProviderUsage()
    cohere: ProviderUsage = ProviderUsage()
    openai: ProviderUsage = ProviderUsage()


class ModelRouteEvent(Contract):
    decision_id: NonemptyText
    provider: Literal["cohere", "openai"]
    model: NonemptyText
    input_reservation: PositiveInt
    attempts: NonnegativeInt
    latency_seconds: NonnegativeNumber
    failure: NonemptyText | None = None
    assessment_id: NonemptyText | None = None


class RetrievalReceipt(Contract):
    candidate_url: NonemptyText
    url: NonemptyText
    observed_at: AwareDatetime
    outcome: Literal["robots", "redirect", "document", "failure"]
    status: Annotated[int, Field(ge=100, le=599)] | None = None
    media_type: Literal["text/plain", "text/html"] | None = None
    content_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None
    content_bytes: NonnegativeInt | None = None
    redirect_to: NonemptyText | None = None
    failure: NonemptyText | None = None
    reused: bool = False
    method: Literal["direct-https-sha256-v1"] = "direct-https-sha256-v1"
    publication_date: date | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        has_body = self.outcome in {"robots", "document"}
        if (
            has_body != (self.content_sha256 is not None)
            or has_body != (self.content_bytes is not None)
            or has_body != (self.media_type is not None)
        ):
            raise ValueError(
                "Retrieval receipt body metadata does not match its outcome"
            )
        if (self.outcome == "failure") != (self.failure is not None) or (
            self.outcome == "redirect"
        ) != (self.redirect_to is not None):
            raise ValueError("Retrieval receipt has inconsistent outcome metadata")
        if self.reused and self.outcome != "document":
            raise ValueError("Only verified document receipts can be reused")
        if self.outcome == "redirect" and self.status not in {301, 302, 303, 307, 308}:
            raise ValueError("Redirect receipt requires a redirect status")
        if has_body and self.status != 200:
            raise ValueError("Retrieval receipt body requires a successful response")
        return self


class ExecutionSummary(Contract):
    run_id: NonemptyText
    trace_id: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")] | None = None
    started_at: AwareDatetime
    ended_at: AwareDatetime
    research_status: ExecutionStatus
    export_status: ExportStatus
    stop_reason: StopReason
    achieved_scope: tuple[NonemptyText, ...] = ()
    unprocessed_scope: tuple[NonemptyText, ...] = ()
    scope_known: bool = True
    candidates_processed: NonnegativeInt = 0
    confirmed_count: NonnegativeInt = 0
    non_exhaustive: bool = False
    unresolved_finding_ids: tuple[NonemptyText, ...] = ()
    issues: tuple[NonemptyText, ...] = ()
    skipped_operations: tuple[NonemptyText, ...] = ()
    usage: UsageMetrics = UsageMetrics()
    model_routing: tuple[ModelRouteEvent, ...] = ()
    retrieval_mode: Literal["fixture", "direct"] = "fixture"
    retrieval_receipts: tuple[RetrievalReceipt, ...] = ()

    @field_validator("started_at", "ended_at")
    @classmethod
    def normalize_execution_time(cls, value: AwareDatetime) -> AwareDatetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_runtime(self) -> Self:
        if self.trace_id is not None and self.trace_id != self.run_id:
            raise ValueError("Trace ID does not match its research run")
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


class ClaimEvidenceBinding(Contract):
    finding_id: NonemptyText
    evidence_id: NonemptyText


class ResearchReport(Contract):
    schema_version: Literal["1.0", "1.1"] = "1.0"
    request: ResearchRequest
    summary: ExecutionSummary
    findings: tuple[Finding, ...] = ()
    decisions: tuple[FindingDecision, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    assessments: tuple[ModelAssessment, ...] = ()
    review_queue: tuple[ReviewItem, ...] = ()
    claim_bindings: tuple[ClaimEvidenceBinding, ...] = ()

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        findings = {item.finding_id: item for item in self.findings}
        evidence = {item.evidence_id: item for item in self.evidence}
        assessments = {item.assessment_id: item for item in self.assessments}
        decisions = {item.decision_id: item for item in self.decisions}
        if (
            len(findings) != len(self.findings)
            or len(evidence) != len(self.evidence)
            or len(assessments) != len(self.assessments)
            or any(decisions[item.decision_id] != item for item in self.decisions)
        ):
            raise ValueError("Report contains duplicate record IDs")
        latest = latest_decisions(self.summary.run_id, self.decisions)
        if self.schema_version == "1.1":
            if any(
                not is_permitted_url(url, self.request.permitted_domains)
                for url in self.summary.achieved_scope + self.summary.unprocessed_scope
            ):
                raise ValueError("Report scope contains a prohibited source URL")
            pairs = {(row.finding_id, row.evidence_id) for row in self.claim_bindings}
            if (
                len(pairs) != len(self.claim_bindings)
                or {evidence_id for _, evidence_id in pairs} != evidence.keys()
                or any(finding_id not in findings for finding_id, _ in pairs)
            ):
                raise ValueError("Evidence bindings do not match the report records")
            if any(item.observed_at > self.summary.ended_at for item in self.evidence):
                raise ValueError("Report contains a future observation")
            if any(
                item.evaluated_at is None
                or not self.summary.started_at
                <= item.evaluated_at
                <= self.summary.ended_at
                for item in self.decisions
            ):
                raise ValueError("Decision evaluation timestamp falls outside the run")
        documents = {
            (
                receipt.url,
                receipt.content_sha256,
                receipt.observed_at,
                receipt.media_type,
            )
            for receipt in self.summary.retrieval_receipts
            if receipt.outcome == "document"
            and receipt.candidate_url in self.summary.achieved_scope
        }
        for extracted in self.evidence:
            if self.summary.retrieval_mode != "direct":
                if extracted.extraction_method == HTML_EXTRACTION_METHOD:
                    raise ValueError("HTML evidence requires a direct retrieval run")
                continue
            if extracted.extraction_method == HTML_EXTRACTION_METHOD:
                if (
                    extracted.source_url,
                    extracted.document_sha256,
                    extracted.observed_at,
                    "text/html",
                ) not in documents:
                    raise ValueError(
                        "HTML evidence requires a matching committed document receipt"
                    )
                if extracted.publisher is not None and (
                    self.request.html_publisher(extracted.source_url)
                    != extracted.publisher
                    or extracted.source_type is not SourceType.PRIMARY
                ):
                    raise ValueError(
                        "HTML publisher is outside the reviewed source binding"
                    )
            elif extracted.extraction_method == PLAINTEXT_EXTRACTION_METHOD:
                if (
                    extracted.publisher is not None
                    or extracted.source_type is not SourceType.UNKNOWN
                    or not any(
                        url == extracted.source_url
                        and timestamp == extracted.observed_at
                        and media == "text/plain"
                        and (
                            extracted.document_sha256 is None
                            or digest == extracted.document_sha256
                        )
                        for url, digest, timestamp, media in documents
                    )
                ):
                    raise ValueError(
                        "Direct plain-text evidence requires an unattributed document receipt"
                    )
            else:
                raise ValueError(
                    "Direct evidence uses an unsupported extraction method"
                )
        for recorded_assessment in self.assessments:
            if not evidence.keys() >= set(recorded_assessment.cited_evidence_ids):
                raise ValueError("Model assessment cites unknown evidence")
        routes = self.summary.model_routing
        route_keys: set[tuple[str, str]] = set()
        linked_ids: set[str] = set()
        advisory_ids: dict[str, set[str]] = {}
        for event in routes:
            key = (event.decision_id, event.provider)
            target = decisions.get(event.decision_id)
            if (
                key in route_keys
                or target is None
                or target.classification is not ClassificationStatus.UNCONFIRMED
                or (event.failure is None) == (event.assessment_id is None)
                or (event.provider == "openai" and not self.request.independent_review)
            ):
                raise ValueError(
                    "Model routing is inconsistent with the decision or outcome"
                )
            route_keys.add(key)
            if event.assessment_id is not None:
                assessment = assessments.get(event.assessment_id)
                if (
                    assessment is None
                    or event.assessment_id in linked_ids
                    or (assessment.provider, assessment.model)
                    != (event.provider, event.model)
                    or assessment.proposed_classification
                    is ClassificationStatus.CONFIRMED
                    or event.attempts == 0
                ):
                    raise ValueError(
                        "Model route references an inconsistent assessment"
                    )
                linked_ids.add(event.assessment_id)
                advisory_ids.setdefault(event.decision_id, set()).add(
                    event.assessment_id
                )
        if routes and linked_ids != assessments.keys():
            raise ValueError("Model assessment is missing a route")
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
            if not evidence.keys() >= set(references) or not assessments.keys() >= set(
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
                or not assessments.keys() >= set(item.assessment_ids)
                or (
                    routes
                    and set(item.assessment_ids)
                    != advisory_ids.get(item.decision_id, set())
                )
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
        from web_research_agent.evidence_gate import assess_evidence, evidence_for_claim

        domains = self.request.permitted_domains
        as_of = self.summary.ended_at.date()
        from web_research_agent.source_policy import direct_url

        for receipt in self.summary.retrieval_receipts:
            if (
                not self.summary.started_at
                <= receipt.observed_at
                <= self.summary.ended_at
            ):
                raise ValueError("Retrieval receipt falls outside the run")
            for url in (receipt.candidate_url, receipt.url, receipt.redirect_to):
                if url is not None and direct_url(url, domains) != url:
                    raise ValueError("Retrieval receipt URL violates source policy")
        if self.summary.retrieval_mode == "direct":
            if not set(self.summary.achieved_scope) <= {
                item.candidate_url
                for item in self.summary.retrieval_receipts
                if item.outcome == "document"
            }:
                raise ValueError("Direct committed scope requires document receipts")
        elif self.summary.retrieval_receipts:
            raise ValueError("Fixture reports cannot contain direct retrieval receipts")
        usable = any(
            receipt.outcome == "document"
            and receipt.candidate_url in self.summary.achieved_scope
            for receipt in self.summary.retrieval_receipts
        )
        for decision in self.decisions:
            is_latest = decision == latest[decision.finding_id]
            decision_date = decision.evaluated_on or as_of
            if not self.summary.started_at.date() <= decision_date <= as_of:
                raise ValueError("Decision evaluation falls outside the run")
            cited_ids = (
                decision.supporting_evidence_ids
                + decision.conflicting_evidence_ids
                + decision.contextual_evidence_ids
            )
            cited = tuple(evidence[key] for key in cited_ids)
            finding = findings[decision.finding_id]
            observations = self.evidence if is_latest else cited
            strict = self.schema_version == "1.1"
            supporters = set(decision.supporting_evidence_ids)
            if strict:
                observations, bound = evidence_for_claim(
                    finding, tuple(findings.values()), observations, self.claim_bindings
                )
                if not set(
                    decision.supporting_evidence_ids + decision.contextual_evidence_ids
                ) <= bound or not set(decision.conflicting_evidence_ids) <= {
                    item.evidence_id for item in observations
                }:
                    raise ValueError(
                        "Decision references evidence outside its structured claim binding"
                    )
                supporters &= bound
            if any(not is_permitted_url(item.source_url, domains) for item in cited):
                raise ValueError(
                    "Decision cites evidence outside the permitted source policy"
                )
            verdict = assess_evidence(
                finding,
                observations,
                domains,
                as_of=self.summary.ended_at
                if is_latest
                else (
                    decision.evaluated_at
                    or min(
                        self.summary.ended_at,
                        datetime.combine(decision_date, time.max, UTC),
                    )
                ),
                request_period=self.request.temporal_constraint,
                supporting_ids=supporters,
                request=self.request if strict else None,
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
