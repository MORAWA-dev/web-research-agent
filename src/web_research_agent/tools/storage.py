import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

from pydantic import AwareDatetime

from web_research_agent.schemas import (
    ClaimEvidenceBinding,
    ClassificationStatus,
    Contract,
    Evidence,
    ExecutionStatus,
    ExecutionSummary,
    ExportStatus,
    Finding,
    FindingDecision,
    ModelAssessment,
    ModelRouteEvent,
    NonnegativeInt,
    ProviderUsage,
    ResearchReport,
    ResearchRequest,
    RetrievalReceipt,
    ReviewItem,
    StopReason,
    UsageMetrics,
    latest_decisions,
)
from web_research_agent.source_policy import normalize_retrieval_url

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    request TEXT NOT NULL,
    started_at TEXT NOT NULL,
    summary TEXT
);
CREATE TABLE IF NOT EXISTS findings (
    finding_id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS observations (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    evidence_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (run_id, evidence_id)
);
CREATE TABLE IF NOT EXISTS decisions (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    decision_id TEXT NOT NULL,
    finding_id TEXT NOT NULL REFERENCES findings(finding_id),
    revision INTEGER NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (run_id, decision_id),
    UNIQUE (run_id, finding_id, revision)
);
CREATE TABLE IF NOT EXISTS decision_evidence (
    run_id TEXT NOT NULL,
    decision_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('supporting', 'conflicting', 'contextual')),
    PRIMARY KEY (run_id, decision_id, evidence_id, role),
    FOREIGN KEY (run_id, decision_id) REFERENCES decisions(run_id, decision_id),
    FOREIGN KEY (run_id, evidence_id) REFERENCES observations(run_id, evidence_id)
);
CREATE TABLE IF NOT EXISTS reviews (
    run_id TEXT NOT NULL,
    decision_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (run_id, decision_id),
    FOREIGN KEY (run_id, decision_id) REFERENCES decisions(run_id, decision_id)
);
CREATE TABLE IF NOT EXISTS candidate_commits (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    url TEXT NOT NULL,
    receipt TEXT NOT NULL,
    PRIMARY KEY (run_id, url)
);
CREATE TABLE IF NOT EXISTS claim_evidence (
    run_id TEXT NOT NULL,
    finding_id TEXT NOT NULL REFERENCES findings(finding_id),
    evidence_id TEXT NOT NULL,
    PRIMARY KEY (run_id, finding_id, evidence_id),
    FOREIGN KEY (run_id, evidence_id) REFERENCES observations(run_id, evidence_id)
);
CREATE TABLE IF NOT EXISTS run_progress (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
    payload TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Snapshot:
    findings: tuple[Finding, ...]
    evidence: tuple[Evidence, ...]
    decisions: tuple[FindingDecision, ...]
    reviews: tuple[ReviewItem, ...]
    scope: tuple[str, ...]
    bindings: tuple[ClaimEvidenceBinding, ...]


class RunProgress(Contract):
    trace_id: str | None = None
    evaluated_at: AwareDatetime
    queue: tuple[str, ...] | None = None
    attempts: NonnegativeInt | None = 0
    truncated: bool = False
    fixture_usage: ProviderUsage | None = None
    direct_usage: ProviderUsage = ProviderUsage()
    retrieval_mode: Literal["fixture", "direct"] = "fixture"
    retrieval_receipts: tuple[RetrievalReceipt, ...] = ()
    cohere_usage: ProviderUsage = ProviderUsage()
    openai_usage: ProviderUsage = ProviderUsage()
    model_routing: tuple[ModelRouteEvent, ...] = ()
    assessments: tuple[ModelAssessment, ...] = ()


def summarize(
    run_id: str,
    request: ResearchRequest,
    started_at: datetime,
    ended_at: datetime,
    snapshot: Snapshot,
    progress: RunProgress,
    reason: StopReason,
    issues: tuple[str, ...] = (),
    skipped: tuple[str, ...] = (),
) -> ExecutionSummary:
    latest = latest_decisions(run_id, snapshot.decisions)
    usable = any(
        item.supporting_evidence_ids
        or item.conflicting_evidence_ids
        or item.contextual_evidence_ids
        for item in latest.values()
    )
    usable |= any(
        receipt.outcome == "document" and receipt.candidate_url in snapshot.scope
        for receipt in progress.retrieval_receipts
    )
    confirmed = sum(
        item.classification is ClassificationStatus.CONFIRMED
        for item in latest.values()
    )
    if reason is StopReason.TARGET_REACHED and (
        request.target_confirmed is None or confirmed < request.target_confirmed
    ):
        reason = StopReason.TARGET_NOT_MET
        issues += (
            "Final reconciliation no longer supports the requested confirmation target.",
        )
    status = (
        ExecutionStatus.COMPLETED
        if reason in {StopReason.QUEUE_EXHAUSTED, StopReason.TARGET_REACHED}
        else ExecutionStatus.PARTIAL
        if usable
        else ExecutionStatus.FAILED
    )
    if (
        progress.queue is not None
        and progress.queue[: len(snapshot.scope)] != snapshot.scope
    ):
        raise sqlite3.IntegrityError(
            "Committed scope does not match the discovered queue"
        )
    if reason is StopReason.QUEUE_EXHAUSTED and (
        progress.queue != snapshot.scope or progress.truncated
    ):
        raise sqlite3.IntegrityError(
            "Queue exhaustion requires committed coverage of the discovered scope"
        )
    return ExecutionSummary(
        run_id=run_id,
        started_at=started_at,
        ended_at=ended_at,
        research_status=status,
        export_status=ExportStatus.PENDING,
        stop_reason=reason,
        achieved_scope=snapshot.scope,
        unprocessed_scope=()
        if progress.queue is None
        else progress.queue[len(snapshot.scope) :],
        scope_known=progress.queue is not None and not progress.truncated,
        candidates_processed=len(snapshot.scope),
        confirmed_count=confirmed,
        non_exhaustive=reason is not StopReason.QUEUE_EXHAUSTED,
        unresolved_finding_ids=tuple(
            key
            for key, item in latest.items()
            if item.classification is ClassificationStatus.UNCONFIRMED
        ),
        issues=issues,
        skipped_operations=skipped,
        usage=UsageMetrics(
            fixture=progress.fixture_usage
            or ProviderUsage(
                attempts=progress.attempts,
                missing_usage=progress.attempts is None,
            ),
            direct=progress.direct_usage,
            cohere=progress.cohere_usage,
            openai=progress.openai_usage,
        ),
        model_routing=progress.model_routing,
        retrieval_mode=progress.retrieval_mode,
        retrieval_receipts=progress.retrieval_receipts,
        trace_id=progress.trace_id,
    )


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.connection = sqlite3.connect(path)
        try:
            self.connection.execute("PRAGMA foreign_keys = ON")
            self.connection.executescript(_SCHEMA)
        except sqlite3.Error:
            self.connection.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.connection.close()

    def start(
        self,
        run_id: str,
        request: ResearchRequest,
        started_at: datetime,
        *,
        trace_id: str | None = None,
        retrieval_mode: Literal["fixture", "direct"] = "fixture",
    ) -> None:
        with self.connection:
            self._write(
                "INSERT INTO runs (run_id, request, started_at) VALUES (?, ?, ?)",
                (run_id, request.model_dump_json(), started_at.isoformat()),
            )
            self._write(
                "INSERT INTO run_progress VALUES (?, ?)",
                (
                    run_id,
                    RunProgress(
                        evaluated_at=started_at,
                        trace_id=trace_id,
                        retrieval_mode=retrieval_mode,
                    ).model_dump_json(),
                ),
            )

    def _write(self, sql: str, parameters: tuple[object, ...]) -> None:
        if self.connection.execute(sql, parameters).rowcount != 1:
            raise sqlite3.IntegrityError(
                "Required execution write did not affect one record"
            )

    def _require_running(self, run_id: str) -> None:
        row = self.connection.execute(
            "SELECT summary FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None or row[0] is not None:
            raise sqlite3.IntegrityError("Research writes require a running run")

    def progress(self, run_id: str) -> RunProgress:
        row = self.connection.execute(
            "SELECT payload FROM run_progress WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise LookupError("Run progress is unavailable")
        return RunProgress.model_validate_json(row[0])

    def record_progress(self, run_id: str, progress: RunProgress) -> None:
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            self._require_running(run_id)
            self._write(
                "UPDATE run_progress SET payload = ? WHERE run_id = ?",
                (progress.model_dump_json(), run_id),
            )

    def candidate_replayed(self, run_id: str, url: str, input_key: str) -> bool:
        existing = self._receipt(run_id, url)
        if existing is None:
            return False
        if existing.get("input") != input_key:
            raise sqlite3.IntegrityError(
                "Candidate replay differs from committed input"
            )
        return True

    def _receipt(self, run_id: str, url: str) -> dict[str, str] | None:
        row = self.connection.execute(
            "SELECT receipt FROM candidate_commits WHERE run_id = ? AND url = ?",
            (run_id, url),
        ).fetchone()
        if row is None:
            return None
        payload = json.loads(row[0])
        if not isinstance(payload, dict):
            raise sqlite3.IntegrityError(
                "Candidate receipt uses an unsupported version"
            )
        return {str(key): str(value) for key, value in payload.items()}

    def commit_candidate(
        self,
        run_id: str,
        url: str,
        findings: Sequence[Finding],
        evidence: Sequence[Evidence],
        decisions: Sequence[FindingDecision],
        reviews: Sequence[ReviewItem],
        *,
        input_key: str | None = None,
        bindings: Sequence[ClaimEvidenceBinding] = (),
        evaluated_at: datetime | None = None,
    ) -> None:
        url = normalize_retrieval_url(url)
        writes = sha256(
            json.dumps(
                [
                    sorted(item.model_dump_json() for item in group)
                    for group in (findings, evidence, decisions, reviews)
                ]
            ).encode()
        ).hexdigest()
        receipt = json.dumps({"input": input_key or "", "writes": writes})
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            previous = self._receipt(run_id, url)
            if previous is not None:
                if previous["input" if input_key is not None else "writes"] != (
                    input_key or writes
                ):
                    raise sqlite3.IntegrityError(
                        "Candidate replay differs from committed write"
                    )
                return
            self._require_running(run_id)
            for finding in findings:
                payload = finding.model_dump_json()
                self.connection.execute(
                    "INSERT INTO findings VALUES (?, ?) ON CONFLICT DO NOTHING",
                    (finding.finding_id, payload),
                )
                existing = self.connection.execute(
                    "SELECT payload FROM findings WHERE finding_id = ?",
                    (finding.finding_id,),
                ).fetchone()
                if existing is None or existing[0] != payload:
                    raise sqlite3.IntegrityError("Finding identity collision")
            for item in evidence:
                payload = item.model_dump_json()
                self.connection.execute(
                    "INSERT INTO observations VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
                    (run_id, item.evidence_id, payload),
                )
                existing = self.connection.execute(
                    "SELECT payload FROM observations WHERE run_id = ? AND evidence_id = ?",
                    (run_id, item.evidence_id),
                ).fetchone()
                if existing is None or existing[0] != payload:
                    raise sqlite3.IntegrityError("Evidence identity collision")
            for binding in bindings:
                identity = (run_id, binding.finding_id, binding.evidence_id)
                if (
                    self.connection.execute(
                        "SELECT 1 FROM claim_evidence WHERE run_id = ? AND finding_id = ? AND evidence_id = ?",
                        identity,
                    ).fetchone()
                    is None
                ):
                    self._write("INSERT INTO claim_evidence VALUES (?, ?, ?)", identity)
            self._insert_revisions(run_id, decisions, reviews)
            self._write(
                "INSERT INTO candidate_commits VALUES (?, ?, ?)", (run_id, url, receipt)
            )
            if evaluated_at is not None:
                progress = RunProgress.model_validate(
                    {
                        **self.progress(run_id).model_dump(),
                        "evaluated_at": evaluated_at,
                    }
                )
                self._write(
                    "UPDATE run_progress SET payload = ? WHERE run_id = ?",
                    (progress.model_dump_json(), run_id),
                )

            if self._receipt(run_id, url) != json.loads(receipt):
                raise sqlite3.IntegrityError(
                    "Required candidate receipt is missing or differs"
                )

    def commit_revisions(
        self,
        run_id: str,
        decisions: Sequence[FindingDecision],
        reviews: Sequence[ReviewItem],
    ) -> None:
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            self._require_running(run_id)
            self._insert_revisions(run_id, decisions, reviews)

    def _insert_revisions(
        self,
        run_id: str,
        decisions: Sequence[FindingDecision],
        reviews: Sequence[ReviewItem],
    ) -> None:
        for decision in decisions:
            self._insert_decision(run_id, decision)
        for review in reviews:
            if review.run_id != run_id:
                raise sqlite3.IntegrityError("Review belongs to a different run")
            self._write(
                "INSERT INTO reviews VALUES (?, ?, ?)",
                (run_id, review.decision_id, review.model_dump_json()),
            )

    def _insert_decision(self, run_id: str, decision: FindingDecision) -> None:
        if decision.run_id != run_id:
            raise sqlite3.IntegrityError("Decision belongs to a different run")
        self._write(
            "INSERT INTO decisions VALUES (?, ?, ?, ?, ?)",
            (
                run_id,
                decision.decision_id,
                decision.finding_id,
                decision.revision,
                decision.model_dump_json(),
            ),
        )
        for role, ids in (
            ("supporting", decision.supporting_evidence_ids),
            ("conflicting", decision.conflicting_evidence_ids),
            ("contextual", decision.contextual_evidence_ids),
        ):
            for evidence_id in ids:
                self._write(
                    "INSERT INTO decision_evidence VALUES (?, ?, ?, ?)",
                    (run_id, decision.decision_id, evidence_id, role),
                )

    def snapshot(self, run_id: str) -> Snapshot:
        return Snapshot(
            findings=tuple(
                Finding.model_validate_json(row[0])
                for row in self.connection.execute(
                    "SELECT f.payload FROM findings f WHERE EXISTS "
                    "(SELECT 1 FROM decisions d WHERE d.run_id = ? AND d.finding_id = f.finding_id) "
                    "ORDER BY f.rowid",
                    (run_id,),
                )
            ),
            evidence=tuple(
                Evidence.model_validate_json(row[0])
                for row in self.connection.execute(
                    "SELECT payload FROM observations WHERE run_id = ? ORDER BY rowid",
                    (run_id,),
                )
            ),
            decisions=tuple(
                FindingDecision.model_validate_json(row[0])
                for row in self.connection.execute(
                    "SELECT payload FROM decisions WHERE run_id = ? ORDER BY rowid",
                    (run_id,),
                )
            ),
            reviews=tuple(
                ReviewItem.model_validate_json(row[0])
                for row in self.connection.execute(
                    "SELECT payload FROM reviews WHERE run_id = ? ORDER BY rowid",
                    (run_id,),
                )
            ),
            scope=tuple(
                row[0]
                for row in self.connection.execute(
                    "SELECT url FROM candidate_commits WHERE run_id = ? ORDER BY rowid",
                    (run_id,),
                )
            ),
            bindings=tuple(
                ClaimEvidenceBinding(finding_id=row[0], evidence_id=row[1])
                for row in self.connection.execute(
                    "SELECT finding_id, evidence_id FROM claim_evidence WHERE run_id = ? ORDER BY rowid",
                    (run_id,),
                )
            ),
        )

    def finalize(
        self,
        summary: ExecutionSummary,
        decisions: Sequence[FindingDecision],
        reviews: Sequence[ReviewItem],
    ) -> None:
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            self._require_running(summary.run_id)
            self._insert_revisions(summary.run_id, decisions, reviews)
            request, _, _ = self._run(summary.run_id)
            self._build_report(
                request,
                summary,
                self.snapshot(summary.run_id),
                self.progress(summary.run_id),
            )
            self._write(
                "UPDATE runs SET summary = ? WHERE run_id = ? AND summary IS NULL",
                (summary.model_dump_json(), summary.run_id),
            )

            if self._run(summary.run_id)[2] != summary:
                raise sqlite3.IntegrityError(
                    "Required terminal summary is missing or differs"
                )

    def save_summary(self, summary: ExecutionSummary) -> None:
        """Record an export outcome without changing the terminal research record."""
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            _, _, stored = self._run(summary.run_id)
            previous = self.report(summary.run_id).summary if stored is None else stored
            if summary.model_dump(exclude={"export_status"}) != previous.model_dump(
                exclude={"export_status"}
            ):
                raise sqlite3.IntegrityError("Export cannot modify research outcome")
            if stored is not None:
                self._write(
                    "UPDATE runs SET summary = ? WHERE run_id = ?",
                    (summary.model_dump_json(), summary.run_id),
                )

    def _run(
        self, run_id: str
    ) -> tuple[ResearchRequest, datetime, ExecutionSummary | None]:
        row = self.connection.execute(
            "SELECT request, started_at, summary FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise LookupError("Run does not exist")
        return (
            ResearchRequest.model_validate_json(row[0]),
            datetime.fromisoformat(row[1]),
            ExecutionSummary.model_validate_json(row[2])
            if row[2] is not None
            else None,
        )

    def report(self, run_id: str) -> ResearchReport:
        request, started_at, summary = self._run(run_id)
        snapshot = self.snapshot(run_id)
        if summary is None:
            progress = self.progress(run_id)
            summary = summarize(
                run_id,
                request,
                started_at,
                progress.evaluated_at,
                snapshot,
                progress,
                StopReason.FATAL_ERROR,
                ("Terminal research outcome was not committed.",),
            )
        return self._build_report(request, summary, snapshot, self.progress(run_id))

    @staticmethod
    def _build_report(
        request: ResearchRequest,
        summary: ExecutionSummary,
        snapshot: Snapshot,
        progress: RunProgress,
    ) -> ResearchReport:
        if (
            summary.achieved_scope != snapshot.scope
            or summary.candidates_processed != len(snapshot.scope)
        ):
            raise sqlite3.IntegrityError(
                "Summary does not match committed candidate receipts"
            )
        decisions = latest_decisions(summary.run_id, snapshot.decisions)
        active_reviews = {
            d.decision_id
            for d in decisions.values()
            if d.classification == "unconfirmed"
        }
        assessment_ids: dict[str, list[str]] = {}
        for route in summary.model_routing:
            if route.assessment_id:
                assessment_ids.setdefault(route.decision_id, []).append(
                    route.assessment_id
                )
        return ResearchReport(
            schema_version="1.1",
            request=request,
            summary=summary,
            findings=snapshot.findings,
            evidence=snapshot.evidence,
            decisions=snapshot.decisions,
            claim_bindings=snapshot.bindings,
            assessments=progress.assessments,
            review_queue=tuple(
                ReviewItem.model_validate(
                    {
                        **r.model_dump(),
                        "assessment_ids": assessment_ids.get(r.decision_id, ()),
                    }
                )
                for r in snapshot.reviews
                if r.decision_id in active_reviews
            ),
        )
