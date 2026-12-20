import os
import re
import sqlite3
from dataclasses import dataclass
from html import escape
from pathlib import Path
from shutil import rmtree
from tempfile import mkdtemp

from web_research_agent.schemas import (
    ExecutionStatus,
    ExecutionSummary,
    ExportStatus,
    ResearchReport,
    latest_decisions,
)
from web_research_agent.tools.storage import Store


@dataclass(frozen=True)
class ExportResult:
    summary: ExecutionSummary
    markdown: Path | None
    json: Path | None

    @property
    def exit_code(self) -> int:
        if self.summary.research_status is ExecutionStatus.FAILED:
            return 1
        if (
            self.summary.research_status is ExecutionStatus.PARTIAL
            or self.summary.export_status is not ExportStatus.SUCCEEDED
        ):
            return 2
        return 0


def _text(value: object) -> str:
    return re.sub(
        r"([\\`*_\[\]])", r"\\\1", escape(" ".join(str(value).split()), quote=False)
    )


def render_markdown(report: ResearchReport) -> str:
    summary = report.summary
    latest = latest_decisions(summary.run_id, report.decisions)
    evidence = {item.evidence_id: item for item in report.evidence}
    attempts = summary.usage.fixture.attempts
    lines = [
        "# Public-web research report",
        "",
        f"**Run** {_text(summary.run_id)}",
        f"**Research** {summary.research_status.value} ({summary.stop_reason.value})",
        f"**Export** {summary.export_status.value}",
        f"**Question** {_text(report.request.question)}",
        f"**Finding sought** {_text(report.request.finding_description)}",
        f"**Permitted domains** {_text(', '.join(report.request.permitted_domains))}",
        f"**Candidates processed** {summary.candidates_processed}",
        f"**Confirmed findings** {summary.confirmed_count}",
        f"**Fixture retrieval attempts** {attempts if attempts is not None else 'unknown'}",
        "",
        "## Achieved scope",
        "",
        *[f"- {_text(value)}" for value in summary.achieved_scope],
    ]
    if summary.trace_id is not None:
        lines.insert(3, f"**Trace reference** {_text(summary.trace_id)}")
    if not summary.achieved_scope:
        lines.append("No candidates were committed.")
    if summary.non_exhaustive:
        lines += [
            "",
            "The run is non-exhaustive. Unprocessed sources may contain conflicting evidence.",
        ]
        if not summary.scope_known:
            lines.append("The full candidate scope is unknown.")
        if summary.unprocessed_scope:
            lines += ["", "Queued sources left unprocessed:", ""]
            lines.extend(f"- {_text(value)}" for value in summary.unprocessed_scope)
    lines += ["", "## Findings", ""]
    if not latest:
        lines.append("No findings.")
    for finding in report.findings:
        decision = latest[finding.finding_id]
        scope = finding.supported_time_scope
        lines += [
            f"### {_text(finding.canonical_subject)}",
            "",
            f"{_text(finding.canonical_subject)} {_text(finding.predicate)} {_text(finding.claim_object)}.",
            "",
            f"- Classification: {decision.classification.value}",
            f"- Evidence strength: {decision.evidence_strength or 'unknown'}",
            f"- Supported period: {_text(scope.start or 'unknown')} to {_text(scope.end or 'unknown')}"
            if scope
            else "- Supported period: unknown",
            f"- Current status: {'unknown' if decision.current_status_unknown else 'supported'}",
            f"- Rationale: {_text(decision.rationale)}",
        ]
        for role, ids in (
            ("Supporting", decision.supporting_evidence_ids),
            ("Conflicting", decision.conflicting_evidence_ids),
            ("Contextual", decision.contextual_evidence_ids),
        ):
            for evidence_id in ids:
                item = evidence[evidence_id]
                lines += [
                    f"- {role} evidence: {_text(item.excerpt)}",
                    f"  - Source: {_text(item.source_url)} ({item.source_type.value})",
                    f"  - Observed: {_text(item.observed_at.isoformat())}",
                    f"  - Published: {_text(item.publication_date or 'unknown')}",
                    f"  - Extraction: {_text(item.extraction_method)}",
                ]
                if item.publisher is not None:
                    lines.append(f"  - Publisher: {_text(item.publisher)}")
                if item.supported_period is not None:
                    period = item.supported_period
                    lines.append(
                        f"  - Evidence period: {_text(period.start or 'unknown')} to {_text(period.end or 'unknown')}"
                    )
                if item.document_sha256 is not None:
                    lines.append(f"  - Document SHA-256: {item.document_sha256}")
        lines.append("")
    lines += ["## Review queue", ""]
    assessments = {item.assessment_id: item for item in report.assessments}
    for review in report.review_queue:
        lines += [
            f"- {_text(review.claim)}",
            f"  - {_text(review.uncertainty_reason)}",
            f"  - Next step: {_text(review.suggested_next_step)}",
        ]
        for assessment_id in review.assessment_ids:
            assessment = assessments[assessment_id]
            lines.append(
                f"  - Advisory judgment ({_text(assessment.provider)}): "
                f"{_text(assessment.rationale)}"
            )
    if not report.review_queue:
        lines.append("No unresolved findings queued for review.")
    if summary.model_routing:
        lines += ["", "## Model advisory", ""]
        for event in summary.model_routing:
            outcome = event.failure or "assessment recorded"
            lines.append(
                f"- {_text(event.provider)} ({_text(event.model)}) — {_text(outcome)}. "
                f"{event.attempts} attempts, {event.latency_seconds:.3f} s."
            )
    if summary.retrieval_receipts:
        lines += [
            "",
            "## Direct retrieval",
            "",
            f"Attempts: {summary.usage.direct.attempts}",
        ]
        for receipt in summary.retrieval_receipts:
            result = receipt.failure or receipt.outcome
            lines.append(f"- {_text(receipt.url)} — {_text(result)}")
            if receipt.redirect_to:
                lines.append(f"  - Authorized redirect: {_text(receipt.redirect_to)}")
            if receipt.content_sha256:
                lines.append(f"  - SHA-256: {receipt.content_sha256}")
    if summary.issues or summary.skipped_operations:
        lines += ["", "## Issues and skipped operations", ""]
        lines.extend(
            f"- {_text(item)}" for item in summary.issues + summary.skipped_operations
        )
    return "\n".join(lines) + "\n"


def export_reports(store: Store, run_id: str, output_dir: Path) -> ExportResult:
    report = store.report(run_id)
    if re.fullmatch(r"[A-Za-z0-9_-]+", run_id) is None:
        raise ValueError("Run identifier cannot be used as an artifact name")
    paths = (output_dir / f"{run_id}.md", output_dir / f"{run_id}.json")

    def with_status(status: ExportStatus) -> ResearchReport:
        summary = ExecutionSummary.model_validate(
            {**report.summary.model_dump(), "export_status": status}
        )
        return ResearchReport.model_validate(
            {**report.model_dump(), "summary": summary}
        )

    def failed(message: str) -> ExportResult:
        return ExportResult(
            ExecutionSummary.model_validate(
                {
                    **report.summary.model_dump(),
                    "export_status": ExportStatus.FAILED,
                    "issues": report.summary.issues + (message,),
                }
            ),
            None,
            None,
        )

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        stage = Path(mkdtemp(prefix=f".{run_id}-", dir=output_dir))
    except OSError:
        result = failed("Unable to stage report artifacts.")
        try:
            store.save_summary(with_status(ExportStatus.FAILED).summary)
        except sqlite3.Error:
            return failed("Unable to commit report export status.")
        return result

    backups: dict[Path, Path] = {}
    published: set[Path] = set()
    keep_backups = False

    def restore() -> None:
        nonlocal keep_backups
        keep_backups = True
        for path in published:
            if path in backups:
                os.replace(backups[path], path)
            else:
                path.unlink(missing_ok=True)
        published.clear()
        keep_backups = False

    def stage_artifact(path: Path, candidate: ResearchReport) -> Path:
        temporary = stage / path.name
        content = (
            render_markdown(candidate)
            if path.suffix == ".md"
            else candidate.model_dump_json(indent=2) + "\n"
        )
        temporary.write_text(content, encoding="utf-8")
        return temporary

    def publish(path: Path, temporary: Path) -> None:
        os.replace(temporary, path)
        published.add(path)

    try:
        eligible: list[Path] = []
        for path in paths:
            if path.is_symlink() or path.resolve() == store.path or path.is_dir():
                continue
            if path.exists():
                backup = stage / f"{path.name}.previous"
                os.link(path, backup, follow_symlinks=False)
                backups[path] = backup
            eligible.append(path)

        candidate = with_status(ExportStatus.SUCCEEDED)
        staged: dict[Path, Path] = {}
        for path in eligible:
            try:
                staged[path] = stage_artifact(path, candidate)
            except OSError:
                continue
        if backups and len(staged) < len(paths):
            return failed("Regeneration failed. Previous artifacts were preserved.")
        for path, temporary in staged.items():
            try:
                publish(path, temporary)
            except OSError:
                continue
        if len(published) < len(paths):
            if backups:
                restore()
                return failed("Regeneration failed. Previous artifacts were preserved.")
            candidate = with_status(
                ExportStatus.PARTIAL if published else ExportStatus.FAILED
            )
            # The surviving artifact must reflect the actual export outcome.
            for path in tuple(published):
                publish(path, stage_artifact(path, candidate))
        store.save_summary(candidate.summary)
        return ExportResult(
            candidate.summary,
            paths[0] if paths[0] in published else None,
            paths[1] if paths[1] in published else None,
        )
    except (OSError, sqlite3.Error):
        restore()
        return failed("Report publication or export-status persistence failed.")
    except KeyboardInterrupt:
        restore()
        raise
    finally:
        if not keep_backups:
            rmtree(stage, ignore_errors=True)
