import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import ValidationError

from web_research_agent.nodes.finder import find
from web_research_agent.nodes.organizer import organize, plan
from web_research_agent.nodes.reporter import ExportResult, export_reports
from web_research_agent.nodes.verifier import verify
from web_research_agent.schemas import (
    Candidate,
    ClassificationStatus,
    ExecutionStatus,
    FindingDecision,
    ProviderUsage,
    ResearchRequest,
    StopReason,
    UsageMetrics,
    latest_decisions,
)
from web_research_agent.tools.search import FixtureObservation, FixtureSource
from web_research_agent.tools.storage import RunProgress, Store, summarize


class BudgetCounters(TypedDict):
    retrieval_attempts: int
    cohere_calls: int
    openai_calls: int
    cohere_input_tokens: int
    cohere_output_tokens: int
    openai_input_tokens: int
    openai_output_tokens: int


class WorkflowState(TypedDict):
    run_id: str
    request: ResearchRequest
    queue: tuple[Candidate, ...]
    queue_position: int
    current_candidate: Candidate | None
    evidence_ids: tuple[str, ...]
    proposed_decision: FindingDecision | None
    committed_decision_ids: tuple[str, ...]
    review_decision_ids: tuple[str, ...]
    budget_counters: BudgetCounters
    usage: UsageMetrics
    issues: tuple[str, ...]
    skipped_operations: tuple[str, ...]
    execution_status: ExecutionStatus
    stop_reason: StopReason | None


def confirmed_count(run_id: str, decisions: Sequence[FindingDecision]) -> int:
    """Count distinct confirmations after all collected evidence is reconciled."""
    return sum(
        decision.classification is ClassificationStatus.CONFIRMED
        for decision in latest_decisions(run_id, decisions).values()
    )


class FixtureState(WorkflowState):
    truncated: bool
    fetched_urls: tuple[str, ...]
    observations: tuple[FixtureObservation, ...]
    result: ExportResult | None
    confirmed: int


def _utc_now() -> datetime:
    return datetime.now(UTC)


def execute(
    request: ResearchRequest,
    source: FixtureSource,
    store: Store,
    output_dir: Path,
    *,
    now: Callable[[], datetime] = _utc_now,
    elapsed_clock: Callable[[], float] = monotonic,
) -> ExportResult:
    run_id = uuid4().hex
    started_at = now().astimezone(UTC)
    deadline = (
        elapsed_clock()
        + request.budget.runtime_seconds
        - request.budget.finalization_seconds
    )
    store.start(run_id, request, started_at)
    skips: tuple[str, ...] = (
        "Live model classification is unavailable in the fixture workflow.",
    )
    if request.independent_review:
        skips += (
            "Independent live review was requested and is unavailable in Phase 2.",
        )

    def expired() -> bool:
        return elapsed_clock() >= deadline

    def finder(state: FixtureState) -> dict[str, object]:
        try:
            discovery = find(state["request"], source, expired)
        except (LookupError, OSError):
            return {
                "stop_reason": StopReason.PROVIDER_FAILURE,
                "issues": ("Local fixture discovery failed.",),
            }
        try:
            store.record_progress(
                run_id,
                RunProgress(
                    evaluated_at=started_at,
                    queue=tuple(candidate.url for candidate in discovery.queue),
                    truncated=discovery.truncated,
                ),
            )
        except sqlite3.Error:
            return {
                "stop_reason": StopReason.FATAL_ERROR,
                "issues": ("Could not persist discovered fixture scope.",),
            }
        return {
            "queue": discovery.queue,
            "truncated": discovery.truncated,
            "issues": discovery.issues,
            "stop_reason": discovery.stop_reason,
        }

    def schedule(state: FixtureState) -> dict[str, object]:
        position = state["queue_position"]
        queue = state["queue"]
        if position == len(queue) and not state["truncated"]:
            return {"stop_reason": StopReason.QUEUE_EXHAUSTED}
        target = request.target_confirmed
        if target is not None and state["confirmed"] >= target:
            return {"stop_reason": StopReason.TARGET_REACHED}
        if expired():
            return {"stop_reason": StopReason.DEADLINE_REACHED}
        if position == len(queue):
            return {"stop_reason": StopReason.BUDGET_EXHAUSTED}
        return {"current_candidate": queue[position]}

    def verifier(state: FixtureState) -> dict[str, object]:
        candidate = state["current_candidate"]
        assert candidate is not None

        def record_attempt(attempts: int) -> None:
            progress = RunProgress.model_validate(
                {
                    **store.progress(run_id).model_dump(),
                    "attempts": attempts,
                }
            )
            store.record_progress(run_id, progress)

        try:
            outcome = verify(
                candidate,
                request,
                source,
                state["fetched_urls"],
                state["budget_counters"]["retrieval_attempts"],
                expired,
                record_attempt,
            )
        except sqlite3.Error:
            return {
                "stop_reason": StopReason.FATAL_ERROR,
                "issues": state["issues"]
                + ("Could not persist the next retrieval attempt.",),
            }
        return {
            "observations": outcome.observations,
            "fetched_urls": outcome.fetched_urls,
            "budget_counters": {
                **state["budget_counters"],
                "retrieval_attempts": outcome.attempts,
            },
            "usage": UsageMetrics(fixture=ProviderUsage(attempts=outcome.attempts)),
            "stop_reason": outcome.stop_reason,
            "issues": state["issues"] + ((outcome.issue,) if outcome.issue else ()),
        }

    def organizer(state: FixtureState) -> dict[str, object]:
        candidate = state["current_candidate"]
        assert candidate is not None
        try:
            rejected = organize(
                store,
                run_id,
                candidate.url,
                request,
                state["observations"],
                now().astimezone(UTC),
            )
            snapshot = store.snapshot(run_id)
        except sqlite3.Error:
            return {
                "stop_reason": StopReason.FATAL_ERROR,
                "issues": state["issues"]
                + ("Commit of the current candidate failed.",),
            }
        return {
            "queue_position": state["queue_position"] + 1,
            "current_candidate": None,
            "observations": (),
            "evidence_ids": tuple(item.evidence_id for item in snapshot.evidence),
            "committed_decision_ids": tuple(
                item.decision_id for item in snapshot.decisions
            ),
            "review_decision_ids": tuple(item.decision_id for item in snapshot.reviews),
            "confirmed": confirmed_count(run_id, snapshot.decisions),
            "issues": state["issues"]
            + (
                (f"Rejected {rejected} inadmissible or future-dated observations.",)
                if rejected
                else ()
            ),
        }

    def finish(reason: StopReason, issues: tuple[str, ...]) -> ExportResult:
        ended_at = now().astimezone(UTC)
        snapshot = store.snapshot(run_id)
        changes = plan(snapshot, run_id, request, ended_at)
        reconciled = replace(snapshot, decisions=snapshot.decisions + changes.decisions)
        summary = summarize(
            run_id,
            request,
            started_at,
            ended_at,
            reconciled,
            store.progress(run_id),
            reason,
            issues,
            skips,
        )
        try:
            store.finalize(summary, changes.decisions, changes.reviews)
        except (sqlite3.Error, ValidationError):
            # Candidate commits remain the recovery source if the terminal transaction rolled back.
            return export_reports(store, run_id, output_dir)
        return export_reports(store, run_id, output_dir)

    def reporter(state: FixtureState) -> dict[str, object]:
        reason = state["stop_reason"]
        assert reason is not None
        issues = state["issues"]
        remaining = state["queue"][state["queue_position"] :]
        if remaining or state["truncated"]:
            issues += (
                f"{len(remaining)} queued candidates remained unprocessed."
                + (" Discovery was cut short." if state["truncated"] else ""),
            )
        result = finish(reason, issues)
        return {"result": result, "execution_status": result.summary.research_status}

    def continue_to(state: FixtureState, node: str) -> str:
        return "reporter" if state["stop_reason"] is not None else node

    builder = StateGraph(FixtureState)
    builder.add_node("finder", finder)
    builder.add_node("schedule", schedule)
    builder.add_node("verifier", verifier)
    builder.add_node("organizer", organizer)
    builder.add_node("reporter", reporter)
    builder.add_edge(START, "finder")
    builder.add_conditional_edges(
        "finder", lambda state: continue_to(state, "schedule"), ["schedule", "reporter"]
    )
    builder.add_conditional_edges(
        "schedule",
        lambda state: continue_to(state, "verifier"),
        ["verifier", "reporter"],
    )
    builder.add_conditional_edges(
        "verifier",
        lambda state: continue_to(state, "organizer"),
        ["organizer", "reporter"],
    )
    builder.add_conditional_edges(
        "organizer",
        lambda state: continue_to(state, "schedule"),
        ["schedule", "reporter"],
    )
    builder.add_edge("reporter", END)
    graph = builder.compile()
    initial: FixtureState = {
        "run_id": run_id,
        "request": request,
        "queue": (),
        "queue_position": 0,
        "current_candidate": None,
        "evidence_ids": (),
        "proposed_decision": None,
        "committed_decision_ids": (),
        "review_decision_ids": (),
        "budget_counters": {
            "retrieval_attempts": 0,
            "cohere_calls": 0,
            "openai_calls": 0,
            "cohere_input_tokens": 0,
            "cohere_output_tokens": 0,
            "openai_input_tokens": 0,
            "openai_output_tokens": 0,
        },
        "usage": UsageMetrics(),
        "issues": (),
        "skipped_operations": skips,
        "execution_status": ExecutionStatus.RUNNING,
        "stop_reason": None,
        "truncated": False,
        "fetched_urls": (),
        "observations": (),
        "result": None,
        "confirmed": 0,
    }
    try:
        with tracing_context(enabled=False):
            output = graph.invoke(
                initial, {"recursion_limit": 3 * request.budget.max_candidates + 8}
            )
    except KeyboardInterrupt:
        return finish(
            StopReason.INTERRUPTED,
            ("Fixture run was interrupted.",),
        )
    result = output.get("result")
    if not isinstance(result, ExportResult):
        raise TypeError("Fixture graph ended without a report outcome")
    return result
