import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep
from typing import Protocol, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import ValidationError

from web_research_agent.config import ProviderSettings
from web_research_agent.nodes.classifier import AdvisoryRouting, assess, with_cost
from web_research_agent.nodes.finder import find
from web_research_agent.nodes.organizer import organize, plan
from web_research_agent.nodes.reporter import ExportResult, export_reports
from web_research_agent.nodes.verifier import verify, verify_direct
from web_research_agent.schemas import (
    Candidate,
    ClassificationStatus,
    ExecutionStatus,
    FindingDecision,
    ProviderUsage,
    ResearchRequest,
    RetrievalReceipt,
    StopReason,
    UsageMetrics,
    latest_decisions,
)
from web_research_agent.source_policy import direct_url
from web_research_agent.telemetry import RunTelemetry
from web_research_agent.tools.direct import DirectSource
from web_research_agent.tools.providers import ErrorKind, ExecutionController, Provider
from web_research_agent.tools.search import (
    FixtureObservation,
    FixtureProvider,
    FixtureSource,
)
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


class FixtureNode(Protocol):
    def __call__(self, state: FixtureState) -> dict[str, object]: ...


def _utc_now() -> datetime:
    return datetime.now(UTC)


def execute(
    request: ResearchRequest,
    source: FixtureSource | None,
    store: Store,
    output_dir: Path,
    *,
    now: Callable[[], datetime] = _utc_now,
    elapsed_clock: Callable[[], float] = monotonic,
    settings: ProviderSettings | None = None,
    wait: Callable[[float], None] = sleep,
    advisory: AdvisoryRouting | None = None,
    telemetry: RunTelemetry | None = None,
    direct: DirectSource | None = None,
) -> ExportResult:
    if (source is None) == (direct is None):
        raise ValueError("Select exactly one retrieval source")
    if request.html_publishers and direct is None:
        raise ValueError("Reviewed HTML publishers apply only to direct retrieval")
    if direct is not None:
        if not request.seed_urls or direct.domains != request.permitted_domains:
            raise ValueError(
                "Direct retrieval requires explicit, matching seed authorization"
            )
        for seed in request.seed_urls:
            direct_url(seed, request.permitted_domains)
    run_id = uuid4().hex
    if telemetry is not None and not telemetry.bind(run_id):
        telemetry = None
    started_at = now().astimezone(UTC)

    def record_usage(provider: Provider, usage: ProviderUsage) -> None:
        progress = store.progress(run_id)
        fields = progress.model_dump()
        if provider is Provider.FIXTURE:
            fields.update(attempts=usage.attempts, fixture_usage=usage)
        elif provider is Provider.DIRECT:
            fields["direct_usage"] = usage
        elif advisory is not None and provider is Provider.COHERE:
            fields["cohere_usage"] = with_cost(usage, advisory.cohere)
        elif (
            advisory is not None
            and provider is Provider.OPENAI
            and advisory.openai is not None
        ):
            fields["openai_usage"] = with_cost(usage, advisory.openai)
        store.record_progress(run_id, RunProgress.model_validate(fields))

    def record_attempt(
        provider: Provider,
        ordinal: int,
        latency: float,
        failure: ErrorKind | None,
        usage: ProviderUsage,
        reservation: tuple[int, int],
    ) -> None:
        if telemetry is None or advisory is None:
            return
        route = advisory.cohere if provider is Provider.COHERE else advisory.openai
        if route is not None:
            telemetry.attempt(
                provider,
                ordinal,
                latency,
                failure,
                with_cost(usage, route),
                route.model,
                reservation,
            )

    controller = ExecutionController(
        request.budget,
        settings or ProviderSettings(),
        clock=elapsed_clock,
        wait=wait,
        on_usage=record_usage,
        on_attempt=record_attempt if telemetry else None,
    )
    provider = FixtureProvider(source) if source is not None else None
    robots: dict[str, tuple[tuple[str, bool], ...]] = {}

    documents: dict[str, RetrievalReceipt] = {}

    def record_retrieval(receipt: RetrievalReceipt) -> None:
        observed = now().astimezone(UTC)
        progress = store.progress(run_id)
        store.record_progress(
            run_id,
            RunProgress.model_validate(
                {
                    **progress.model_dump(),
                    "evaluated_at": observed,
                    "retrieval_receipts": (*progress.retrieval_receipts, receipt),
                }
            ),
        )

    if direct is not None:
        store.start(
            run_id,
            request,
            started_at,
            trace_id=run_id if telemetry else None,
            retrieval_mode="direct",
        )
    elif telemetry is not None:
        store.start(run_id, request, started_at, trace_id=run_id)
    else:
        store.start(run_id, request, started_at)
    skips: tuple[str, ...] = (
        () if advisory is not None else ("Model classification was not enabled.",)
    )
    if request.independent_review and (advisory is None or advisory.openai is None):
        skips += (
            "Independent review was requested without a configured review provider.",
        )
    elif (
        advisory is not None
        and advisory.openai is not None
        and not request.independent_review
    ):
        skips += ("Independent review was disabled by the research request.",)

    def finder(state: FixtureState) -> dict[str, object]:
        try:
            discovery = find(state["request"], source, controller.expired)
        except (LookupError, OSError):
            return {
                "stop_reason": StopReason.PROVIDER_FAILURE,
                "issues": ("Local fixture discovery failed.",),
            }
        try:
            store.record_progress(
                run_id,
                RunProgress.model_validate(
                    {
                        **store.progress(run_id).model_dump(),
                        "queue": tuple(candidate.url for candidate in discovery.queue),
                        "truncated": discovery.truncated,
                    }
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
        if controller.expired():
            return {"stop_reason": StopReason.DEADLINE_REACHED}
        if position == len(queue):
            return {"stop_reason": StopReason.BUDGET_EXHAUSTED}
        return {"current_candidate": queue[position]}

    def verifier(state: FixtureState) -> dict[str, object]:
        candidate = state["current_candidate"]
        assert candidate is not None

        try:
            if direct is not None:
                outcome = verify_direct(
                    candidate,
                    request,
                    direct,
                    direct.max_redirects,
                    controller,
                    robots,
                    documents,
                    now,
                    record_retrieval,
                )
            else:
                assert provider is not None
                outcome = verify(
                    candidate, request, provider, state["fetched_urls"], controller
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
            "usage": controller.usage,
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

    def advisor(state: FixtureState) -> dict[str, object]:
        assert advisory is not None
        try:
            snapshot = store.snapshot(run_id)
            findings = {item.finding_id: item for item in snapshot.findings}
            evidence = {item.evidence_id: item for item in snapshot.evidence}
            attempted = {
                event.decision_id for event in store.progress(run_id).model_routing
            }
            for decision in latest_decisions(run_id, snapshot.decisions).values():
                finding = findings[decision.finding_id]
                if (
                    decision.decision_id in attempted
                    or decision.classification is not ClassificationStatus.UNCONFIRMED
                    or request.claim_in_scope(finding) is not True
                    or not (
                        decision.contextual_evidence_ids
                        or decision.supporting_evidence_ids
                        or decision.conflicting_evidence_ids
                    )
                ):
                    continue
                route = [(Provider.COHERE, advisory.cohere)]
                if (
                    request.independent_review
                    and advisory.openai is not None
                    and (
                        decision.conflicting_evidence_ids
                        or advisory.review_mode == "all_unresolved"
                    )
                ):
                    route.append((Provider.OPENAI, advisory.openai))
                for provider_name, model in route:
                    assert provider_name in (Provider.COHERE, Provider.OPENAI)
                    event, assessment = assess(
                        controller, provider_name, model, finding, decision, evidence
                    )
                    progress = store.progress(run_id)
                    store.record_progress(
                        run_id,
                        RunProgress.model_validate(
                            {
                                **progress.model_dump(),
                                "model_routing": (*progress.model_routing, event),
                                "assessments": progress.assessments
                                + ((assessment,) if assessment else ()),
                            }
                        ),
                    )
                    if event.failure is not None and (
                        provider_name is Provider.COHERE or controller.expired()
                    ):
                        reason = {
                            ErrorKind.DEADLINE.value: StopReason.DEADLINE_REACHED,
                            ErrorKind.BUDGET.value: StopReason.BUDGET_EXHAUSTED,
                        }.get(event.failure, StopReason.PROVIDER_FAILURE)
                        return {
                            "stop_reason": reason,
                            "issues": state["issues"]
                            + (
                                f"{event.provider} advisory step stopped ({event.failure}).",
                            ),
                            "usage": controller.usage,
                        }
        except sqlite3.Error:
            return {
                "stop_reason": StopReason.FATAL_ERROR,
                "issues": state["issues"]
                + ("Could not persist model advisory progress.",),
            }
        return {"usage": controller.usage}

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

    def instrument(name: str, node: FixtureNode) -> FixtureNode:
        if telemetry is None:
            return node

        def timed(state: FixtureState) -> dict[str, object]:
            started = monotonic()
            failed = True
            try:
                result = node(state)
                failed = False
                return result
            finally:
                try:
                    telemetry.node(name, started, failed)
                except Exception:  # noqa: BLE001, S110 - keep instrumentation failures isolated.
                    pass

        return timed

    builder = StateGraph(FixtureState)
    builder.add_node("finder", instrument("finder", finder))
    builder.add_node("schedule", instrument("schedule", schedule))
    builder.add_node("verifier", instrument("verifier", verifier))
    builder.add_node("organizer", instrument("organizer", organizer))
    builder.add_node("advisor", instrument("advisor", advisor))
    builder.add_node("reporter", instrument("reporter", reporter))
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

    def after_organizer(state: FixtureState) -> str:
        target = request.target_confirmed
        if (
            advisory is not None
            and state["stop_reason"] is None
            and (target is None or state["confirmed"] < target)
        ):
            return "advisor"
        return continue_to(state, "schedule")

    builder.add_conditional_edges(
        "organizer", after_organizer, ["advisor", "schedule", "reporter"]
    )
    builder.add_conditional_edges(
        "advisor",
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
                initial, {"recursion_limit": 4 * request.budget.max_candidates + 8}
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
