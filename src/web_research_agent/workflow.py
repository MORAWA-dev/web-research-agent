from collections.abc import Sequence
from typing import TypedDict

from web_research_agent.schemas import (
    Candidate,
    ClassificationStatus,
    ExecutionStatus,
    FindingDecision,
    ResearchRequest,
    StopReason,
    UsageMetrics,
    latest_decisions,
)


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
