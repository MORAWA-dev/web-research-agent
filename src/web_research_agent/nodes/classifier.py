import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from web_research_agent.evidence_gate import assess_evidence
from web_research_agent.schemas import (
    AdvisoryJudgment,
    ClassificationStatus,
    Contract,
    Evidence,
    Finding,
    FindingDecision,
    ModelAssessment,
    ModelRouteEvent,
    ProviderUsage,
    TimeScope,
)
from web_research_agent.tools.providers import (
    ErrorKind,
    ExecutionController,
    ModelCall,
    ModelProvider,
    Provider,
    ProviderError,
)

__all__ = ["assess_evidence"]

_PROMPT_VERSION = "advisory-v2"
_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / f"{_PROMPT_VERSION}.txt"
)


class AdvisoryOutput(Contract):
    judgment: AdvisoryJudgment


@dataclass(frozen=True)
class AdvisoryProvider:
    adapter: ModelProvider
    model: str
    input_reservation: int
    usd_per_million: tuple[float, float] | None = None


@dataclass(frozen=True)
class AdvisoryRouting:
    cohere: AdvisoryProvider
    openai: AdvisoryProvider | None = None
    review_mode: Literal["conflicts", "all_unresolved"] = "conflicts"


def with_cost(usage: ProviderUsage, route: AdvisoryProvider) -> ProviderUsage:
    if (
        route.usd_per_million is None
        or not usage.attempts
        or usage.cost_usd is not None
    ):
        return usage
    billed = (
        not usage.missing_billed_units
        and usage.billed_input_tokens is not None
        and usage.billed_output_tokens is not None
    )
    count_in = usage.billed_input_tokens if billed else usage.input_tokens
    count_out = usage.billed_output_tokens if billed else usage.output_tokens
    if count_in is None or count_out is None:
        return usage
    input_rate, output_rate = route.usd_per_million
    return ProviderUsage.model_validate(
        {
            **usage.model_dump(),
            "cost_usd": (count_in * input_rate + count_out * output_rate) / 1_000_000,
            "cost_kind": "estimated",
            "cost_basis": "billed_units" if billed else "reconciled_tokens",
        }
    )


def assess(
    controller: ExecutionController,
    provider: Literal[Provider.COHERE, Provider.OPENAI],
    route: AdvisoryProvider,
    finding: Finding,
    decision: FindingDecision,
    evidence: dict[str, Evidence],
) -> tuple[ModelRouteEvent, ModelAssessment | None]:
    provider_label: Literal["cohere", "openai"] = (
        "cohere" if provider is Provider.COHERE else "openai"
    )

    def period(value: TimeScope | None) -> dict[str, object] | None:
        return value.model_dump(mode="json") if value is not None else None

    excerpts: dict[str, dict[str, object]] = {}
    for role, ids in (
        ("conflicting", decision.conflicting_evidence_ids),
        ("supporting", decision.supporting_evidence_ids),
        ("contextual", decision.contextual_evidence_ids),
    ):
        for key in ids:
            if len(excerpts) == 8:
                break
            item = evidence[key]
            excerpts.setdefault(
                key,
                {
                    "role": role,
                    "excerpt": item.excerpt[:600],
                    "supported_period": period(item.supported_period),
                },
            )
    payload = {
        "claim": {
            "subject": finding.canonical_subject[:300],
            "predicate": finding.predicate[:120],
            "object": finding.claim_object[:300],
            "supported_time_scope": period(finding.supported_time_scope),
        },
        "evidence": list(excerpts.values()),
    }
    prompt = json.dumps(payload, ensure_ascii=True)
    instructions = _PROMPT_PATH.read_text(encoding="utf-8").strip()
    envelope = len(
        (
            prompt + instructions + json.dumps(AdvisoryOutput.model_json_schema())
        ).encode()
    )
    reservation = max(route.input_reservation, envelope)
    before = (
        controller.usage.cohere
        if provider is Provider.COHERE
        else controller.usage.openai
    )
    failure = None
    assessment = None
    previous_logging = logging.getLogger().manager.disable
    logging.disable(max(previous_logging, logging.CRITICAL))
    try:
        reply = controller.complete(
            provider,
            route.adapter,
            ModelCall(
                prompt=prompt,
                system_prompt=instructions,
                estimated_input_tokens=reservation,
                output_type=AdvisoryOutput,
            ),
        )
        output = AdvisoryOutput.model_validate_json(reply.text, strict=True)
        assessment = ModelAssessment(
            assessment_id=f"{decision.decision_id}:{provider.value}",
            provider=provider_label,
            model=route.model,
            prompt_version=_PROMPT_VERSION,
            judgment=output.judgment,
            proposed_classification=(
                ClassificationStatus.IRRELEVANT
                if output.judgment == "possibly_irrelevant"
                else ClassificationStatus.UNCONFIRMED
            ),
            rationale={
                "uncertain": "The model flagged uncertainty.",
                "possibly_irrelevant": "The model flagged possible irrelevance.",
                "conflicting": "The model flagged possible conflict.",
            }[output.judgment],
        )
    except ProviderError as exc:
        failure = exc.kind.value
    except ValidationError:
        failure = ErrorKind.INVALID_RESPONSE.value
    finally:
        logging.disable(previous_logging)
    after = (
        controller.usage.cohere
        if provider is Provider.COHERE
        else controller.usage.openai
    )
    return ModelRouteEvent(
        decision_id=decision.decision_id,
        provider=provider_label,
        model=route.model,
        input_reservation=reservation,
        attempts=(after.attempts or 0) - (before.attempts or 0),
        latency_seconds=(after.latency_seconds or 0) - (before.latency_seconds or 0),
        failure=failure,
        assessment_id=assessment.assessment_id if assessment else None,
    ), assessment
