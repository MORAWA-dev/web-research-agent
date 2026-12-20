"""Explicit, single-request smoke tests for the Phase 3B adapters."""

import argparse
import json
import logging
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from decimal import Decimal
from os import getenv
from typing import Literal, Never, Protocol

from pydantic import SecretStr

from web_research_agent.config import ProviderCredentials, ProviderSettings
from web_research_agent.schemas import (
    Contract,
    ExecutionBudget,
    ModelBudget,
    ProviderUsage,
)
from web_research_agent.tools.providers import (
    ErrorKind,
    ExecutionController,
    ModelCall,
    ModelProvider,
    ModelReply,
    Provider,
    ProviderError,
    TokenUsage,
)

_INPUT_RESERVATION = 256
_COHERE_FOLLOWUP_INPUT_RESERVATION = 1_024
_OUTPUT_LIMIT = 32
_PROVIDER_TIMEOUT = 15
_RUNTIME_SECONDS = 20
_FINALIZATION_SECONDS = 5


@dataclass(frozen=True)
class SmokeTarget:
    provider: Provider
    model: str
    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    input_reservation: int = _INPUT_RESERVATION

    def estimate(self, input_tokens: float, output_tokens: float) -> str:
        usd = (
            Decimal(str(input_tokens)) * self.input_usd_per_million
            + Decimal(str(output_tokens)) * self.output_usd_per_million
        ) / 1_000_000
        return format(usd.normalize(), "f")

    def plan(self) -> dict[str, object]:
        return {
            "provider": self.provider.value,
            "model": self.model,
            "max_requests": 1,
            "max_retries": 0,
            "input_token_reservation": self.input_reservation,
            "max_output_tokens": _OUTPUT_LIMIT,
            "provider_timeout_seconds": _PROVIDER_TIMEOUT,
            "runtime_target_seconds": _RUNTIME_SECONDS,
            "budget_based_max_usd": self.estimate(
                self.input_reservation, _OUTPUT_LIMIT
            ),
        }


_TARGETS = {
    Provider.OPENAI: SmokeTarget(
        Provider.OPENAI,
        "gpt-5.4-mini-2026-03-17",
        Decimal("0.75"),
        Decimal("4.50"),
    ),
    Provider.COHERE: SmokeTarget(
        Provider.COHERE,
        "command-r7b-12-2024",
        Decimal("0.0375"),
        Decimal("0.15"),
    ),
}


class _SmokeResponse(Contract):
    status: Literal["ok"]


class SmokeAdapter(ModelProvider, Protocol):
    def close(self) -> None: ...


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        self.exit(
            2, "Invalid smoke-test arguments. Use --help to see the requirements.\n"
        )


def _settings(provider: Provider, model: str) -> ProviderSettings:
    return ProviderSettings(
        openai_model=model if provider is Provider.OPENAI else None,
        cohere_model=model if provider is Provider.COHERE else None,
        model_timeout_seconds=_PROVIDER_TIMEOUT,
        retrieval_timeout_seconds=_PROVIDER_TIMEOUT,
        retry_initial_seconds=0,
        retry_max_seconds=0,
    )


def _adapter(provider: Provider, model: str) -> SmokeAdapter:
    variable = "OPENAI_API_KEY" if provider is Provider.OPENAI else "COHERE_API_KEY"
    value = getenv(variable)
    if not value:
        raise ProviderError(provider, ErrorKind.AUTHENTICATION)
    key = SecretStr(value)
    credentials = ProviderCredentials(
        openai_api_key=key if provider is Provider.OPENAI else None,
        cohere_api_key=key if provider is Provider.COHERE else None,
        firecrawl_api_key=None,
    )
    if provider is Provider.OPENAI:
        from web_research_agent.tools.openai_provider import OpenAIProvider

        return OpenAIProvider.from_settings(_settings(provider, model), credentials)
    from web_research_agent.tools.cohere_provider import CohereProvider

    return CohereProvider.from_settings(_settings(provider, model), credentials)


def _reconciled(
    usage: ProviderUsage, reported: TokenUsage | None, input_reservation: int
) -> bool:
    if usage.attempts != 1 or usage.retries != 0:
        return False
    usage_report = reported or TokenUsage()
    known_input = usage_report.input_tokens
    known_output = usage_report.total_output_tokens
    expected_input = input_reservation if known_input is None else known_input
    expected_output = (
        max(_OUTPUT_LIMIT, usage_report.reasoning_tokens or 0)
        if known_output is None
        else known_output
    )
    return (
        usage.input_tokens == expected_input
        and usage.output_tokens == expected_output
        and usage.reasoning_tokens == usage_report.reasoning_tokens
        and usage.usage_estimated == (known_input is None or known_output is None)
    )


def _cost(
    target: SmokeTarget,
    usage: ProviderUsage,
    reported: TokenUsage | None,
) -> tuple[str | None, str | None]:
    if reported is not None and reported.billed_units is not None:
        billed = reported.billed_units
        if billed.input_tokens is not None and billed.output_tokens is not None:
            return target.estimate(
                billed.input_tokens, billed.output_tokens
            ), "provider_billed_units"
    if usage.input_tokens is None or usage.output_tokens is None:
        return None, None
    basis = (
        "controller_estimated_tokens"
        if usage.usage_estimated
        else "provider_reported_tokens"
    )
    return target.estimate(usage.input_tokens, usage.output_tokens), basis


def _run(target: SmokeTarget) -> tuple[int, dict[str, object]]:
    limit = ModelBudget(
        max_calls=1,
        input_tokens=target.input_reservation,
        output_tokens=_OUTPUT_LIMIT,
        max_output_per_call=_OUTPUT_LIMIT,
    )
    disabled = ModelBudget(
        max_calls=0,
        input_tokens=target.input_reservation,
        output_tokens=_OUTPUT_LIMIT,
        max_output_per_call=_OUTPUT_LIMIT,
    )
    controller = ExecutionController(
        ExecutionBudget(
            max_retries=0,
            runtime_seconds=_RUNTIME_SECONDS,
            finalization_seconds=_FINALIZATION_SECONDS,
            openai=limit if target.provider is Provider.OPENAI else disabled,
            cohere=limit if target.provider is Provider.COHERE else disabled,
        ),
        _settings(target.provider, target.model),
    )
    response: ModelReply | None = None
    reported: TokenUsage | None = None
    failure: ErrorKind | None = None
    previous_logging = logging.getLogger().manager.disable
    logging.disable(max(previous_logging, logging.CRITICAL))
    try:
        with closing(_adapter(target.provider, target.model)) as adapter:
            response = controller.complete(
                target.provider,
                adapter,
                ModelCall(
                    prompt='Return the JSON object {"status":"ok"}.',
                    estimated_input_tokens=target.input_reservation,
                    output_type=_SmokeResponse,
                ),
            )
            reported = response.usage
    except ProviderError as exc:
        failure, reported = exc.kind, exc.usage
    except Exception:  # noqa: BLE001 - the CLI must not print raw SDK or credential errors.
        failure = ErrorKind.PROVIDER_FAILURE
    finally:
        logging.disable(previous_logging)

    usage = (
        controller.usage.openai
        if target.provider is Provider.OPENAI
        else controller.usage.cohere
    )
    cost, cost_basis = _cost(target, usage, reported)
    checks = {
        "structured_output_accepted": response is not None,
        "local_schema_validated": response is not None
        and isinstance(response.structured, _SmokeResponse),
        "response_normalized": response is not None and bool(response.text.strip()),
        "latency_measured": usage.latency_seconds is not None,
        "token_reconciliation": _reconciled(usage, reported, target.input_reservation),
    }
    if failure is None and not all(checks.values()):
        failure = ErrorKind.INVALID_RESPONSE
    return (0 if failure is None else 1), {
        **target.plan(),
        "mode": "live",
        "failure": failure.value if failure is not None else None,
        "checks": checks,
        "provider_reported_usage": (
            reported.model_dump(
                include={"input_tokens", "output_tokens", "reasoning_tokens"}
            )
            if reported is not None
            else None
        ),
        "billed_units": (
            reported.billed_units.model_dump()
            if reported is not None and reported.billed_units is not None
            else None
        ),
        "reconciled_usage": usage.model_dump(),
        "estimated_cost_usd": cost,
        "estimated_cost_basis": cost_basis,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(prog="python -m web_research_agent.smoke")
    parser.add_argument("--provider", required=True, choices=("openai", "cohere"))
    parser.add_argument(
        "--model", required=True, help="Exact model ID in the priced smoke plan"
    )
    parser.add_argument(
        "--live", action="store_true", help="Explicitly authorize one billable request"
    )
    parser.add_argument(
        "--cohere-followup",
        action="store_true",
        help="Use the approved 1,024-token Cohere follow-up input reservation",
    )
    try:
        args = parser.parse_args(argv)
        target = _TARGETS[Provider(args.provider)]
        if args.model != target.model:
            parser.error("No verified pricing plan for the specified model")
        if args.cohere_followup:
            if target.provider is not Provider.COHERE:
                parser.error("Follow-up reservation is available only for Cohere")
            target = replace(
                target, input_reservation=_COHERE_FOLLOWUP_INPUT_RESERVATION
            )
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    code, output = _run(target) if args.live else (0, {**target.plan(), "mode": "plan"})
    print(json.dumps(output, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
