from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from math import isfinite
from time import monotonic, sleep
from typing import Literal, Protocol, Self, TypeVar

from pydantic import BaseModel, Field, model_validator

from web_research_agent.config import ProviderSettings
from web_research_agent.schemas import (
    Contract,
    ExecutionBudget,
    ModelBudget,
    NonnegativeInt,
    NonnegativeNumber,
    PositiveInt,
    ProviderUsage,
    UsageMetrics,
)


class Provider(StrEnum):
    FIXTURE = "fixture"
    FIRECRAWL = "firecrawl"
    DIRECT = "direct"
    COHERE = "cohere"
    OPENAI = "openai"


class ErrorKind(StrEnum):
    SOURCE_POLICY = "source_policy"
    DNS = "dns_failure"
    TLS = "tls_failure"
    NETWORK = "network_failure"
    ACCESS = "access_denied"
    HTTP_STATUS = "http_status"
    RESPONSE_LIMIT = "response_limit"
    AUTHENTICATION = "authentication"
    NOT_FOUND = "not_found"
    INVALID_REQUEST = "invalid_request"
    INVALID_RESPONSE = "invalid_response"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    TRANSIENT = "transient"
    DEADLINE = "deadline"
    BUDGET = "budget"
    PROVIDER_FAILURE = "provider_failure"


_RETRYABLE = {ErrorKind.RATE_LIMIT, ErrorKind.TIMEOUT, ErrorKind.TRANSIENT}


class ProviderError(Exception):
    """Expose only predefined provider and failure categories."""

    def __init__(
        self,
        provider: Provider,
        kind: ErrorKind,
        *,
        retry_after_seconds: float | None = None,
        usage: TokenUsage | None = None,
    ) -> None:
        self.provider = Provider(provider)
        self.kind = ErrorKind(kind)
        self.usage = usage
        self.retry_after_seconds = (
            retry_after_seconds
            if retry_after_seconds is not None
            and isfinite(retry_after_seconds)
            and retry_after_seconds >= 0
            else None
        )
        super().__init__(f"{self.provider.value}: {self.kind.value}")


Item = TypeVar("Item")
Page_co = TypeVar("Page_co", covariant=True)


class RetrievalProvider(Protocol[Page_co]):
    def retrieve(self, url: str, *, timeout_seconds: float) -> Page_co: ...


class ModelCall(Contract):
    prompt: str = Field(repr=False, exclude=True)
    estimated_input_tokens: PositiveInt
    output_type: type[BaseModel] | None = Field(default=None, repr=False, exclude=True)
    system_prompt: str | None = Field(default=None, repr=False, exclude=True)


class BilledUnits(Contract):
    input_tokens: NonnegativeNumber | None = None
    output_tokens: NonnegativeNumber | None = None


class TokenUsage(Contract):
    input_tokens: NonnegativeInt | None = None
    output_tokens: NonnegativeInt | None = None
    reasoning_tokens: NonnegativeInt | None = None
    reasoning_in_output: bool = True
    billed_units: BilledUnits | None = None
    cost_usd: NonnegativeNumber | None = None
    cost_kind: Literal["measured", "estimated"] | None = None

    @property
    def total_output_tokens(self) -> int | None:
        if self.output_tokens is None or self.reasoning_in_output:
            return self.output_tokens
        return self.output_tokens + (self.reasoning_tokens or 0)

    @model_validator(mode="after")
    def validate_accounting(self) -> Self:
        if (
            self.reasoning_in_output
            and self.output_tokens is not None
            and self.reasoning_tokens is not None
            and self.reasoning_tokens > self.output_tokens
        ):
            raise ValueError("Included reasoning tokens exceed total output")
        if (self.cost_usd is None) != (self.cost_kind is None):
            raise ValueError("Reported cost requires its measurement kind")
        return self


class ModelReply(Contract):
    text: str = Field(repr=False, exclude=True)
    usage: TokenUsage | None = None
    structured: BaseModel | None = Field(default=None, repr=False, exclude=True)


class ModelProvider(Protocol):
    def complete(
        self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
    ) -> ModelReply: ...


def _safe_error(provider: Provider, error: Exception) -> ProviderError:
    if isinstance(error, ProviderError):
        return ProviderError(
            provider,
            error.kind,
            retry_after_seconds=error.retry_after_seconds,
            usage=error.usage,
        )
    if isinstance(error, TimeoutError):
        return ProviderError(provider, ErrorKind.TIMEOUT)
    if isinstance(error, ConnectionError):
        return ProviderError(provider, ErrorKind.TRANSIENT)
    if isinstance(error, LookupError):
        return ProviderError(provider, ErrorKind.NOT_FOUND)
    return ProviderError(provider, ErrorKind.PROVIDER_FAILURE)


def _sum_count[T: (int, float)](previous: T | None, reported: T | None) -> T | None:
    return (
        previous
        if reported is None
        else reported
        if previous is None
        else previous + reported
    )


def _model_usage(
    previous: ProviderUsage,
    reported: TokenUsage | None,
    reservation: tuple[int, int],
) -> dict[str, object]:
    reported = reported or TokenUsage()
    reserved_input, reserved_output = reservation
    missing = reported.input_tokens is None or reported.output_tokens is None
    reasoning = reported.reasoning_tokens
    output = reported.total_output_tokens
    if output is None:
        output = max(reserved_output, reasoning or 0)
    cost = previous.cost_usd
    if reported.cost_usd is not None:
        cost = (cost or 0.0) + reported.cost_usd
    cost_kind = (
        "estimated"
        if "estimated" in {previous.cost_kind, reported.cost_kind}
        else reported.cost_kind or previous.cost_kind
    )
    billed = reported.billed_units or BilledUnits()
    return {
        "input_tokens": (previous.input_tokens or 0)
        + (reserved_input if reported.input_tokens is None else reported.input_tokens),
        "output_tokens": (previous.output_tokens or 0) + output,
        "reasoning_tokens": (
            None
            if previous.reasoning_tokens is None and reasoning is None
            else (previous.reasoning_tokens or 0) + (reasoning or 0)
        ),
        "usage_estimated": previous.usage_estimated or missing,
        "missing_usage": previous.missing_usage or missing,
        "cost_usd": cost,
        "cost_kind": cost_kind,
        "missing_cost": previous.missing_cost or reported.cost_usd is None,
        "reported_input_tokens": _sum_count(
            previous.reported_input_tokens, reported.input_tokens
        ),
        "reported_output_tokens": _sum_count(
            previous.reported_output_tokens, reported.total_output_tokens
        ),
        "billed_input_tokens": _sum_count(
            previous.billed_input_tokens, billed.input_tokens
        ),
        "billed_output_tokens": _sum_count(
            previous.billed_output_tokens, billed.output_tokens
        ),
        "missing_billed_units": previous.missing_billed_units
        or billed.input_tokens is None
        or billed.output_tokens is None,
    }


class ExecutionController:
    """Single owner of per-run provider limits and attempted work."""

    def __init__(
        self,
        budget: ExecutionBudget,
        settings: ProviderSettings,
        *,
        clock: Callable[[], float] = monotonic,
        wait: Callable[[float], None] = sleep,
        on_usage: Callable[[Provider, ProviderUsage], None] | None = None,
        on_attempt: Callable[
            [Provider, int, float, ErrorKind | None, ProviderUsage, tuple[int, int]],
            None,
        ]
        | None = None,
    ) -> None:
        self._budget = budget
        self._settings = settings
        self._clock = clock
        self._wait = wait
        self._on_usage = on_usage
        self._on_attempt = on_attempt
        self._deadline = clock() + budget.runtime_seconds - budget.finalization_seconds
        self._usage = {provider: ProviderUsage() for provider in Provider}

    @property
    def usage(self) -> UsageMetrics:
        return UsageMetrics.model_validate(
            {provider.value: usage for provider, usage in self._usage.items()}
        )

    def expired(self) -> bool:
        return self._remaining() <= 0

    def _remaining(self) -> float:
        return self._deadline - self._clock()

    def retrieve(self, provider: Provider, operation: Callable[[float], Item]) -> Item:
        if provider not in {Provider.FIXTURE, Provider.FIRECRAWL, Provider.DIRECT}:
            raise ProviderError(provider, ErrorKind.INVALID_REQUEST)
        return self._invoke(
            provider, operation, self._settings.retrieval_timeout_seconds
        )

    def complete(
        self, provider: Provider, model: ModelProvider, call: ModelCall
    ) -> ModelReply:
        if getattr(model, "provider", provider) != provider:
            raise ProviderError(provider, ErrorKind.INVALID_REQUEST)
        limits = self._model_limits(provider)
        reservation = (call.estimated_input_tokens, limits.max_output_per_call)

        prepare = getattr(model, "prepare", None)
        if callable(prepare):
            if self.expired():
                raise ProviderError(provider, ErrorKind.DEADLINE)
            self._check_budget(provider, reservation)
            preparation_error = None
            try:
                prepare()
            except Exception as exc:  # noqa: BLE001 - sanitize local client initialization failures.
                preparation_error = _safe_error(provider, exc)
            if preparation_error is not None:
                raise preparation_error from None

        def invoke(timeout: float) -> ModelReply:
            return model.complete(
                call, timeout_seconds=timeout, max_output_tokens=reservation[1]
            )

        return self._invoke(
            provider,
            invoke,
            self._settings.model_timeout_seconds,
            reservation=reservation,
            reported_usage=lambda response: response.usage,
        )

    def _model_limits(self, provider: Provider) -> ModelBudget:
        if provider is Provider.COHERE:
            return self._budget.cohere
        if provider is Provider.OPENAI:
            return self._budget.openai
        raise ProviderError(provider, ErrorKind.INVALID_REQUEST)

    def _check_budget(
        self, provider: Provider, reservation: tuple[int, int] | None
    ) -> None:
        if reservation is None:
            attempts = sum(
                self._usage[item].attempts or 0
                for item in (Provider.FIXTURE, Provider.FIRECRAWL, Provider.DIRECT)
            )
            if attempts >= self._budget.max_retrieval_attempts:
                raise ProviderError(provider, ErrorKind.BUDGET)
            return
        limits = self._model_limits(provider)
        usage = self._usage[provider]
        if (
            (usage.attempts or 0) >= limits.max_calls
            or (usage.input_tokens or 0) + reservation[0] > limits.input_tokens
            or (usage.output_tokens or 0) + reservation[1] > limits.output_tokens
        ):
            raise ProviderError(provider, ErrorKind.BUDGET)

    def _record(self, provider: Provider, values: dict[str, object]) -> None:
        usage = ProviderUsage.model_validate(
            {**self._usage[provider].model_dump(), **values}
        )
        self._usage[provider] = usage
        if self._on_usage is not None:
            self._on_usage(provider, usage)

    def _invoke(
        self,
        provider: Provider,
        operation: Callable[[float], Item],
        timeout_limit: float,
        *,
        reservation: tuple[int, int] | None = None,
        reported_usage: Callable[[Item], TokenUsage | None] | None = None,
    ) -> Item:
        backoff = self._settings.retry_initial_seconds
        retries = 0 if provider is Provider.DIRECT else self._budget.max_retries
        for retry in range(retries + 1):
            if self.expired():
                raise ProviderError(provider, ErrorKind.DEADLINE)
            self._check_budget(provider, reservation)
            previous = self._usage[provider]
            pending = (
                _model_usage(previous, None, reservation)
                if reservation is not None
                else {}
            )
            self._record(
                provider,
                {
                    **pending,
                    "attempts": (previous.attempts or 0) + 1,
                    "retries": previous.retries + int(retry > 0),
                },
            )
            started = self._clock()
            remaining = self._deadline - started
            if remaining <= 0:
                self._usage[provider] = previous
                if self._on_usage is not None:
                    self._on_usage(provider, previous)
                raise ProviderError(provider, ErrorKind.DEADLINE)
            timeout = min(timeout_limit, remaining)
            failure: ProviderError | None
            try:
                response = operation(timeout)
                reported = (
                    reported_usage(response) if reported_usage is not None else None
                )
            except Exception as exc:  # noqa: BLE001 - raw provider exceptions cannot cross this boundary.
                failure = _safe_error(provider, exc)
                reported = failure.usage
            else:
                failure = None
            elapsed = self._clock() - started
            actual = (
                _model_usage(previous, reported, reservation)
                if reservation is not None
                else {}
            )
            self._record(
                provider,
                {
                    **actual,
                    "latency_seconds": (previous.latency_seconds or 0) + elapsed,
                },
            )
            rejected = None
            if reservation is not None:
                actual_usage = self._usage[provider]
                limits = self._model_limits(provider)
                input_tokens = actual_usage.input_tokens or 0
                output_tokens = actual_usage.output_tokens or 0
                if (
                    input_tokens > limits.input_tokens
                    or output_tokens > limits.output_tokens
                    or output_tokens - (previous.output_tokens or 0) > reservation[1]
                ):
                    rejected = ErrorKind.BUDGET
            if rejected is None and self.expired():
                rejected = ErrorKind.DEADLINE
            if failure is None and elapsed > timeout:
                failure = ProviderError(provider, ErrorKind.TIMEOUT, usage=reported)
            if reservation is not None and self._on_attempt is not None:
                try:
                    self._on_attempt(
                        provider,
                        (previous.attempts or 0) + 1,
                        elapsed,
                        rejected or (failure.kind if failure else None),
                        ProviderUsage.model_validate(
                            {
                                **_model_usage(ProviderUsage(), reported, reservation),
                                "attempts": 1,
                            }
                        ),
                        reservation,
                    )
                except Exception:  # noqa: BLE001, S110 - observability cannot change provider behavior.
                    pass
            if rejected is not None:
                raise ProviderError(provider, rejected, usage=reported) from None
            if failure is None:
                return response
            if failure.kind not in _RETRYABLE or retry == retries:
                raise failure from None
            try:
                self._check_budget(provider, reservation)
            except ProviderError as exc:
                raise ProviderError(provider, exc.kind, usage=reported) from None
            delay = max(backoff, failure.retry_after_seconds or 0.0)
            if delay >= self._remaining():
                raise ProviderError(
                    provider, ErrorKind.DEADLINE, usage=reported
                ) from None
            self._wait(delay)
            backoff = min(self._settings.retry_max_seconds, backoff * 2)
        raise AssertionError("Retry loop must produce a result or a typed failure")
