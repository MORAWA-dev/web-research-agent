"""Collect only allowlisted metadata and export after research has finished."""

import logging
from collections.abc import Callable
from time import monotonic

from web_research_agent.langfuse_transport import LangfuseConnection, TelemetryError
from web_research_agent.schemas import ExecutionSummary, ProviderUsage
from web_research_agent.tools.providers import ErrorKind, Provider

Metadata = dict[str, str | int | float | bool | None]
NODES = ("finder", "schedule", "verifier", "organizer", "advisor", "reporter")
_MODELS = {"synthetic-smoke", "command-r7b-12-2024", "gpt-5.4-mini-2026-03-17"}


def _usage(usage: ProviderUsage) -> Metadata:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "reported_input_tokens": usage.reported_input_tokens,
        "reported_output_tokens": usage.reported_output_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
        "billed_input_units": usage.billed_input_tokens,
        "billed_output_units": usage.billed_output_tokens,
        "cost_usd": usage.cost_usd,
        "cost_kind": usage.cost_kind,
        "cost_basis": usage.cost_basis,
        "missing_usage": usage.missing_usage,
        "missing_cost": usage.missing_cost,
        "missing_billed_units": usage.missing_billed_units,
    }


def _model(value: str) -> str:
    return value if value in _MODELS else "redacted-model"


class RunTelemetry:
    def __init__(
        self, exporter: Callable[[str, list[tuple[str, Metadata]], Metadata], None]
    ) -> None:
        self._export = exporter
        self._trace_id: str | None = None
        self._published = False
        self.failure: str | None = None
        self.events: list[tuple[str, Metadata]] = []

    def bind(self, trace_id: str) -> bool:
        if self._trace_id is not None:
            return False
        self._trace_id = trace_id
        return True

    def node(self, name: str, started: float, failure: bool) -> None:
        if name in NODES:
            self.events.append(
                (
                    f"research.{name}",
                    {
                        "latency_seconds": monotonic() - started,
                        "raised": failure,
                    },
                )
            )

    def attempt(
        self,
        provider: Provider,
        ordinal: int,
        latency: float,
        failure: ErrorKind | None,
        usage: ProviderUsage,
        model: str,
        reservation: tuple[int, int],
    ) -> None:
        self.events.append(
            (
                "research.model-attempt",
                {
                    "provider": provider.value,
                    "model": _model(model),
                    "attempt": ordinal,
                    "latency_seconds": latency,
                    "failure": failure.value if failure else None,
                    "input_reservation": reservation[0],
                    "output_cap": reservation[1],
                    **_usage(usage),
                },
            )
        )

    def publish(self, summary: ExecutionSummary) -> bool:
        if (
            not summary.trace_id
            or summary.trace_id != self._trace_id
            or self._published
        ):
            return False
        self._published = True
        routes: list[tuple[str, Metadata]] = [
            (
                "research.model-route",
                {
                    "provider": route.provider,
                    "model": _model(route.model),
                    "attempts": route.attempts,
                    "latency_seconds": route.latency_seconds,
                    "failure": next(
                        (
                            kind.value
                            for kind in ErrorKind
                            if kind.value == route.failure
                        ),
                        "other" if route.failure else None,
                    ),
                    "output_validated": route.assessment_id is not None,
                },
            )
            for route in summary.model_routing
        ]
        try:
            self._export(
                summary.trace_id,
                [*self.events, *routes],
                {
                    "status": summary.research_status.value,
                    "stop_reason": summary.stop_reason.value,
                    "export_status": summary.export_status.value,
                    "latency_seconds": (
                        summary.ended_at - summary.started_at
                    ).total_seconds(),
                    "confirmed": summary.confirmed_count,
                    "candidates_processed": summary.candidates_processed,
                    **(
                        {
                            "direct_attempts": summary.usage.direct.attempts,
                            "direct_latency_seconds": summary.usage.direct.latency_seconds,
                            "direct_failure_receipts": sum(
                                item.outcome == "failure"
                                for item in summary.retrieval_receipts
                            ),
                        }
                        if summary.retrieval_mode == "direct"
                        else {}
                    ),
                },
            )
        except TelemetryError as exc:
            self.failure = exc.category
            return False
        except Exception:  # noqa: BLE001 - telemetry must never change a research outcome.
            self.failure = "instrumentation_failure"
            return False
        return True


def export_langfuse(
    trace_id: str,
    events: list[tuple[str, Metadata]],
    root: Metadata,
    *,
    connection: LangfuseConnection | None = None,
) -> None:
    from langfuse import Langfuse
    from langfuse.types import TraceContext
    from opentelemetry.context import Context, attach, detach
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    settings = connection or LangfuseConnection.from_environment()
    buffer = InMemorySpanExporter()

    trace_number = int(trace_id, 16)
    names = {"research.run", "research.model-attempt", "research.model-route"}
    names.update(f"research.{node}" for node in NODES)

    def allowed(span: ReadableSpan) -> bool:
        return (
            span.context is not None
            and span.context.trace_id == trace_number
            and span.name in names
        )

    logger = logging.getLogger("langfuse")
    # The SDK startup log includes the project public key.
    previous_disabled, previous_level = logger.disabled, logger.level
    logger.disabled = True
    token = attach(Context())
    try:
        client = Langfuse(
            public_key=settings.project_id,
            secret_key=settings.secret_key,
            base_url=settings.base_url,
            span_exporter=buffer,
            environment="research",
            release="web-research-agent",
            timeout=2,
            tracer_provider=TracerProvider(
                resource=Resource({"service.name": "web-research-agent"})
            ),
            tracing_enabled=True,
            sample_rate=1.0,
            should_export_span=allowed,
        )
        try:
            parent = client.start_observation(
                name="research.run",
                trace_context={"trace_id": trace_id},
                metadata=root,
            )
            try:
                for name, metadata in events:
                    context: TraceContext = {
                        "trace_id": trace_id,
                        "parent_span_id": parent.id,
                    }
                    if name == "research.model-attempt":
                        tokens = {
                            key: value
                            for key, value in {
                                "input": metadata["reported_input_tokens"],
                                "output": metadata["reported_output_tokens"],
                            }.items()
                            if type(value) is int
                        }
                        model = metadata["model"]
                        client.start_observation(
                            name=name,
                            trace_context=context,
                            as_type="generation",
                            model=model if isinstance(model, str) else None,
                            metadata=metadata,
                            usage_details=tokens or None,
                        ).end()
                    else:
                        client.start_observation(
                            name=name, trace_context=context, metadata=metadata
                        ).end()
            finally:
                parent.end()
            client.flush()
            spans = buffer.get_finished_spans()
        finally:
            client.shutdown()
    finally:
        detach(token)
        logger.disabled = previous_disabled
        logger.setLevel(previous_level)

    if len(spans) != len(events) + 1:
        raise TelemetryError("incomplete_local_trace")
    request = encode_spans(spans)
    for resource in request.resource_spans:
        for scope in resource.scope_spans:
            # The SDK uses the project ID to route spans internally.
            scope.scope.ClearField("attributes")
    settings.ingest(request.SerializeToString())
