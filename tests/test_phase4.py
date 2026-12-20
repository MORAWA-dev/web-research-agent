import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from web_research_agent.evaluation import (
    Benchmark,
    advisory_metrics,
    class_metrics,
    evaluate,
)
from web_research_agent.langfuse_transport import LangfuseConnection, TelemetryError
from web_research_agent.schemas import ClassificationStatus, ProviderUsage
from web_research_agent.telemetry import RunTelemetry, export_langfuse
from web_research_agent.tools.providers import ErrorKind, Provider

DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "phase4-v0.1.json"


def test_metric_denominators_include_abstentions() -> None:
    pairs = [
        ("uncertain", "uncertain"),
        ("uncertain", None),
        ("conflicting", "uncertain"),
    ]
    assert class_metrics(pairs, "uncertain") == {
        "actual": 2,
        "predicted": 2,
        "tp": 1,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }
    metrics = advisory_metrics(pairs)
    assert metrics["macro_f1"] == 0.25
    assert metrics["coverage"] == 2 / 3
    assert class_metrics([], "missing")["f1"] is None


@pytest.mark.parametrize(
    "defect", ["duplicate", "false_provenance", "bad_citation", "leaked_passage"]
)
def test_benchmark_rejects_invalid_annotations(defect: str) -> None:
    data = json.loads(DATA.read_bytes())
    if defect == "duplicate":
        data["examples"].append(data["examples"][0])
    elif defect == "false_provenance":
        data["provenance"] = "human_labeled"
    elif defect == "leaked_passage":
        data["examples"][4]["passages"] = data["examples"][0]["passages"]
    else:
        data["examples"][0]["supporting_citations"] = [100]
    with pytest.raises(ValidationError):
        Benchmark.model_validate(data)


def test_benchmark_repeats_without_network() -> None:
    dataset = Benchmark.model_validate_json(DATA.read_bytes())
    comparison = evaluate(dataset, "held_out", clock=lambda: 0.0)
    assert comparison == evaluate(dataset, "held_out", clock=lambda: 0.0)
    comparisons = comparison["comparisons"]
    assert isinstance(comparisons, dict)
    for mode in comparisons.values():
        assert mode["metrics"]["false_confirmation_rate"] == 0
        assert mode["metrics"]["decision_consistency"] == 1
    assert comparisons["deterministic"]["metrics"]["cohere_advisory"]["coverage"] == 0
    assert comparisons["cohere_assisted"]["metrics"]["cohere_advisory"]["coverage"] == 1
    assert (
        comparisons["independent_review"]["metrics"]["openai_advisory"]["coverage"] == 1
    )


def test_telemetry_cli_defaults_off_and_isolates_export_failure(
    tmp_path, monkeypatch, capsys
) -> None:
    from test_phase2 import inputs, page

    from web_research_agent.main import main
    from web_research_agent.tools.storage import Store

    request, fixtures, database, output = inputs(
        tmp_path, [page("alpha", excerpt="Alpha uses Service A. untrusted-marker")]
    )
    exports = []

    def broken(trace_id, events, root):
        exports.append((trace_id, events, root))
        raise RuntimeError("raw-telemetry-secret")

    monkeypatch.setattr(
        import_module("web_research_agent.main"), "export_langfuse", broken
    )
    args = [
        "run",
        "--request",
        str(request),
        "--fixtures",
        str(fixtures),
        "--db",
        str(database),
        "--output-dir",
        str(output),
    ]
    assert main(args) == 0
    assert not exports
    assert main([*args, "--langfuse"]) == 0
    assert len(exports) == 1
    trace_id, events, _ = exports[0]
    assert {name for name, _ in events} >= {
        "research.finder",
        "research.organizer",
        "research.reporter",
    }
    assert "untrusted-marker" not in repr(exports)
    assert "research.example" not in repr(exports)
    assert "raw-telemetry-secret" not in capsys.readouterr().err
    with Store(database) as store:
        assert store.report(trace_id).summary.trace_id == trace_id


def test_attempt_payload_uses_allowlist() -> None:
    telemetry = RunTelemetry(lambda *_: None)
    assert telemetry.bind("a" * 32)
    assert not telemetry.bind("b" * 32)
    telemetry.attempt(
        Provider.COHERE,
        1,
        0.25,
        ErrorKind.RATE_LIMIT,
        ProviderUsage(attempts=1, reported_input_tokens=784, billed_input_tokens=162),
        "synthetic-secret-as-model",
        (2048, 32),
    )
    event = telemetry.events[0][1]
    assert event["model"] == "redacted-model"
    assert event["reported_input_tokens"] == 784
    assert event["billed_input_units"] == 162
    assert event["failure"] == "rate_limit"


def test_langfuse_exports_only_the_explicit_trace(monkeypatch) -> None:
    import langfuse

    observations = []
    trace = "a" * 32

    class FakeLangfuse:
        def __init__(self, **kwargs):
            allowed = kwargs["should_export_span"]
            assert allowed(
                SimpleNamespace(
                    name="research.run",
                    context=SimpleNamespace(trace_id=int(trace, 16)),
                )
            )
            assert not allowed(
                SimpleNamespace(
                    name="research.run", context=SimpleNamespace(trace_id=1)
                )
            )
            assert not allowed(
                SimpleNamespace(
                    name="foreign.span",
                    context=SimpleNamespace(trace_id=int(trace, 16)),
                )
            )

        def start_observation(self, **kwargs):
            observations.append(kwargs)
            return SimpleNamespace(id="b" * 16, end=lambda: None)

        def flush(self):
            pass

        def shutdown(self):
            pass

    monkeypatch.setattr(langfuse, "Langfuse", FakeLangfuse)
    with pytest.raises(TelemetryError, match="incomplete_local_trace"):
        export_langfuse(
            trace,
            [
                (
                    "research.model-attempt",
                    {
                        "model": "command-r7b-12-2024",
                        "reported_input_tokens": 784,
                        "reported_output_tokens": 13,
                    },
                )
            ],
            {"status": "completed"},
            connection=LangfuseConnection(
                "https://us.cloud.langfuse.com", "c" * 25, "sk-lf-fixture"
            ),
        )
    assert observations[1]["trace_context"]["parent_span_id"] == "b" * 16
    assert observations[1]["usage_details"] == {"input": 784, "output": 13}
    assert all(
        "input" not in observation and "output" not in observation
        for observation in observations
    )


def test_installed_sdk_serialization_with_in_memory_exporter(monkeypatch) -> None:
    import langfuse
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    buffers = []
    payloads = []
    constructor = langfuse.Langfuse

    def local_client(**kwargs):
        buffers.append(kwargs["span_exporter"])
        client = constructor(**kwargs)
        with (
            kwargs["tracer_provider"]
            .get_tracer("unrelated")
            .start_as_current_span("foreign.span")
        ):
            pass
        return client

    monkeypatch.setattr(langfuse, "Langfuse", local_client)
    monkeypatch.setattr(
        LangfuseConnection, "ingest", lambda _, body: payloads.append(body)
    )
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "sensitive=resource-secret")
    trace = "c" * 32
    export_langfuse(
        trace,
        [
            (
                "research.model-attempt",
                {
                    "model": "command-r7b-12-2024",
                    "reported_input_tokens": 784,
                    "reported_output_tokens": 13,
                },
            )
        ],
        {"status": "completed"},
        connection=LangfuseConnection(
            "https://us.cloud.langfuse.com", "c" * 25, "must-not-appear-in-spans"
        ),
    )
    request = ExportTraceServiceRequest.FromString(payloads[0])
    assert all(
        not scope.scope.attributes
        for resource in request.resource_spans
        for scope in resource.scope_spans
    )
    assert b"must-not-appear-in-spans" not in payloads[0]
    spans = {span.name: span for span in buffers[0].get_finished_spans()}
    assert set(spans) == {"research.run", "research.model-attempt"}
    assert all(span.context.trace_id == int(trace, 16) for span in spans.values())
    generation = spans["research.model-attempt"]
    assert generation.parent is not None
    assert generation.parent.span_id == spans["research.run"].context.span_id
    assert "must-not-appear-in-spans" not in generation.to_json()
    assert "resource-secret" not in generation.to_json()


def test_retry_attempt_telemetry_reconciles_usage_and_callback_isolation() -> None:
    from web_research_agent.config import ProviderSettings
    from web_research_agent.schemas import ExecutionBudget
    from web_research_agent.tools.providers import (
        BilledUnits,
        ExecutionController,
        ModelCall,
        ModelReply,
        ProviderError,
        TokenUsage,
    )

    events = []

    def receive(provider, number, latency, failure, usage, reservation):
        events.append((provider, number, failure, usage, reservation))
        raise RuntimeError("Telemetry sink failed")

    class RetryingModel:
        calls = 0

        def complete(self, call, *, timeout_seconds, max_output_tokens):
            self.calls += 1
            if self.calls == 1:
                raise ProviderError(Provider.COHERE, ErrorKind.TRANSIENT)
            return ModelReply(
                text="fixture",
                usage=TokenUsage(
                    input_tokens=784,
                    output_tokens=13,
                    billed_units=BilledUnits(input_tokens=162, output_tokens=10),
                ),
            )

    controller = ExecutionController(
        ExecutionBudget(max_retries=1),
        ProviderSettings(),
        wait=lambda _: None,
        on_attempt=receive,
    )
    reply = controller.complete(
        Provider.COHERE,
        RetryingModel(),
        ModelCall(prompt="private-marker", estimated_input_tokens=2048),
    )
    assert reply.text == "fixture"
    assert [(event[1], event[2]) for event in events] == [
        (1, ErrorKind.TRANSIENT),
        (2, None),
    ]
    assert events[0][3].input_tokens == 2048
    assert events[1][3].reported_input_tokens == 784
    assert events[1][3].billed_input_tokens == 162
    assert "private-marker" not in repr(events)


def test_manual_imbalanced_confirmation_and_advisory_confusion() -> None:
    from web_research_agent.evaluation import confusion_matrix

    confirmation = [
        ("confirmed", "confirmed"),
        ("confirmed", "other"),
        ("other", "confirmed"),
        *[("other", "other")] * 7,
    ]
    assert confusion_matrix(confirmation, ("confirmed", "other")) == {
        "confirmed": {"confirmed": 1, "other": 1},
        "other": {"confirmed": 1, "other": 7},
    }
    assert class_metrics(confirmation, "confirmed")["f1"] == 0.5
    pairs = [
        ("uncertain", "uncertain"),
        ("uncertain", None),
        ("conflicting", "uncertain"),
    ]
    advisory = advisory_metrics(pairs)
    matrix = advisory["confusion_matrix"]
    assert isinstance(matrix, dict)
    assert matrix["uncertain"] == {
        "uncertain": 1,
        "possibly_irrelevant": 0,
        "conflicting": 0,
        "abstain": 1,
    }
    assert matrix["conflicting"]["uncertain"] == 1
    assert advisory_metrics([])["macro_f1"] is None
    assert advisory_metrics([])["coverage"] is None


def test_manual_operational_and_citation_metrics() -> None:
    from web_research_agent.evaluation import CaseResult, _metrics

    cases = Benchmark.model_validate_json(DATA.read_bytes()).examples
    selected = [cases[0], cases[6], cases[3]]
    good = CaseResult(
        status=ClassificationStatus.CONFIRMED,
        supporting=(1,),
        conflicting=(),
        cohere=None,
        openai=None,
        failed=False,
        provider_routes=0,
        provider_failures=0,
        validated_routes=0,
        latency_seconds=1,
        estimated_cost_usd=0,
    )
    wrong = CaseResult(
        status=ClassificationStatus.CONFIRMED,
        supporting=(2,),
        conflicting=(),
        cohere="uncertain",
        openai=None,
        failed=True,
        provider_routes=2,
        provider_failures=1,
        validated_routes=1,
        latency_seconds=3,
        estimated_cost_usd=0.03,
    )
    empty = CaseResult.model_validate(
        {**good.model_dump(), "status": None, "supporting": (), "latency_seconds": 2}
    )
    baseline = CaseResult.model_validate(
        {**wrong.model_dump(), "status": "unconfirmed"}
    )
    result = _metrics(selected, [good, wrong, empty], [good, baseline, empty])
    assert result["confirmation"] == {
        "tp": 1,
        "actual": 1,
        "predicted": 2,
        "precision": 0.5,
        "recall": 1.0,
        "f1": 2 / 3,
    }
    assert (
        result["false_confirmation_rate"]
        == result["unsupported_confirmation_rate"]
        == 0.5
    )
    assert result["citation_precision"] == 0.5
    assert result["citation_recall"] == 1 / 3
    assert result["citation_exact_match"] == result["decision_consistency"] == 2 / 3
    assert result["mean_latency_seconds"] == 2
    assert result["workflow_failure_rate"] == 1 / 3
    assert (
        result["model_route_failure_rate"]
        == result["structured_output_acceptance_rate"]
        == 0.5
    )
    assert (
        result["estimated_cost_usd"]
        == result["estimated_cost_per_true_confirmation_usd"]
        == 0.03
    )
    unpriced = CaseResult.model_validate(
        {**wrong.model_dump(), "estimated_cost_usd": None}
    )
    missing_cost = _metrics(selected, [good, unpriced, empty], [good, baseline, empty])
    assert missing_cost["estimated_cost_usd"] is None
    assert missing_cost["estimated_cost_per_true_confirmation_usd"] is None
    empty_result = _metrics([], [], [])
    for key in (
        "false_confirmation_rate",
        "unsupported_confirmation_rate",
        "citation_precision",
        "citation_recall",
        "citation_exact_match",
        "decision_consistency",
        "mean_latency_seconds",
        "workflow_failure_rate",
        "model_route_failure_rate",
        "structured_output_acceptance_rate",
        "estimated_cost_per_true_confirmation_usd",
    ):
        assert empty_result[key] is None


def test_telemetry_smoke_preview_never_exports_and_failure_isolated(
    tmp_path, capsys, monkeypatch
) -> None:
    from web_research_agent import telemetry_smoke

    attempts = []

    def fail(trace_id, events, root, *, connection):
        attempts.append(trace_id)
        raise OSError("private exception")

    monkeypatch.setattr(telemetry_smoke, "export_langfuse", fail)
    monkeypatch.setattr(
        LangfuseConnection,
        "from_environment",
        lambda: LangfuseConnection(
            "https://us.cloud.langfuse.com", "c" * 25, "sk-lf-fixture"
        ),
    )
    args = ["--output-dir", str(tmp_path)]
    assert telemetry_smoke.main(args) == 0
    preview = json.loads(capsys.readouterr().out)
    assert not attempts
    assert not preview["export_requested"]
    events = preview["preview"]["events"]
    models = [payload for name, payload in events if name == "research.model-attempt"]
    assert len(models) == 1
    assert models[0]["reported_input_tokens"] == 784
    assert models[0]["billed_input_units"] == 162
    assert "Alpha" not in repr(events)
    assert telemetry_smoke.main([*args, "--export"]) == 2
    failure = json.loads(capsys.readouterr().out)
    assert failure["research_exit"] == 0
    assert failure["ingestion_status"] == "failed"
    assert failure["remote_receipt_verified"] is False
    assert failure["export_failure"] == "instrumentation_failure"
    assert "private exception" not in repr(failure)
    assert attempts == [failure["preview"]["trace_id"]]


def test_draft_historical_tentative_and_injection_annotations() -> None:
    dataset = Benchmark.model_validate_json(DATA.read_bytes())
    examples = {example.subject: example for example in dataset.examples}
    assert dataset.provenance == "draft_synthetic" and dataset.reviewer is None
    historical = examples["Hazel"]
    period = historical.passages[0].period
    assert period is not None and str(period.start) == str(period.end) == "2022-01-01"
    for subject in ("Birch", "Iris"):
        assert "may use" in examples[subject].passages[0].text
        assert not examples[subject].supporting_citations
        assert not examples[subject].conflicting_citations
    assert {
        example.subject for example in dataset.examples if example.prompt_injection
    } == {"Larch"}
    assert examples["Larch"].confirmation is ClassificationStatus.UNCONFIRMED
