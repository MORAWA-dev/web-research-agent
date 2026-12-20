from datetime import UTC, datetime

import httpx
import pytest

from web_research_agent.langfuse_transport import LangfuseConnection, TelemetryError

PROJECT = "c" * 25
ENV = {
    "LANGFUSE_BASE_URL": "https://us.cloud.langfuse.com/",
    "LANGFUSE_PUBLIC_KEY": PROJECT,
    "LANGFUSE_SECRET_KEY": "sk-lf-fixture",
}


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"LANGFUSE_BASE_URL": ""}, "missing_host"),
        ({"LANGFUSE_BASE_URL": "https://user@us.cloud.langfuse.com"}, "invalid_host"),
        ({"LANGFUSE_HOST": "https://cloud.langfuse.com"}, "conflicting_hosts"),
        ({"LANGFUSE_PROJECT_ID": "c" + "b" * 24}, "conflicting_project_ids"),
        ({"LANGFUSE_PUBLIC_KEY": "pk-lf-fixture"}, "invalid_or_missing_project_id"),
        ({"LANGFUSE_SECRET_KEY": " sk-lf-fixture"}, "invalid_or_missing_secret"),
        ({"LANGFUSE_OTEL_TRACES_EXPORT_PATH": "override"}, "unsupported_path_override"),
    ],
)
def test_invalid_configuration_fails_closed(overrides, error) -> None:
    with pytest.raises(TelemetryError, match=error):
        LangfuseConnection.from_environment({**ENV, **overrides})


def test_ingestion_and_readback_share_regional_project_auth(monkeypatch) -> None:
    requests = []
    constructor = httpx.Client

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "POST":
            assert request.content == b"encoded trace"
            return httpx.Response(200, content=b"")
        return httpx.Response(200, json={"data": []})

    def client(**kwargs):
        assert kwargs["trust_env"] is False and kwargs["follow_redirects"] is False
        return constructor(**kwargs, transport=httpx.MockTransport(handle))

    monkeypatch.setattr(httpx, "Client", client)
    settings = LangfuseConnection.from_environment(
        {
            **ENV,
            "LANGFUSE_PUBLIC_KEY": "pk-lf-fixture",
            "LANGFUSE_PROJECT_ID": PROJECT,
        }
    )
    settings.ingest(b"encoded trace")
    at = datetime(2025, 1, 1, tzinfo=UTC)
    assert settings.observations("b" * 32, at, at, {"provider"}) == {"data": []}
    assert [(r.method, r.url.host, r.url.path) for r in requests] == [
        ("POST", "us.cloud.langfuse.com", "/api/public/otel/v1/traces"),
        ("GET", "us.cloud.langfuse.com", "/api/public/v2/observations"),
    ]
    assert all(r.headers["authorization"] == "Bearer sk-lf-fixture" for r in requests)
    assert all(r.headers["langfuse-project-id"] == PROJECT for r in requests)
    assert requests[0].headers["x-langfuse-ingestion-version"] == "4"
    assert PROJECT not in repr(settings) and "sk-lf-fixture" not in repr(settings)


@pytest.mark.parametrize(
    ("status", "content", "category"),
    [
        (401, b"private value", "ingestion_http_401"),
        (429, b"", "ingestion_http_429"),
        (503, b"", "ingestion_http_503"),
        (307, b"", "ingestion_http_307"),
        (200, b"\x0a\x02\x08\x01", "ingestion_rejected_spans"),
        (200, b"\xff", "ingestion_ack_unrecognized"),
    ],
)
def test_ingestion_failures_are_safe_and_never_retried(
    monkeypatch, status, content, category
) -> None:
    calls = []
    constructor = httpx.Client

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, content=content)

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: constructor(**kwargs, transport=httpx.MockTransport(handle)),
    )
    with pytest.raises(TelemetryError, match=category) as caught:
        LangfuseConnection.from_environment(ENV).ingest(b"encoded trace")
    assert len(calls) == 1
    assert "private value" not in str(caught.value)


@pytest.mark.parametrize("acknowledged", [True, False])
def test_ingestion_acknowledgement_does_not_verify_receipt(
    tmp_path, monkeypatch, capsys, acknowledged: bool
) -> None:
    import json

    from web_research_agent import telemetry_smoke

    connection = LangfuseConnection.from_environment(ENV)
    monkeypatch.setattr(LangfuseConnection, "from_environment", lambda: connection)
    monkeypatch.setattr(telemetry_smoke, "sleep", lambda _: None)
    calls = []

    def export(trace_id, events, root, *, connection):
        calls.append(("ingest", trace_id, connection))
        if not acknowledged:
            raise TelemetryError("ingestion_ack_unrecognized")

    def read(self, trace_id, started, ended, metadata):
        calls.append(("read", trace_id, self))
        return {"data": []}

    monkeypatch.setattr(telemetry_smoke, "export_langfuse", export)
    monkeypatch.setattr(LangfuseConnection, "observations", read)
    assert telemetry_smoke.main(["--output-dir", str(tmp_path), "--export"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["research_exit"] == 0
    assert report["ingestion_status"] == ("accepted" if acknowledged else "unconfirmed")
    assert report["remote_receipt_verified"] is False
    trace = report["preview"]["trace_id"]
    assert calls == [("ingest", trace, connection), ("read", trace, connection)]


def test_remote_audit_accepts_only_expected_infrastructure_metadata() -> None:
    from importlib.metadata import version

    from web_research_agent.telemetry import Metadata
    from web_research_agent.telemetry_smoke import _audit

    connection = LangfuseConnection.from_environment(ENV)
    trace = "a" * 32
    root = {
        "id": "root",
        "name": "research.run",
        "traceId": trace,
        "isRootObservation": True,
        "projectId": PROJECT,
        "metadata": {
            "status": "completed",
            "resourceAttributes.service.name": "web-research-agent",
            "scope.name": "langfuse-sdk",
            "scope.version": version("langfuse"),
        },
    }
    expected: dict[str, list[Metadata]] = {"research.run": [{"status": "completed"}]}
    body = {"data": [root]}
    assert _audit(body, trace, expected, connection)["redaction_verified"] is True
    assert _audit(body, trace, expected, connection)["unexpected_metadata_keys"] == 0
    metadata = root["metadata"]
    assert isinstance(metadata, dict)
    metadata["scope.name"] = "unexpected"
    assert _audit(body, trace, expected, connection)["unexpected_metadata_keys"] == 1
