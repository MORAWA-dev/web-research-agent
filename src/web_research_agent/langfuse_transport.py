"""Explicit regional, single-attempt Langfuse transport."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from os import environ
from urllib.parse import urlsplit

import httpx


class TelemetryError(Exception):
    def __init__(self, category: str) -> None:
        self.category = category
        super().__init__(category)


def _origin(value: str) -> str:
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
            or any(character.isspace() for character in value)
            or parsed.port == 0
        ):
            raise ValueError
    except ValueError:
        raise TelemetryError("invalid_host") from None
    return f"https://{parsed.netloc.lower()}"


@dataclass(frozen=True)
class LangfuseConnection:
    base_url: str
    project_id: str = field(repr=False)
    secret_key: str = field(repr=False)

    @classmethod
    def from_environment(
        cls, values: Mapping[str, str] = environ
    ) -> "LangfuseConnection":
        base = values.get("LANGFUSE_BASE_URL")
        host = values.get("LANGFUSE_HOST")
        if not (destination := base or host):
            raise TelemetryError("missing_host")
        origin = _origin(destination)
        if base and host and origin != _origin(host):
            raise TelemetryError("conflicting_hosts")
        if values.get("LANGFUSE_OTEL_TRACES_EXPORT_PATH"):
            raise TelemetryError("unsupported_path_override")

        project = values.get("LANGFUSE_PROJECT_ID")
        legacy = values.get("LANGFUSE_PUBLIC_KEY", "")
        if not project and re.fullmatch(r"c[a-z0-9]{20,31}", legacy):
            project = legacy
        if not project or not re.fullmatch(r"c[a-z0-9]{20,31}", project):
            raise TelemetryError("invalid_or_missing_project_id")
        if re.fullmatch(r"c[a-z0-9]{20,31}", legacy) and legacy != project:
            raise TelemetryError("conflicting_project_ids")
        secret = values.get("LANGFUSE_SECRET_KEY", "")
        if not re.fullmatch(r"sk-lf-[A-Za-z0-9_-]+", secret):
            raise TelemetryError("invalid_or_missing_secret")
        return cls(origin, project, secret)

    def _request(self, method: str, path: str, **kwargs: object) -> httpx.Response:
        # No proxies, redirects, or transport retries. Credentials never enter error text.
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=10,
                trust_env=False,
                follow_redirects=False,
                headers={
                    "Authorization": f"Bearer {self.secret_key}",
                    "langfuse-project-id": self.project_id,
                },
            ) as client:
                if method == "POST":
                    payload = kwargs["content"]
                    assert isinstance(payload, bytes)
                    return client.post(
                        path,
                        content=payload,
                        headers={
                            "Content-Type": "application/x-protobuf",
                            "x-langfuse-ingestion-version": "4",
                        },
                    )
                params = kwargs["params"]
                assert isinstance(params, dict)
                return client.get(path, params=params)
        except httpx.HTTPError:
            raise TelemetryError("transport_failure") from None

    def ingest(self, payload: bytes) -> None:
        from google.protobuf.json_format import Parse, ParseError  # type: ignore[import-untyped]
        from google.protobuf.message import DecodeError  # type: ignore[import-untyped]
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
            ExportTraceServiceResponse,
        )

        response = self._request("POST", "/api/public/otel/v1/traces", content=payload)
        if response.status_code != 200:
            raise TelemetryError(f"ingestion_http_{response.status_code}")
        if response.content:
            try:
                if response.headers.get("content-type", "").split(";")[
                    0
                ] == "application/json" or response.content.lstrip().startswith(b"{"):
                    result = Parse(response.text, ExportTraceServiceResponse())
                else:
                    result = ExportTraceServiceResponse.FromString(response.content)
            except (DecodeError, ParseError):
                raise TelemetryError("ingestion_ack_unrecognized") from None
            if result.partial_success.rejected_spans:
                raise TelemetryError("ingestion_rejected_spans")

    def observations(
        self, trace_id: str, started: datetime, ended: datetime, metadata: set[str]
    ) -> object:
        response = self._request(
            "GET",
            "/api/public/v2/observations",
            params={
                "traceId": trace_id,
                "fromStartTime": started.isoformat(),
                "toStartTime": ended.isoformat(),
                "limit": "64",
                "fields": "core,basic,io,metadata,model,usage,prompt,metrics,trace_context",
                "expandMetadata": ",".join(sorted(metadata)),
            },
        )
        if response.status_code != 200:
            raise TelemetryError(f"readback_http_{response.status_code}")
        try:
            return response.json()
        except ValueError:
            raise TelemetryError("invalid_readback_response") from None
