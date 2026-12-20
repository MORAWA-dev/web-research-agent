"""Run a synthetic telemetry smoke test. Export requires explicit approval."""

import argparse
import json
from collections import Counter
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from time import sleep

from web_research_agent.acceptance import _fixtures, _MockModel
from web_research_agent.langfuse_transport import LangfuseConnection, TelemetryError
from web_research_agent.nodes.classifier import AdvisoryProvider, AdvisoryRouting
from web_research_agent.schemas import (
    ClaimScope,
    ExecutionBudget,
    ModelBudget,
    ResearchRequest,
)
from web_research_agent.telemetry import Metadata, RunTelemetry, export_langfuse
from web_research_agent.tools.providers import BilledUnits, TokenUsage
from web_research_agent.tools.storage import Store
from web_research_agent.workflow import execute


def _matches_metadata(received: dict[str, object], fields: Metadata) -> bool:
    for key, value in fields.items():
        remote = received.get(key)
        if remote == value:
            continue
        try:
            if not isinstance(remote, str) or json.loads(remote) != value:
                return False
        except ValueError:
            return False
    return True


def _audit(
    body: object,
    trace_id: str,
    expected: dict[str, list[Metadata]],
    connection: LangfuseConnection,
) -> dict[str, bool | int]:
    if not isinstance(body, dict) or not isinstance(rows := body.get("data"), list):
        raise TelemetryError("invalid_readback_response")
    if not all(isinstance(row, dict) for row in rows):
        raise TelemetryError("invalid_readback_response")
    roots = [row for row in rows if row.get("name") == "research.run"]
    hierarchy = (
        len(roots) == 1
        and roots[0].get("isRootObservation") is True
        and all(
            row.get("parentObservationId") == roots[0].get("id")
            for row in rows
            if row is not roots[0]
        )
    )
    counts = Counter(row.get("name") for row in rows)
    expected_counts = Counter({name: len(items) for name, items in expected.items()})
    for row in rows:
        if any(
            row.get(key) not in (None, "", {}, [])
            for key in (
                "input",
                "output",
                "statusMessage",
                "promptId",
                "promptName",
                "userId",
                "sessionId",
            )
        ):
            raise TelemetryError("unexpected_remote_content")
    # projectId is the server's routing field, outside the observation payload.
    encoded = json.dumps(
        [
            {key: value for key, value in row.items() if key != "projectId"}
            for row in rows
        ]
    )
    redacted = bool(rows) and not any(
        marker in encoded
        for marker in (
            "Alpha",
            "Beta",
            "Example Service",
            "research.example",
            connection.secret_key,
            connection.project_id,
        )
    )
    metadata_match = bool(rows)
    server_metadata = {
        "resourceAttributes.service.name": "web-research-agent",
        "scope.name": "langfuse-sdk",
        "scope.version": version("langfuse"),
    }
    unexpected = 0
    missing = 0
    for row in rows:
        candidates = expected.get(row.get("name"), [])
        received = row.get("metadata") or {}
        if isinstance(received, str):
            try:
                received = json.loads(received)
            except ValueError:
                raise TelemetryError("invalid_remote_metadata") from None
        if not candidates or not isinstance(received, dict):
            metadata_match = False
            continue
        provided = set(received)
        allowed = candidates[0].keys()
        unexpected += sum(
            key not in server_metadata
            or received[key]
            not in (server_metadata[key], json.dumps(server_metadata[key]))
            for key in provided - allowed
        )
        missing += sum(
            key not in received and value is not None
            for key, value in candidates[0].items()
        )

        metadata_match &= any(_matches_metadata(received, item) for item in candidates)
    generation: dict[str, object] = next(
        (row for row in rows if row.get("name") == "research.model-attempt"), {}
    )
    usage = generation.get("usageDetails")
    if not isinstance(usage, dict):
        usage = {}
    return {
        "observation_count": len(rows),
        "trace_ids_match": bool(rows)
        and all(row.get("traceId") == trace_id for row in rows),
        "observation_counts_match": counts == expected_counts,
        "hierarchy_matches": hierarchy,
        "redaction_verified": redacted,
        "metadata_values_match": metadata_match,
        "unexpected_metadata_keys": unexpected,
        "missing_metadata_keys": missing,
        "generation_matches": generation.get("type") == "GENERATION"
        and generation.get("model") == "synthetic-smoke",
        "token_usage_matches": usage.get("input") == 784 and usage.get("output") == 13,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--export", action="store_true")
    options = parser.parse_args(argv)
    payload: dict[str, object] = {}
    connection = None
    if options.export:
        try:
            connection = LangfuseConnection.from_environment()
        except TelemetryError as exc:
            print(
                json.dumps(
                    {"ingestion_status": "not_attempted", "failure": exc.category}
                )
            )
            return 2
    expected: dict[str, list[Metadata]] = {}

    def capture(trace: str, events: list[tuple[str, Metadata]], root: Metadata) -> None:
        payload.update(trace_id=trace, events=events, root=root)
        if connection is not None:
            expected["research.run"] = [root]
            for name, metadata in events:
                expected.setdefault(name, []).append(metadata)
            export_langfuse(trace, events, root, connection=connection)

    telemetry = RunTelemetry(capture)
    request = ResearchRequest(
        question="Which fixture companies use Example Service?",
        finding_description="Explicit usage",
        claim_scope=ClaimScope(predicate="uses", claim_object="Example Service"),
        permitted_domains=("research.example",),
        budget=ExecutionBudget(
            max_retries=0,
            max_candidates=2,
            max_retrieval_attempts=2,
            cohere=ModelBudget(
                max_calls=1, input_tokens=2048, output_tokens=32, max_output_per_call=32
            ),
        ),
    )
    routing = AdvisoryRouting(
        AdvisoryProvider(
            _MockModel(
                TokenUsage(
                    input_tokens=784,
                    output_tokens=13,
                    billed_units=BilledUnits(input_tokens=162, output_tokens=10),
                )
            ),
            "synthetic-smoke",
            2048,
            (0.0375, 0.15),
        )
    )
    options.output_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="telemetry-smoke-", dir=options.output_dir))
    database = directory / "runs.sqlite"
    with Store(database) as store:
        result = execute(
            request,
            _fixtures(),
            store,
            directory,
            advisory=routing,
            telemetry=telemetry,
        )
        recorded = store.report(result.summary.run_id)
    eligible = (
        result.exit_code == 0
        and recorded.summary.trace_id == result.summary.run_id
        and recorded.summary.confirmed_count == 1
        and len(recorded.assessments) == 1
    )
    published = telemetry.publish(recorded.summary) if eligible else False
    readback: dict[str, bool | int] = {}
    readback_failure = None
    verified = False
    acknowledgement_uncertain = telemetry.failure == "ingestion_ack_unrecognized"
    if connection is not None and (published or acknowledgement_uncertain):
        try:
            # One bounded read, after giving asynchronous ingestion time to settle.
            sleep(15)
            body = connection.observations(
                result.summary.run_id,
                recorded.summary.started_at - timedelta(minutes=1),
                recorded.summary.ended_at + timedelta(minutes=5),
                set().union(
                    *(item.keys() for group in expected.values() for item in group)
                ),
            )
            readback = _audit(body, result.summary.run_id, expected, connection)
            verified = (
                all(value for value in readback.values() if type(value) is bool)
                and not readback["unexpected_metadata_keys"]
                and not readback["missing_metadata_keys"]
            )
        except TelemetryError as exc:
            readback_failure = exc.category
    print(
        json.dumps(
            {
                "database": str(database),
                "research_exit": result.exit_code,
                "export_requested": options.export,
                "ingestion_status": (
                    "accepted"
                    if published
                    else "unconfirmed"
                    if acknowledgement_uncertain
                    else "failed"
                    if eligible
                    else "not_attempted"
                )
                if options.export
                else "not_attempted",
                "export_failure": telemetry.failure,
                "remote_receipt_verified": bool(readback.get("trace_ids_match")),
                "remote_validation_passed": verified,
                "readback_failure": readback_failure,
                "readback": readback,
                "preview": payload,
            },
            indent=2,
        )
    )
    return 0 if eligible and (verified or (not options.export and published)) else 2


if __name__ == "__main__":
    raise SystemExit(main())
