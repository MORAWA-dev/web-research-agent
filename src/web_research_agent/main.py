import argparse
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

from pydantic import ValidationError

from web_research_agent.config import ProviderSettings
from web_research_agent.nodes.reporter import export_reports
from web_research_agent.schemas import ResearchRequest
from web_research_agent.telemetry import RunTelemetry, export_langfuse
from web_research_agent.tools.advisory_config import AdvisoryPlan, build_routing
from web_research_agent.tools.direct import DirectSource
from web_research_agent.tools.search import FixtureCorpus, LocalFixtures
from web_research_agent.tools.storage import Store
from web_research_agent.workflow import execute


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="web-research-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "report"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--db", type=Path, default=Path("data/research.sqlite"))
        subparser.add_argument("--output-dir", type=Path, default=Path("outputs"))
        if command == "run":
            subparser.add_argument("--request", type=Path, required=True)
            retrieval = subparser.add_mutually_exclusive_group(required=True)
            retrieval.add_argument(
                "--fixtures", type=Path, help="Use local fixtures (offline mode)"
            )
            retrieval.add_argument(
                "--direct-https",
                action="store_true",
                help="Explicitly authorize HTTPS retrieval for the requested seeds",
            )
            subparser.add_argument("--max-redirects", type=int, choices=range(3))
            subparser.add_argument(
                "--langfuse",
                action="store_true",
                help="Export redacted run metadata to Langfuse",
            )
            subparser.add_argument(
                "--model-routing",
                type=Path,
                help="Explicitly enable billable model advisory calls from a plan file",
            )
        else:
            subparser.add_argument("--run-id", required=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 1

    try:
        if args.command == "run":
            request = ResearchRequest.model_validate_json(args.request.read_bytes())
            fixture_source = None
            direct = None
            settings = None
            if args.direct_https:
                direct = DirectSource(
                    request.permitted_domains,
                    max_redirects=2
                    if args.max_redirects is None
                    else args.max_redirects,
                )
                settings = ProviderSettings(retrieval_timeout_seconds=5)
            else:
                if args.max_redirects is not None:
                    raise ValueError("Redirect limit applies only to direct retrieval")
                fixture_source = LocalFixtures(
                    FixtureCorpus.model_validate_json(args.fixtures.read_bytes())
                )
            args.db.parent.mkdir(parents=True, exist_ok=True)
            with Store(args.db) as store, ExitStack() as lifecycle:
                routing = (
                    build_routing(
                        AdvisoryPlan.model_validate_json(
                            args.model_routing.read_bytes()
                        ),
                        lifecycle,
                    )
                    if args.model_routing is not None
                    else None
                )
                telemetry = RunTelemetry(export_langfuse) if args.langfuse else None
                result = execute(
                    request,
                    fixture_source,
                    store,
                    args.output_dir,
                    advisory=routing,
                    direct=direct,
                    settings=settings,
                    telemetry=telemetry,
                )
            if telemetry is not None and not telemetry.publish(result.summary):
                print(
                    f"Langfuse ingestion unconfirmed ({telemetry.failure or 'not_attempted'}).",
                    file=sys.stderr,
                )
        else:
            if not args.db.is_file():
                raise FileNotFoundError
            with Store(args.db) as store:
                result = export_reports(store, args.run_id, args.output_dir)
    except (OSError, sqlite3.Error, LookupError, ValidationError, ValueError) as exc:
        print(f"Execution failed ({type(exc).__name__}).", file=sys.stderr)
        return 1

    summary = result.summary
    print(f"Run {summary.run_id} | {summary.research_status} | {summary.stop_reason}")
    print(f"Report export {summary.export_status}")
    for path in (result.markdown, result.json):
        if path is not None:
            print(path.resolve())
    return result.exit_code
