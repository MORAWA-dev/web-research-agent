import argparse
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from web_research_agent.nodes.reporter import export_reports
from web_research_agent.schemas import ResearchRequest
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
            subparser.add_argument("--fixtures", type=Path, required=True)
        else:
            subparser.add_argument("--run-id", required=True)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 1

    try:
        if args.command == "run":
            request = ResearchRequest.model_validate_json(args.request.read_bytes())
            fixture_source = LocalFixtures(
                FixtureCorpus.model_validate_json(args.fixtures.read_bytes())
            )
            args.db.parent.mkdir(parents=True, exist_ok=True)
            with Store(args.db) as store:
                result = execute(request, fixture_source, store, args.output_dir)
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
