import json
import sqlite3
from pathlib import Path

import pytest

from web_research_agent.schemas import ResearchReport

BASE = "https://research.example"


def page(name: str, *, excerpt: str | None = None, subject: str | None = None) -> dict:
    company = subject or name.title()
    return {
        "url": f"{BASE}/{name}",
        "observations": [
            {
                "finding": {
                    "canonical_subject": company,
                    "predicate": "uses",
                    "claim_object": "Service A",
                },
                "evidence": {
                    "evidence_id": name,
                    "source_url": f"{BASE}/{name}",
                    "source_type": "primary",
                    "excerpt": excerpt or f"{company} uses Service A.",
                    "extraction_method": "synthetic fixture",
                    "observed_at": "2024-01-01T00:00:00Z",
                    "publisher": company,
                    "lineage": name,
                },
            }
        ],
    }


def inputs(
    root: Path,
    pages: list[dict],
    *,
    discovery: list[str] | None = None,
    **request: object,
) -> tuple[Path, Path, Path, Path]:
    paths = tuple(
        root / name for name in ("request.json", "fixtures.json", "runs.sqlite", "out")
    )
    request_path, fixture_path, db, output = paths
    request_path.write_text(
        json.dumps(
            {
                "question": "Which organizations are documented using Service A?",
                "finding_description": "Documented usage of Service A",
                "permitted_domains": ["research.example"],
                **request,
            }
        )
    )
    fixture_path.write_text(
        json.dumps(
            {
                "discovery_urls": discovery
                if discovery is not None
                else [p["url"] for p in pages],
                "pages": pages,
            }
        )
    )
    return request_path, fixture_path, db, output


def run(paths: tuple[Path, Path, Path, Path]) -> int:
    from web_research_agent.main import main

    request, fixtures, db, output = paths
    return main(
        [
            "run",
            "--request",
            str(request),
            "--fixtures",
            str(fixtures),
            "--db",
            str(db),
            "--output-dir",
            str(output),
        ]
    )


def read_report(output: Path) -> ResearchReport:
    return ResearchReport.model_validate_json(next(output.glob("*.json")).read_text())


def test_success_deduplicates_candidates_and_regenerates_without_fixtures(
    tmp_path: Path,
) -> None:
    from web_research_agent.main import main

    paths = inputs(
        tmp_path,
        [page("alpha")],
        discovery=[f"{BASE}/alpha", "HTTPS://RESEARCH.example:443/alpha#copy"],
    )
    assert run(paths) == 0
    report = read_report(paths[3])
    assert report.summary.confirmed_count == 1
    assert report.summary.candidates_processed == 1
    assert report.summary.stop_reason == "queue_exhausted"
    assert report.summary.export_status == "succeeded"
    markdown = next(paths[3].glob("*.md")).read_text()
    assert f"{BASE}/alpha" in markdown
    assert "Alpha uses Service A." in markdown
    paths[1].unlink()
    second_output = tmp_path / "regenerated"
    assert (
        main(
            [
                "report",
                "--run-id",
                report.summary.run_id,
                "--db",
                str(paths[2]),
                "--output-dir",
                str(second_output),
            ]
        )
        == 0
    )
    assert read_report(second_output) == report
    assert next(second_output.glob("*.md")).read_text() == markdown


def test_empty_queue_is_completed(tmp_path: Path) -> None:
    paths = inputs(tmp_path, [])
    assert run(paths) == 0
    report = read_report(paths[3])
    assert report.summary.candidates_processed == report.summary.confirmed_count == 0
    assert report.summary.research_status == "completed"


def test_conflict_appends_revision_and_ambiguity_stays_in_review(
    tmp_path: Path,
) -> None:
    paths = inputs(
        tmp_path,
        [
            page("alpha"),
            page(
                "conflict",
                subject="Alpha",
                excerpt="It is false that Alpha uses Service A.",
            ),
            page("beta", excerpt="Beta may use Service A."),
        ],
    )
    assert run(paths) == 0
    report = read_report(paths[3])
    alpha = next(f for f in report.findings if f.canonical_subject == "Alpha")
    history = [d for d in report.decisions if d.finding_id == alpha.finding_id]
    assert [(d.revision, d.classification) for d in history] == [
        (1, "confirmed"),
        (2, "unconfirmed"),
    ]
    assert history[-1].conflicting_evidence_ids == ("conflict",)
    assert report.summary.confirmed_count == 0
    assert len(report.review_queue) == 2


@pytest.mark.parametrize(
    "budget", [{"max_retrieval_attempts": 1}, {"max_candidates": 1}]
)
def test_budgets_produce_partial_results(tmp_path: Path, budget: dict) -> None:
    paths = inputs(tmp_path, [page("alpha"), page("beta")], budget=budget)
    assert run(paths) == 2
    report = read_report(paths[3])
    assert report.summary.research_status == "partial"
    assert report.summary.stop_reason == "budget_exhausted"
    assert report.summary.confirmed_count == 1
    assert report.summary.candidates_processed == 1
    assert report.summary.non_exhaustive


def test_target_governs_early_termination(tmp_path: Path) -> None:
    paths = inputs(tmp_path, [page("alpha"), page("beta")], target_confirmed=1)
    assert run(paths) == 0
    report = read_report(paths[3])
    assert report.summary.stop_reason == "target_reached"
    assert report.summary.non_exhaustive
    assert report.summary.achieved_scope == (f"{BASE}/alpha",)
    assert report.summary.unprocessed_scope == (f"{BASE}/beta",)


@pytest.mark.parametrize(("have_result", "code"), [(True, 2), (False, 1)])
def test_missing_fixture_outcome(tmp_path: Path, have_result: bool, code: int) -> None:
    pages = [page("alpha")] if have_result else []
    paths = inputs(
        tmp_path, pages, discovery=[p["url"] for p in pages] + [f"{BASE}/missing"]
    )
    assert run(paths) == code
    assert read_report(paths[3]).summary.stop_reason == "provider_failure"


def test_report_export_failure_keeps_recoverable_run(tmp_path: Path) -> None:
    from web_research_agent.main import main

    paths = inputs(tmp_path, [page("alpha")])
    paths[3].write_text("blocks creation of an output directory")
    assert run(paths) == 2
    with sqlite3.connect(paths[2]) as connection:
        run_id = connection.execute("SELECT run_id FROM runs").fetchone()[0]
    recovered = tmp_path / "recovered"
    assert (
        main(
            [
                "report",
                "--run-id",
                run_id,
                "--db",
                str(paths[2]),
                "--output-dir",
                str(recovered),
            ]
        )
        == 0
    )
    assert read_report(recovered).summary.confirmed_count == 1


def test_database_failure_rolls_back_candidate_and_keeps_previous_result(
    tmp_path: Path,
) -> None:
    from web_research_agent.tools.storage import Store

    paths = inputs(tmp_path, [page("alpha"), page("beta")])
    with Store(paths[2]) as store:
        store.connection.executescript(
            """
            CREATE TRIGGER reject_beta BEFORE INSERT ON observations
            WHEN NEW.evidence_id = 'beta'
            BEGIN SELECT RAISE(ABORT, 'synthetic write failure'); END;
            """
        )
    assert run(paths) == 2
    report = read_report(paths[3])
    assert report.summary.stop_reason == "fatal_error"
    assert [e.evidence_id for e in report.evidence] == ["alpha"]
    assert report.summary.achieved_scope == (f"{BASE}/alpha",)
    assert report.summary.unprocessed_scope == (f"{BASE}/beta",)
    with sqlite3.connect(paths[2]) as connection:
        assert connection.execute("SELECT count(*) FROM decisions").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM findings").fetchone()[0] == 1


def test_atomic_write_replay_is_idempotent(tmp_path: Path) -> None:
    from web_research_agent.tools.storage import Store

    paths = inputs(tmp_path, [page("alpha")])
    assert run(paths) == 0
    report = read_report(paths[3])
    with Store(paths[2]) as store:
        store.commit_candidate(
            report.summary.run_id,
            f"{BASE}/alpha",
            report.findings,
            report.evidence,
            report.decisions,
            report.review_queue,
        )
        assert store.snapshot(report.summary.run_id).decisions == report.decisions
        assert store.snapshot(report.summary.run_id).scope == (f"{BASE}/alpha",)


def test_failed_transaction_can_be_replayed_on_same_run(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from web_research_agent.nodes.organizer import organize
    from web_research_agent.schemas import ResearchRequest
    from web_research_agent.tools.search import FixturePage
    from web_research_agent.tools.storage import Store

    request = ResearchRequest(
        question="Who uses Service A?",
        finding_description="Documented use",
        permitted_domains=("research.example",),
    )
    now = datetime(2026, 12, 19, tzinfo=UTC)
    fixture = FixturePage.model_validate(page("alpha"))
    with Store(tmp_path / "replay.sqlite") as store:
        store.start("run", request, now)
        store.connection.executescript(
            """
            CREATE TRIGGER reject_decision BEFORE INSERT ON decisions
            BEGIN SELECT RAISE(ABORT, 'synthetic late write failure'); END;
            """
        )
        with pytest.raises(sqlite3.IntegrityError):
            organize(
                store, "run", fixture.url, request, fixture.observations, now.date()
            )
        snapshot = store.snapshot("run")
        assert snapshot.scope == snapshot.evidence == snapshot.decisions == ()
        assert (
            store.connection.execute("SELECT count(*) FROM findings").fetchone()[0] == 0
        )
        store.connection.execute("DROP TRIGGER reject_decision")
        organize(store, "run", fixture.url, request, fixture.observations, now.date())
        snapshot = store.snapshot("run")
        assert snapshot.scope == (fixture.url,)
        assert len(snapshot.evidence) == len(snapshot.decisions) == 1


def test_failed_export_status_write_never_publishes_false_success(
    tmp_path: Path,
) -> None:
    from web_research_agent.tools.storage import Store

    paths = inputs(tmp_path, [page("alpha")])
    with Store(paths[2]) as store:
        store.connection.executescript(
            """
            CREATE TRIGGER reject_export_status BEFORE UPDATE OF summary ON runs
            WHEN OLD.summary IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'synthetic export status write failure'); END;
            """
        )
    assert run(paths) == 2
    assert list(paths[3].glob("*")) == []
    with Store(paths[2]) as store:
        run_id = store.connection.execute("SELECT run_id FROM runs").fetchone()[0]
        report = store.report(run_id)
        assert report.summary.confirmed_count == 1
        assert report.summary.export_status == "pending"


def test_fixture_deadline_is_deterministic_and_excludes_finalization_reserve(
    tmp_path: Path,
) -> None:
    from web_research_agent.schemas import ExecutionBudget, ResearchRequest
    from web_research_agent.tools.search import FixtureCorpus, LocalFixtures
    from web_research_agent.tools.storage import Store
    from web_research_agent.workflow import execute

    source = LocalFixtures(
        FixtureCorpus.model_validate(
            {"discovery_urls": [f"{BASE}/alpha"], "pages": [page("alpha")]}
        )
    )
    request = ResearchRequest(
        question="Who uses Service A?",
        finding_description="Documented use",
        permitted_domains=("research.example",),
        budget=ExecutionBudget(runtime_seconds=40, finalization_seconds=30),
    )
    times = iter((0.0, 1.0, 10.0))
    with Store(tmp_path / "timed.sqlite") as store:
        result = execute(
            request,
            source,
            store,
            tmp_path / "out",
            elapsed_clock=lambda: next(times, 10.0),
        )
    assert result.exit_code == 1
    assert result.summary.stop_reason == "deadline_reached"
    assert result.summary.usage.fixture.attempts == 0


def test_unauthorized_redirect_is_blocked_before_fixture_fetch(tmp_path: Path) -> None:
    paths = inputs(
        tmp_path,
        [
            {
                "url": f"{BASE}/redirect",
                "redirect_to": "https://other.example/destination",
            }
        ],
    )
    assert run(paths) == 1
    report = read_report(paths[3])
    assert report.summary.stop_reason == "source_policy"
    assert report.summary.usage.fixture.attempts == 1
    assert not report.evidence


def test_midnight_finalization_revises_known_current_status(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from web_research_agent.schemas import ResearchRequest
    from web_research_agent.tools.search import FixtureCorpus, LocalFixtures
    from web_research_agent.tools.storage import Store
    from web_research_agent.workflow import execute

    start = datetime(2026, 12, 19, 23, 59, tzinfo=UTC)
    end = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)
    times = iter((start, start, end))
    fixture = page("alpha", excerpt="On 2026-12-19, Alpha uses Service A.")
    period = {"start": "2026-12-19", "end": "2026-12-19"}
    fixture["observations"][0]["finding"]["supported_time_scope"] = period
    fixture["observations"][0]["evidence"].update(
        supported_period=period, observed_at=start.isoformat()
    )
    source = LocalFixtures(
        FixtureCorpus.model_validate(
            {"discovery_urls": [fixture["url"]], "pages": [fixture]}
        )
    )
    request = ResearchRequest(
        question="Who uses Service A?",
        finding_description="Documented use",
        permitted_domains=("research.example",),
    )
    with Store(tmp_path / "midnight.sqlite") as store:
        result = execute(
            request, source, store, tmp_path / "out", now=lambda: next(times, end)
        )
        report = store.report(result.summary.run_id)
    assert result.exit_code == 0
    assert [decision.current_status_unknown for decision in report.decisions] == [
        False,
        True,
    ]
    assert report.summary.confirmed_count == 1
