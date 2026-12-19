import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_phase2 import BASE, inputs, page, read_report, run

from web_research_agent.main import main
from web_research_agent.nodes.organizer import organize
from web_research_agent.nodes.reporter import export_reports
from web_research_agent.schemas import ExecutionBudget, FindingDecision, ResearchRequest
from web_research_agent.tools.search import FixtureCorpus, FixturePage, LocalFixtures
from web_research_agent.tools.storage import Store
from web_research_agent.workflow import execute

NOW = datetime(2026, 12, 19, 12, tzinfo=UTC)


def request(**extra: object) -> ResearchRequest:
    return ResearchRequest.model_validate(
        {
            "question": "Who uses Service A?",
            "finding_description": "Documented use",
            "permitted_domains": ["research.example"],
            **extra,
        }
    )


def source(*pages: dict) -> LocalFixtures:
    return LocalFixtures(
        FixtureCorpus.model_validate(
            {"discovery_urls": [p["url"] for p in pages], "pages": pages}
        )
    )


def off_topic() -> dict:
    wrong = page("wrong", excerpt="Wrong uses Service B.")
    wrong["observations"][0]["finding"]["claim_object"] = "Service B"
    return wrong


def test_off_topic_fixture_cannot_satisfy_target(tmp_path: Path) -> None:
    paths = inputs(
        tmp_path, [off_topic(), page("right"), page("later")], target_confirmed=1
    )
    assert run(paths) == 0
    report = read_report(paths[3])
    assert report.summary.achieved_scope == (f"{BASE}/wrong", f"{BASE}/right")
    assert [d.classification for d in report.decisions] == ["irrelevant", "confirmed"]


def test_equal_rendering_does_not_transfer_evidence_between_structured_claims(
    tmp_path: Path,
) -> None:
    unrelated = page("second", subject="Alpha", excerpt="Unrelated note.")
    unrelated["observations"][0]["finding"].update(
        predicate="uses Service", claim_object="A"
    )
    paths = inputs(tmp_path, [page("alpha"), unrelated], target_confirmed=2)
    assert run(paths) == 0
    report = read_report(paths[3])
    assert report.summary.confirmed_count == 1
    assert any(
        not d.supporting_evidence_ids
        for d in report.decisions
        if d.finding_id
        == next(f.finding_id for f in report.findings if f.predicate == "uses Service")
    )


def test_future_observation_on_same_day_cannot_confirm(tmp_path: Path) -> None:
    future = page("alpha")
    future["observations"][0]["evidence"]["observed_at"] = "2026-12-19T23:59:59Z"
    with Store(tmp_path / "runs.sqlite") as store:
        result = execute(
            request(), source(future), store, tmp_path / "out", now=lambda: NOW
        )
        report = store.report(result.summary.run_id)
    assert report.summary.confirmed_count == 0
    assert not report.evidence


def test_midnight_does_not_admit_rejected_conflict_or_invalidate_target(
    tmp_path: Path,
) -> None:
    first = page("alpha")
    future = page(
        "future", subject="Alpha", excerpt="It is false that Alpha uses Service A."
    )
    future["observations"][0]["evidence"].update(
        source_url=first["url"], observed_at="2026-12-20T00:00:00Z"
    )
    first["observations"].extend(future["observations"])
    end = datetime(2026, 12, 20, tzinfo=UTC)
    times = iter((NOW, NOW, end))
    with Store(tmp_path / "runs.sqlite") as store:
        result = execute(
            request(target_confirmed=1),
            source(first, page("later")),
            store,
            tmp_path / "out",
            now=lambda: next(times, end),
        )
        report = store.report(result.summary.run_id)
    assert result.exit_code == 0
    assert report.summary.stop_reason == "target_reached"
    assert report.summary.confirmed_count == 1
    assert [e.evidence_id for e in report.evidence] == ["alpha"]


@pytest.mark.parametrize(
    "argument, stop", [(0.0, "deadline_reached"), (11.0, "deadline_reached")]
)
def test_empty_discovery_obeys_pre_and_post_deadline(
    tmp_path: Path, argument: float, stop: str
) -> None:
    class EmptySource:
        calls = 0
        time = argument

        def discover(self) -> tuple[str, ...]:
            self.calls += 1
            self.time = 11.0
            return ()

        def fetch(self, url: str) -> FixturePage:
            raise AssertionError

    fixture = EmptySource()
    clock = iter((0.0,))
    with Store(tmp_path / "runs.sqlite") as store:
        result = execute(
            request(
                budget=ExecutionBudget(runtime_seconds=40, finalization_seconds=30)
            ),
            fixture,
            store,
            tmp_path / "out",
            now=lambda: NOW,
            elapsed_clock=lambda: next(clock, fixture.time),
        )
    assert result.exit_code == 1
    assert result.summary.stop_reason == stop
    assert fixture.calls == (1 if argument == 0.0 else 0)


def test_interruption_retains_attempts_and_unprocessed_scope(tmp_path: Path) -> None:
    fixtures = source(page("alpha"), page("beta"))

    class Interrupted:
        def discover(self):
            return fixtures.discover()

        def fetch(self, url: str) -> FixturePage:
            if url.endswith("/beta"):
                raise KeyboardInterrupt
            return fixtures.fetch(url)

    with Store(tmp_path / "runs.sqlite") as store:
        result = execute(
            request(), Interrupted(), store, tmp_path / "out", now=lambda: NOW
        )
    assert result.exit_code == 2
    assert result.summary.candidates_processed == 1
    assert result.summary.usage.fixture.attempts == 2
    assert result.summary.unprocessed_scope == (f"{BASE}/beta",)


@pytest.mark.parametrize(
    "parameter", ["api_key", "access%5ftoken", "Authorization", "X-Amz-Signature"]
)
def test_credential_url_is_rejected_and_value_never_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], parameter: str
) -> None:
    marker = "SYNTHETIC_PRIVATE_VALUE"
    url = f"{BASE}/alpha?{parameter}={marker}"
    fixture = page("alpha")
    fixture["url"] = fixture["observations"][0]["evidence"]["source_url"] = url
    paths = inputs(tmp_path, [fixture], seed_urls=[url])
    assert run(paths) == 1
    output = capsys.readouterr()
    assert marker not in output.out + output.err
    assert not paths[2].exists()
    with pytest.raises(ValidationError) as error:
        request(seed_urls=[url])
    assert marker not in str(error.value)


@pytest.mark.parametrize("table", ["candidate_commits", "decision_evidence", "reviews"])
def test_silently_ignored_required_insert_rolls_back_candidate(
    tmp_path: Path, table: str
) -> None:
    paths = inputs(tmp_path, [page("alpha", excerpt="Alpha may use Service A.")])
    with Store(paths[2]) as store:
        store.connection.executescript(
            f"CREATE TRIGGER skip_write BEFORE INSERT ON {table} "
            "BEGIN SELECT RAISE(IGNORE); END;"
        )
    assert run(paths) == 1
    report = read_report(paths[3])
    assert not report.decisions and not report.evidence
    assert not report.summary.achieved_scope


def test_failed_initial_terminal_write_allows_partial_regeneration(
    tmp_path: Path,
) -> None:
    paths = inputs(tmp_path, [page("alpha")])
    with Store(paths[2]) as store:
        store.connection.executescript(
            "CREATE TRIGGER terminal_failure BEFORE UPDATE OF summary ON runs WHEN OLD.summary IS NULL "
            "BEGIN SELECT RAISE(ABORT, 'synthetic fault'); END;"
        )
    assert run(paths) == 2
    with Store(paths[2]) as store:
        run_id = store.connection.execute("SELECT run_id FROM runs").fetchone()[0]
        assert store.report(run_id).summary.confirmed_count == 1
    recovery = tmp_path / "recovery"
    assert (
        main(
            [
                "report",
                "--db",
                str(paths[2]),
                "--run-id",
                run_id,
                "--output-dir",
                str(recovery),
            ]
        )
        == 2
    )
    assert read_report(recovery).summary.research_status == "partial"


def test_organizer_replay_uses_input_identity_and_rejects_divergent_input(
    tmp_path: Path,
) -> None:
    first = FixturePage.model_validate(page("alpha"))
    changed = FixturePage.model_validate(
        page("alpha", excerpt="Alpha may use Service A.")
    )
    with Store(tmp_path / "runs.sqlite") as store:
        store.start("run", request(), NOW)
        organize(store, "run", first.url, request(), first.observations, NOW.date())
        original = store.snapshot("run")
        organize(store, "run", first.url, request(), first.observations, NOW.date())
        assert store.snapshot("run") == original
        with pytest.raises(sqlite3.IntegrityError):
            organize(
                store, "run", first.url, request(), changed.observations, NOW.date()
            )


def test_terminal_research_is_immutable(tmp_path: Path) -> None:
    paths = inputs(tmp_path, [page("alpha")])
    assert run(paths) == 0
    report = read_report(paths[3])
    original = report.decisions[0]
    changed = FindingDecision.model_validate(
        {
            **original.model_dump(),
            "decision_id": "different",
            "revision": 2,
            "classification": "unconfirmed",
        }
    )
    with Store(paths[2]) as store:
        with pytest.raises(sqlite3.IntegrityError):
            store.commit_revisions(report.summary.run_id, (changed,), ())
        assert store.report(report.summary.run_id) == report


@pytest.mark.parametrize("failure", ["database", "filesystem"])
def test_failed_regeneration_preserves_previous_generation(
    tmp_path: Path, failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from web_research_agent.nodes import reporter

    paths = inputs(tmp_path, [page("alpha")])
    assert run(paths) == 0
    prior = {path: path.read_bytes() for path in paths[3].iterdir()}
    report = read_report(paths[3])
    with Store(paths[2]) as store:
        if failure == "database":
            store.connection.executescript(
                "CREATE TRIGGER export_failure BEFORE UPDATE OF summary ON runs "
                "BEGIN SELECT RAISE(ABORT, 'synthetic fault'); END;"
            )
        else:
            real_replace = reporter.os.replace

            def fail_json(src, dst):
                if Path(dst).suffix == ".json":
                    raise OSError("synthetic artifact write failure")
                return real_replace(src, dst)

            monkeypatch.setattr(reporter.os, "replace", fail_json)
        assert export_reports(store, report.summary.run_id, paths[3]).exit_code == 2
        assert {path: path.read_bytes() for path in paths[3].iterdir()} == prior
        assert store.report(report.summary.run_id).summary.export_status == "succeeded"


def test_receipt_removed_by_after_trigger_is_detected_inside_transaction(
    tmp_path: Path,
) -> None:
    paths = inputs(tmp_path, [page("alpha")])
    with Store(paths[2]) as store:
        store.connection.executescript(
            "CREATE TRIGGER remove_receipt AFTER INSERT ON candidate_commits "
            "BEGIN DELETE FROM candidate_commits WHERE run_id = NEW.run_id AND url = NEW.url; END;"
        )
    assert run(paths) == 1
    report = read_report(paths[3])
    assert not report.evidence and not report.decisions


def test_explicit_scope_and_bindings_are_preserved_in_validated_report(
    tmp_path: Path,
) -> None:
    from web_research_agent.schemas import ResearchReport

    first = page("alpha", subject="Alpha Labs")
    second = page("second", subject="Alpha  Labs", excerpt="An unrelated note.")
    paths = inputs(
        tmp_path,
        [first, second],
        question="Research the benchmark topic.",
        claim_scope={"predicate": "uses", "claim_object": "Service A"},
    )
    assert run(paths) == 0
    report = read_report(paths[3])
    assert report.summary.confirmed_count == 1
    assert len(report.claim_bindings) == 2
    payload = report.model_dump()
    first_binding, second_binding = payload["claim_bindings"]
    first_binding["finding_id"], second_binding["finding_id"] = (
        second_binding["finding_id"],
        first_binding["finding_id"],
    )
    with pytest.raises(ValidationError, match="structured claim binding"):
        ResearchReport.model_validate(payload)


def test_terminal_summary_failure_rolls_back_midnight_revisions(tmp_path: Path) -> None:
    fixture = page("alpha", excerpt="On 2026-12-19, Alpha uses Service A.")
    period = {"start": "2026-12-19", "end": "2026-12-19"}
    fixture["observations"][0]["finding"]["supported_time_scope"] = period
    fixture["observations"][0]["evidence"]["supported_period"] = period
    fixture["observations"][0]["evidence"]["observed_at"] = NOW.isoformat()
    end = datetime(2026, 12, 20, tzinfo=UTC)
    clock = iter((NOW, NOW, end))
    with Store(tmp_path / "runs.sqlite") as store:
        store.connection.executescript(
            "CREATE TRIGGER fail_summary BEFORE UPDATE OF summary ON runs "
            "BEGIN SELECT RAISE(ABORT, 'synthetic fault'); END;"
        )
        result = execute(
            request(),
            source(fixture),
            store,
            tmp_path / "out",
            now=lambda: next(clock, end),
        )
        assert result.exit_code == 2
        report = store.report(result.summary.run_id)
        assert report.summary.ended_at == NOW
        assert [d.current_status_unknown for d in report.decisions] == [False]
