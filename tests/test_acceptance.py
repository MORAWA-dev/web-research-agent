import json
from pathlib import Path

import pytest

from web_research_agent import acceptance
from web_research_agent.tools.storage import Store


@pytest.mark.parametrize("live_flag", [[], ["--live"]])
def test_acceptance_compares_regenerable_reports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    live_flag: list[str],
) -> None:
    plans = []

    def fake_live(plan, lifecycle):
        plans.append(plan)
        return acceptance._mock_routing()

    monkeypatch.setattr(acceptance, "build_routing", fake_live)
    assert acceptance.main(["--output-dir", str(tmp_path), *live_flag]) == 0
    comparison = json.loads(capsys.readouterr().out)
    assert len(plans) == bool(live_flag)
    assert (
        comparison["evidence_preserved"] and comparison["expected_decisions_preserved"]
    )
    assert comparison["baseline"]["routes"] == []
    assisted = comparison["assisted"]
    assert [route["model"] for route in assisted["routes"]] == [
        "command-r7b-12-2024",
        "gpt-5.4-mini-2026-03-17",
    ]
    assert all(
        (route["attempts"], route["input_reservation"]) == (1, 2048)
        for route in assisted["routes"]
    )
    assert assisted["usage"]["cohere"]["reported_input_tokens"] == 629
    assert assisted["usage"]["cohere"]["billed_input_tokens"] == 21
    assert assisted["assessment_count"] == 2
    exported = Path(assisted["reports"]["json"])
    with Store(exported.parent / "runs.sqlite") as store:
        regenerated = store.report(exported.stem)
    assert len(regenerated.assessments) == 2
    assert regenerated.request.budget.max_retries == 0
    assert regenerated.request.budget.cohere.max_output_per_call == 32
