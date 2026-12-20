import json

import pytest
from test_phase3b import Sdk, adapter, body

from web_research_agent.config import ProviderCredentials
from web_research_agent.tools.providers import ModelCall, ModelReply, Provider


@pytest.mark.parametrize(
    ("provider", "model", "ceiling"),
    [
        ("openai", "gpt-5.4-mini-2026-03-17", "0.000336"),
        ("cohere", "command-r7b-12-2024", "0.0000144"),
    ],
)
def test_plan_is_offline_and_reports_exact_budget(
    provider: Sdk,
    model: str,
    ceiling: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from web_research_agent import smoke

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Planning must not load credentials or build a client")

    monkeypatch.setattr(smoke, "_adapter", forbidden)
    monkeypatch.setattr(ProviderCredentials, "__init__", forbidden)
    assert smoke.main(["--provider", provider, "--model", model]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "plan"
    assert (
        result["max_requests"],
        result["input_token_reservation"],
        result["max_output_tokens"],
    ) == (1, 256, 32)
    assert result["provider_timeout_seconds"] == 15
    assert result["budget_based_max_usd"] == ceiling


@pytest.mark.parametrize(
    ("provider", "model", "reported", "billed", "cost"),
    [
        (
            "openai",
            "gpt-5.4-mini-2026-03-17",
            {"input_tokens": 29, "output_tokens": 19, "reasoning_tokens": 8},
            None,
            "0.00010725",
        ),
        (
            "cohere",
            "command-r7b-12-2024",
            {"input_tokens": 27, "output_tokens": 18, "reasoning_tokens": None},
            {"input_tokens": 5.0, "output_tokens": 2.0},
            "0.0000004875",
        ),
    ],
)
def test_opt_in_smoke_separates_usage_and_validates_one_mocked_request(
    provider: Sdk,
    model: str,
    reported: dict,
    billed: dict | None,
    cost: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from web_research_agent import smoke

    calls = 0

    def handle(payload: dict, timeout: float) -> tuple[int, dict, dict[str, str]]:
        nonlocal calls
        calls += 1
        assert 0 < timeout <= 15
        assert (
            payload["max_output_tokens" if provider == "openai" else "max_tokens"] == 32
        )
        return 200, body(provider, '{"status":"ok"}'), {}

    def build(selected: Provider, selected_model: str) -> smoke.SmokeAdapter:
        assert selected.value == provider and selected_model == model
        selected_adapter = adapter(provider, handle)

        class MockAdapter:
            def complete(
                self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
            ) -> ModelReply:
                return selected_adapter.complete(
                    call,
                    timeout_seconds=timeout_seconds,
                    max_output_tokens=max_output_tokens,
                )

            def close(self) -> None:
                return None

        return MockAdapter()

    monkeypatch.setattr(smoke, "_adapter", build)
    assert smoke.main(["--provider", provider, "--model", model, "--live"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert calls == result["reconciled_usage"]["attempts"] == 1
    assert result["reconciled_usage"]["retries"] == 0
    assert result["reconciled_usage"]["latency_seconds"] >= 0
    assert result["provider_reported_usage"] == reported
    assert result["billed_units"] == billed
    assert result["estimated_cost_usd"] == cost
    assert all(result["checks"].values())
    assert "synthetic-phase3b-key" not in str(result)


def test_smoke_rejects_unpriced_model_without_echoing_input(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from web_research_agent import smoke

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Unpriced model must not construct an adapter")

    monkeypatch.setattr(smoke, "_adapter", forbidden)
    assert (
        smoke.main(
            ["--provider", "openai", "--model", "synthetic-secret-value", "--live"]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert "synthetic-secret-value" not in captured.err + captured.out


def test_failed_smoke_with_overrun_retains_provider_usage_and_never_retries(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from web_research_agent import smoke
    from web_research_agent.tools.providers import TokenUsage

    class MockAdapter:
        calls = 0

        def complete(
            self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
        ) -> ModelReply:
            self.calls += 1
            return ModelReply(
                text="synthetic-private-response",
                usage=TokenUsage(input_tokens=257, output_tokens=3),
            )

        def close(self) -> None:
            return None

    fake = MockAdapter()
    monkeypatch.setattr(smoke, "_adapter", lambda *_: fake)
    assert (
        smoke.main(
            ["--provider", "openai", "--model", "gpt-5.4-mini-2026-03-17", "--live"]
        )
        == 1
    )
    capture = capsys.readouterr()
    result = json.loads(capture.out)
    assert result["failure"] == "budget"
    assert result["provider_reported_usage"]["input_tokens"] == 257
    assert result["reconciled_usage"]["input_tokens"] == 257
    assert result["checks"]["token_reconciliation"] is True
    assert fake.calls == 1
    assert "synthetic-private-response" not in capture.out + capture.err


def test_cohere_billed_units_do_not_fill_missing_reported_token_counts(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from web_research_agent import smoke

    selected = adapter(
        "cohere", lambda *_: (200, body("cohere", '{"status":"ok"}', usage=False), {})
    )

    class MockAdapter:
        def complete(
            self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
        ) -> ModelReply:
            return selected.complete(
                call,
                timeout_seconds=timeout_seconds,
                max_output_tokens=max_output_tokens,
            )

        def close(self) -> None:
            return None

    monkeypatch.setattr(smoke, "_adapter", lambda *_: MockAdapter())
    assert (
        smoke.main(["--provider", "cohere", "--model", "command-r7b-12-2024", "--live"])
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["provider_reported_usage"]["input_tokens"] is None
    assert report["reconciled_usage"]["input_tokens"] == 256
    assert report["reconciled_usage"]["usage_estimated"] is True
    assert report["billed_units"]["input_tokens"] == 5
    assert report["estimated_cost_basis"] == "provider_billed_units"


def test_adapter_initialization_failure_is_redacted(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from web_research_agent import smoke

    def bad_adapter(*args: object) -> smoke.SmokeAdapter:
        raise RuntimeError("synthetic-secret-exception-body")

    monkeypatch.setattr(smoke, "_adapter", bad_adapter)
    assert (
        smoke.main(
            ["--provider", "openai", "--model", "gpt-5.4-mini-2026-03-17", "--live"]
        )
        == 1
    )
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["failure"] == "provider_failure"
    assert report["reconciled_usage"]["attempts"] == 0
    assert report["estimated_cost_usd"] is None
    assert "synthetic-secret-exception-body" not in captured.out + captured.err


@pytest.mark.parametrize(
    ("options", "reservation", "exit_code"),
    [([], 256, 1), (["--cohere-followup"], 1024, 0)],
)
def test_cohere_large_provider_overhead_reconciles_tokens_separately_from_cost(
    options: list[str],
    reservation: int,
    exit_code: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from web_research_agent import smoke

    payload = body("cohere", '{"status":"ok"}')
    payload["usage"] = {
        "tokens": {"input_tokens": 629, "output_tokens": 8},
        "billed_units": {"input_tokens": 21, "output_tokens": 5},
    }
    attempts = 0

    def handle(request: dict, timeout: float) -> tuple[int, dict, dict[str, str]]:
        nonlocal attempts
        attempts += 1
        assert request["max_tokens"] == 32
        assert 0 < timeout <= 15
        return 200, payload, {}

    selected = adapter("cohere", handle)

    class MockAdapter:
        def complete(
            self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
        ) -> ModelReply:
            assert call.estimated_input_tokens == reservation
            return selected.complete(
                call,
                timeout_seconds=timeout_seconds,
                max_output_tokens=max_output_tokens,
            )

        def close(self) -> None:
            return None

    monkeypatch.setattr(smoke, "_adapter", lambda *_: MockAdapter())
    assert (
        smoke.main(
            [
                "--provider",
                "cohere",
                "--model",
                "command-r7b-12-2024",
                "--live",
                *options,
            ]
        )
        == exit_code
    )
    result = json.loads(capsys.readouterr().out)
    assert attempts == 1 and result["reconciled_usage"]["retries"] == 0
    assert result["input_token_reservation"] == reservation
    assert result["reconciled_usage"]["input_tokens"] == 629
    assert result["billed_units"] == {"input_tokens": 21, "output_tokens": 5}
    assert result["estimated_cost_usd"] == "0.0000015375"
    assert result["failure"] == ("budget" if exit_code else None)
    assert result["checks"]["local_schema_validated"] is (exit_code == 0)
