from typing import Any

import pytest


@pytest.mark.parametrize(
    ("url", "permitted"),
    [
        ("https://RESEARCH.example./study", True),
        ("https://docs.research.example/study", False),
        ("https://research.example.other.example/study", False),
        ("https://research.example@other.example/study", False),
        ("https://user@research.example/study", False),
        ("https://research.example:bad/study", False),
        ("https://research.example\\@other.example/study", False),
        ("https://research.example/st udy", False),
        ("https://research.example/%xx", False),
        ("https://research.example:0/study", False),
        ("ftp://research.example/study", False),
        ("//research.example/study", False),
    ],
)
def test_exact_source_policy(url: str, permitted: bool) -> None:
    from web_research_agent.source_policy import is_permitted_url

    assert is_permitted_url(url, ("research.example",)) is permitted


def test_relative_redirect_is_resolved_before_authorization() -> None:
    from web_research_agent.source_policy import permitted_redirect

    current = "https://research.example/old"
    hosts = ("research.example",)
    assert permitted_redirect(current, "/new", hosts) == "https://research.example/new"
    assert permitted_redirect(current, "//other.example/new", hosts) is None
    assert permitted_redirect(current, "https:///new", hosts) is None


def test_request_normalizes_domains_and_validates_seed_urls() -> None:
    from web_research_agent.schemas import ResearchRequest

    request: dict[str, Any] = {
        "question": "Who used the service?",
        "finding_description": "Documented use",
        "permitted_domains": ["RESEARCH.example."],
        "seed_urls": ["https://research.example/study"],
    }
    parsed = ResearchRequest.model_validate(request)
    assert parsed.permitted_domains == ("research.example",)
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ResearchRequest.model_validate(
            {**request, "seed_urls": ["https://unauthorized.research.example"]}
        )


def test_candidate_uses_normalized_retrieval_url() -> None:
    from web_research_agent.schemas import Candidate

    candidate = Candidate(
        candidate_id="candidate",
        url="HTTPS://RESEARCH.EXAMPLE.:443#section",
        discovery_origin="search",
    )
    assert candidate.url == "https://research.example/"
