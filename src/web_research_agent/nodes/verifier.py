from collections.abc import Callable
from dataclasses import dataclass

from web_research_agent.schemas import Candidate, ResearchRequest, StopReason
from web_research_agent.source_policy import (
    is_permitted_url,
    normalize_retrieval_url,
    permitted_redirect,
)
from web_research_agent.tools.search import FixtureObservation, FixtureSource


@dataclass(frozen=True)
class Verification:
    observations: tuple[FixtureObservation, ...]
    fetched_urls: tuple[str, ...]
    attempts: int
    stop_reason: StopReason | None = None
    issue: str | None = None


def verify(
    candidate: Candidate,
    request: ResearchRequest,
    source: FixtureSource,
    fetched_urls: tuple[str, ...],
    attempts: int,
    expired: Callable[[], bool],
    record_attempt: Callable[[int], None],
) -> Verification:
    url = candidate.url
    visited: list[str] = []
    fetched = set(fetched_urls)

    def stop(reason: StopReason, issue: str) -> Verification:
        return Verification((), fetched_urls + tuple(visited), attempts, reason, issue)

    while True:
        if not is_permitted_url(url, request.permitted_domains):
            return stop(
                StopReason.SOURCE_POLICY, "Fixture URL is outside permitted scope."
            )
        if url in visited:
            return stop(StopReason.PROVIDER_FAILURE, "Fixture redirect loop.")
        if url in fetched:
            return Verification((), fetched_urls + tuple(visited), attempts)
        if expired():
            return stop(
                StopReason.DEADLINE_REACHED, "Fixture retrieval deadline reached."
            )
        if attempts >= request.budget.max_retrieval_attempts:
            return stop(
                StopReason.BUDGET_EXHAUSTED,
                "Fixture retrieval attempt budget exhausted.",
            )
        attempts += 1
        record_attempt(attempts)
        try:
            page = source.fetch(url)
        except (LookupError, OSError):
            return stop(
                StopReason.PROVIDER_FAILURE, "A candidate has no local fixture page."
            )
        if normalize_retrieval_url(page.url) != url:
            return stop(
                StopReason.SOURCE_POLICY, "Fixture result does not match requested URL."
            )
        if expired():
            return stop(
                StopReason.DEADLINE_REACHED,
                "Fixture returned after retrieval deadline.",
            )
        visited.append(url)
        if page.redirect_to is None:
            return Verification(
                page.observations, fetched_urls + tuple(visited), attempts
            )
        destination = permitted_redirect(
            url, page.redirect_to, request.permitted_domains
        )
        if destination is None:
            return stop(
                StopReason.SOURCE_POLICY, "Fixture redirect is outside permitted scope."
            )
        url = normalize_retrieval_url(destination)
