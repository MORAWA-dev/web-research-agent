from collections.abc import Callable
from dataclasses import dataclass
from itertools import chain

from web_research_agent.schemas import Candidate, ResearchRequest, StopReason
from web_research_agent.source_policy import is_permitted_url, normalize_retrieval_url
from web_research_agent.tools.search import FixtureSource


@dataclass(frozen=True)
class Discovery:
    queue: tuple[Candidate, ...]
    truncated: bool
    issues: tuple[str, ...]
    stop_reason: StopReason | None = None


def find(
    request: ResearchRequest, source: FixtureSource | None, expired: Callable[[], bool]
) -> Discovery:
    queue: dict[str, Candidate] = {}
    skipped = 0

    def issues() -> tuple[str, ...]:
        return (
            (f"Excluded {skipped} malformed or out-of-scope discovery URLs.",)
            if skipped
            else ()
        )

    if expired():
        return Discovery((), True, issues(), StopReason.DEADLINE_REACHED)
    for raw_url, origin in chain(
        ((url, "seed") for url in request.seed_urls),
        ((url, "search") for url in (source.discover() if source is not None else ())),
    ):
        if expired():
            return Discovery(
                tuple(queue.values()), True, issues(), StopReason.DEADLINE_REACHED
            )
        if not is_permitted_url(raw_url, request.permitted_domains):
            skipped += 1
            continue
        url = normalize_retrieval_url(raw_url)
        if url in queue:
            continue
        if len(queue) == request.budget.max_candidates:
            return Discovery(tuple(queue.values()), True, issues())
        queue[url] = Candidate(
            candidate_id=url,
            url=url,
            discovery_origin="seed" if origin == "seed" else "search",
        )
    if expired():
        return Discovery(
            tuple(queue.values()), True, issues(), StopReason.DEADLINE_REACHED
        )
    return Discovery(tuple(queue.values()), False, issues())
