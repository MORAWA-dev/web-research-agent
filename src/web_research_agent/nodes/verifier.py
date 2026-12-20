from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from urllib.parse import urlsplit

from web_research_agent.nodes.html_evidence import html_observations
from web_research_agent.schemas import (
    PLAINTEXT_EXTRACTION_METHOD,
    Candidate,
    Evidence,
    Finding,
    ResearchRequest,
    RetrievalReceipt,
    SourceType,
    StopReason,
)
from web_research_agent.source_policy import (
    direct_url,
    is_permitted_url,
    normalize_retrieval_url,
    permitted_redirect,
)
from web_research_agent.tools.direct import DirectPage
from web_research_agent.tools.providers import (
    ErrorKind,
    ExecutionController,
    Provider,
    ProviderError,
    RetrievalProvider,
)
from web_research_agent.tools.robots import allows, parse_robots
from web_research_agent.tools.search import FixtureObservation, FixturePage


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
    source: RetrievalProvider[FixturePage],
    fetched_urls: tuple[str, ...],
    controller: ExecutionController,
) -> Verification:
    url = candidate.url
    visited: list[str] = []
    fetched = set(fetched_urls)

    def stop(reason: StopReason, issue: str) -> Verification:
        return Verification(
            (),
            fetched_urls + tuple(visited),
            controller.usage.fixture.attempts or 0,
            reason,
            issue,
        )

    while True:
        if not is_permitted_url(url, request.permitted_domains):
            return stop(
                StopReason.SOURCE_POLICY, "Fixture URL is outside permitted scope."
            )
        if url in visited:
            return stop(StopReason.PROVIDER_FAILURE, "Fixture redirect loop.")
        if url in fetched:
            return Verification(
                (),
                fetched_urls + tuple(visited),
                controller.usage.fixture.attempts or 0,
            )

        def retrieve(timeout: float, current: str = url) -> FixturePage:
            return source.retrieve(current, timeout_seconds=timeout)

        try:
            page = controller.retrieve(Provider.FIXTURE, retrieve)
        except ProviderError as exc:
            reason = {
                ErrorKind.DEADLINE: StopReason.DEADLINE_REACHED,
                ErrorKind.BUDGET: StopReason.BUDGET_EXHAUSTED,
            }.get(exc.kind, StopReason.PROVIDER_FAILURE)
            return stop(reason, f"Fixture retrieval stopped ({exc.kind.value}).")
        if normalize_retrieval_url(page.url) != url:
            return stop(
                StopReason.SOURCE_POLICY, "Fixture result does not match requested URL."
            )
        visited.append(url)
        if page.redirect_to is None:
            return Verification(
                page.observations,
                fetched_urls + tuple(visited),
                controller.usage.fixture.attempts or 0,
            )
        destination = permitted_redirect(
            url, page.redirect_to, request.permitted_domains
        )
        if destination is None:
            return stop(
                StopReason.SOURCE_POLICY, "Fixture redirect is outside permitted scope."
            )
        url = normalize_retrieval_url(destination)


def _direct_context(
    request: ResearchRequest, page: DirectPage, receipt: RetrievalReceipt
) -> tuple[FixtureObservation, ...]:
    scope = request.claim_scope
    if scope is None or scope.canonical_subject is None or page.text is None:
        return ()
    finding = Finding(
        canonical_subject=scope.canonical_subject,
        predicate=scope.predicate,
        claim_object=scope.claim_object,
    )
    literal = f"{scope.canonical_subject} {scope.predicate} {scope.claim_object}"
    if len(literal) > 400 or (position := page.text.find(literal)) == -1:
        return ()
    excerpt = page.text[position : position + len(literal)]
    identity = sha256(
        "\n".join(
            (receipt.url, receipt.content_sha256 or "", finding.finding_id)
        ).encode()
    ).hexdigest()
    return (
        FixtureObservation(
            finding=finding,
            evidence=Evidence(
                evidence_id=identity,
                source_url=receipt.url,
                source_type=SourceType.UNKNOWN,
                excerpt=excerpt,
                extraction_method=PLAINTEXT_EXTRACTION_METHOD,
                document_sha256=receipt.content_sha256,
                observed_at=receipt.observed_at,
            ),
        ),
    )


def verify_direct(
    candidate: Candidate,
    request: ResearchRequest,
    source: RetrievalProvider[DirectPage],
    max_redirects: int,
    controller: ExecutionController,
    robots: dict[str, tuple[tuple[str, bool], ...]],
    documents: dict[str, RetrievalReceipt],
    now: Callable[[], datetime],
    record: Callable[[RetrievalReceipt], None],
) -> Verification:
    """Own redirect and robots decisions. Transport performs one authorized hop."""

    def admitted(current: str, location: str) -> str:
        if "?" in location.split("#", 1)[0] or location.startswith("///"):
            raise ProviderError(Provider.DIRECT, ErrorKind.SOURCE_POLICY)
        destination = permitted_redirect(current, location, request.permitted_domains)
        try:
            if destination:
                return direct_url(destination, request.permitted_domains)
        except ValueError:
            pass
        raise ProviderError(Provider.DIRECT, ErrorKind.SOURCE_POLICY)

    def get(url: str) -> DirectPage:
        return controller.retrieve(
            Provider.DIRECT,
            lambda timeout: source.retrieve(url, timeout_seconds=timeout),
        )

    def fail(url: str, error: ProviderError) -> None:
        record(
            RetrievalReceipt(
                candidate_url=candidate.url,
                url=url,
                outcome="failure",
                observed_at=now(),
                failure=error.kind.value,
            )
        )

    def navigate(initial: str, *, for_robots: bool) -> tuple[FixtureObservation, ...]:
        url = initial
        visited = {url}
        while True:
            try:
                if not for_robots:
                    authorize(url)
                    if url in documents:
                        record(
                            RetrievalReceipt.model_validate(
                                {
                                    **documents[url].model_dump(),
                                    "candidate_url": candidate.url,
                                    "reused": True,
                                }
                            )
                        )
                        return ()
                page = get(url)
                if page.redirect_to is None:
                    if for_robots:
                        if page.text is None or page.media_type != "text/plain":
                            raise ProviderError(
                                Provider.DIRECT, ErrorKind.INVALID_RESPONSE
                            )
                        try:
                            rules = parse_robots(page.text)
                        except ValueError:
                            raise ProviderError(
                                Provider.DIRECT, ErrorKind.INVALID_RESPONSE
                            ) from None
                        robots[urlsplit(initial).netloc] = rules
                    receipt = RetrievalReceipt(
                        candidate_url=candidate.url,
                        url=url,
                        observed_at=now(),
                        outcome="robots" if for_robots else "document",
                        status=page.status,
                        media_type=page.media_type,
                        content_sha256=page.digest,
                        content_bytes=page.size,
                    )
                    record(receipt)
                    if not for_robots:
                        documents[url] = receipt
                        if page.media_type == "text/html" and page.text is not None:
                            return html_observations(request, page.text, receipt)
                        return _direct_context(request, page, receipt)
                    return ()
                destination = admitted(url, page.redirect_to)
                if destination in visited or len(visited) > max_redirects:
                    raise ProviderError(Provider.DIRECT, ErrorKind.SOURCE_POLICY)
                record(
                    RetrievalReceipt(
                        candidate_url=candidate.url,
                        url=url,
                        observed_at=now(),
                        outcome="redirect",
                        status=page.status,
                        redirect_to=destination,
                    )
                )
            except ProviderError as error:
                fail(url, error)
                raise
            visited.add(destination)
            url = destination

    def authorize(url: str) -> None:
        parts = urlsplit(url)
        host = parts.netloc
        if host not in robots:
            navigate(f"https://{host}/robots.txt", for_robots=True)
        if not allows(parts.path, robots[host]):
            raise ProviderError(Provider.DIRECT, ErrorKind.SOURCE_POLICY)

    try:
        observations = navigate(candidate.url, for_robots=False)
    except ProviderError as error:
        reason = {
            ErrorKind.SOURCE_POLICY: StopReason.SOURCE_POLICY,
            ErrorKind.BUDGET: StopReason.BUDGET_EXHAUSTED,
            ErrorKind.DEADLINE: StopReason.DEADLINE_REACHED,
        }.get(error.kind, StopReason.PROVIDER_FAILURE)
        return Verification(
            (),
            (),
            controller.usage.direct.attempts or 0,
            reason,
            f"Direct retrieval stopped ({error.kind.value}).",
        )
    return Verification(observations, (), controller.usage.direct.attempts or 0)
