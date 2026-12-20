from collections.abc import Iterable
from typing import Protocol, Self

from pydantic import model_validator

from web_research_agent.schemas import Contract, Evidence, Finding, NonemptyText
from web_research_agent.source_policy import normalize_retrieval_url


class FixtureObservation(Contract):
    finding: Finding
    evidence: Evidence


class FixturePage(Contract):
    url: NonemptyText
    observations: tuple[FixtureObservation, ...] = ()
    redirect_to: NonemptyText | None = None

    @model_validator(mode="after")
    def validate_page(self) -> Self:
        normalized = normalize_retrieval_url(self.url)
        if self.redirect_to is not None and self.observations:
            raise ValueError("A redirect fixture cannot contain observations")
        if any(
            normalize_retrieval_url(item.evidence.source_url) != normalized
            for item in self.observations
        ):
            raise ValueError(
                "Evidence must come from the fixture page that supplied it"
            )
        return self


class FixtureCorpus(Contract):
    discovery_urls: tuple[NonemptyText, ...] = ()
    pages: tuple[FixturePage, ...] = ()


class FixtureSource(Protocol):
    def discover(self) -> Iterable[str]: ...

    def fetch(self, url: str) -> FixturePage: ...


class FixtureProvider:
    def __init__(self, source: FixtureSource) -> None:
        self._source = source

    def retrieve(self, url: str, *, timeout_seconds: float) -> FixturePage:
        # Local fixtures have no transport timeout. The controller rejects late results.
        return self._source.fetch(url)


class LocalFixtures:
    def __init__(self, corpus: FixtureCorpus) -> None:
        self._urls = corpus.discovery_urls
        self._pages = {normalize_retrieval_url(page.url): page for page in corpus.pages}
        if len(self._pages) != len(corpus.pages):
            raise ValueError("Duplicate page definition in fixture corpus")

    def discover(self) -> Iterable[str]:
        return iter(self._urls)

    def fetch(self, url: str) -> FixturePage:
        try:
            return self._pages[url]
        except KeyError as exc:
            raise LookupError("No local page fixture for candidate") from exc
