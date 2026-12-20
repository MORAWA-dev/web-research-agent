"""Extract complete paragraphs from approved HTML without executing markup."""

import re
from datetime import date, datetime
from hashlib import sha256
from html.parser import HTMLParser

from web_research_agent.schemas import (
    HTML_EXTRACTION_METHOD,
    Evidence,
    Finding,
    ResearchRequest,
    RetrievalReceipt,
    SourceType,
    TimeScope,
)
from web_research_agent.tools.search import FixtureObservation

_EXCLUDED = {
    "aside",
    "blockquote",
    "cite",
    "code",
    "dialog",
    "footer",
    "head",
    "iframe",
    "nav",
    "noscript",
    "pre",
    "q",
    "script",
    "style",
    "svg",
    "template",
}
_VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
_INLINE = {"a", "b", "em", "i", "span", "strong"}
_MAX_PARAGRAPH = 400
_DATED = re.compile(
    r"^(?:On (?P<day>\d{4}-\d{2}-\d{2})|From (?P<start>\d{4}-\d{2}-\d{2})"
    r" through (?P<end>\d{4}-\d{2}-\d{2})), (?P<claim>.+)$"
)


class _Paragraphs(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.paragraphs: list[str] = []
        self._stack: list[tuple[str, bool]] = []
        self._inside = False
        self._valid = False
        self._parts: list[str] = []
        self._size = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        excluded = (
            tag in _EXCLUDED
            or (bool(self._stack) and self._stack[-1][1])
            or any(
                key in {"hidden", "inert", "style"}
                or (key == "aria-hidden" and (value or "").lower() == "true")
                for key, value in attrs
            )
        )
        if self._inside and (tag not in _INLINE or excluded):
            self._valid = False
        if tag == "p" and not self._inside:
            self._inside = True
            self._valid = not excluded
            self._parts = []
            self._size = 0
        if tag not in _VOID:
            self._stack.append((tag, excluded))
            if len(self._stack) > 128:
                raise ValueError("HTML nesting exceeded the extraction bound")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _VOID:
            self.handle_starttag(tag, attrs)
        elif self._inside:
            self._valid = False

    def handle_endtag(self, tag: str) -> None:
        if self._inside and (not self._stack or self._stack[-1][0] != tag):
            self._valid = False
        if tag == "p" and self._inside:
            if self._valid:
                if len(self.paragraphs) >= 1024:
                    raise ValueError("HTML paragraph bound exceeded")
                self.paragraphs.append("".join(self._parts).strip())
            self._inside = False
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index][0] == tag:
                del self._stack[index:]
                break

    def handle_data(self, data: str) -> None:
        if self._inside and self._valid:
            self._size += len(data)
            if self._size > _MAX_PARAGRAPH:
                self._valid = False
            else:
                self._parts.append(data)


def _claim_period(text: str, observed: datetime) -> tuple[str, TimeScope | None]:
    dated = _DATED.fullmatch(text)
    if dated is None:
        return text, None
    start = date.fromisoformat(dated["day"] or dated["start"])
    end = date.fromisoformat(dated["day"] or dated["end"])
    if end > observed.date():
        raise ValueError("Evidence period extends past the observation")
    return dated["claim"], TimeScope(start=start, end=end)


def html_observations(
    request: ResearchRequest, text: str, receipt: RetrievalReceipt
) -> tuple[FixtureObservation, ...]:
    scope = request.claim_scope
    if scope is None or scope.canonical_subject is None:
        return ()
    parser = _Paragraphs()
    try:
        parser.feed(text)
        parser.close()
    except (AssertionError, ValueError):
        return ()
    literal = " ".join(
        f"{scope.canonical_subject} {scope.predicate} {scope.claim_object}".split()
    )
    negative = f"It is false that {literal}"
    publisher = request.html_publisher(receipt.url)
    result: dict[str, FixtureObservation] = {}
    for excerpt in parser.paragraphs:
        normalized = " ".join(excerpt.split()).removesuffix(".")
        if literal not in normalized:
            continue
        try:
            statement, period = _claim_period(normalized, receipt.observed_at)
        except ValueError:
            statement, period = normalized, None
        exact = statement in {literal, negative}
        attributed = publisher if exact else None
        finding = Finding(
            canonical_subject=scope.canonical_subject,
            predicate=scope.predicate,
            claim_object=scope.claim_object,
            supported_time_scope=period if exact else None,
        )
        identity = sha256(
            "\n".join(
                (receipt.url, receipt.content_sha256 or "", finding.finding_id, excerpt)
            ).encode()
        ).hexdigest()
        result[identity] = FixtureObservation(
            finding=finding,
            evidence=Evidence(
                evidence_id=identity,
                source_url=receipt.url,
                source_type=SourceType.PRIMARY if attributed else SourceType.UNKNOWN,
                publisher=attributed,
                excerpt=excerpt,
                extraction_method=HTML_EXTRACTION_METHOD,
                document_sha256=receipt.content_sha256,
                observed_at=receipt.observed_at,
                supported_period=period if exact else None,
            ),
        )
    return tuple(result.values())
