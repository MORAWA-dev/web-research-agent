import re
from collections.abc import Collection
from urllib.parse import SplitResult, unquote_plus, urljoin, urlsplit

_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_DNS_AUTHORITY = re.compile(r"[a-zA-Z0-9.-]+(?::[0-9]+)?")
_INVALID_URL_CHAR = re.compile(r"[\\\s\x00-\x1f\x7f]|%(?![0-9a-fA-F]{2})")
_CREDENTIAL_PARAMETERS = {
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "id_token",
    "auth_token",
    "token",
    "auth",
    "authorization",
    "authentication",
    "credential",
    "credentials",
    "client_secret",
    "secret",
    "password",
    "passwd",
    "signature",
    "sig",
    "signed",
    "awsaccesskeyid",
    "googleaccessid",
    "key_pair_id",
    "session_token",
}


def _check_parameters(parsed: SplitResult) -> None:
    for parameters in (parsed.query, parsed.fragment):
        for part in re.split(r"[&;?]", parameters):
            name, separator, _ = part.partition("=")
            if not separator:
                continue
            key = unquote_plus(name).strip().casefold().replace("-", "_")
            if key in _CREDENTIAL_PARAMETERS or key.startswith(("x_amz_", "x_goog_")):
                raise ValueError("URL contains a prohibited authentication parameter")


def normalize_hostname(hostname: str) -> str:
    normalized = hostname.removesuffix(".").lower()
    labels = normalized.split(".")
    if (
        len(normalized) > 253
        or len(labels) < 2
        or not all(_HOST_LABEL.fullmatch(label) for label in labels)
        or not labels[-1][0].isalpha()
    ):
        raise ValueError("Expected a DNS hostname in ASCII form")
    return normalized


def _split_url(url: str) -> SplitResult:
    if not url or _INVALID_URL_CHAR.search(url):
        raise ValueError("Malformed URL")
    parsed = urlsplit(url)
    _check_parameters(parsed)
    return parsed


def _retrieval_url_parts(url: str) -> tuple[SplitResult, str]:
    parsed = _split_url(url)
    if (
        parsed.scheme not in {"https", "http"}
        or not _DNS_AUTHORITY.fullmatch(parsed.netloc)
        or not parsed.hostname
        or parsed.port == 0
    ):
        raise ValueError(
            "Expected an HTTP(S) URL with a DNS hostname and no user information"
        )
    return parsed, normalize_hostname(parsed.hostname)


def url_hostname(url: str) -> str:
    _, hostname = _retrieval_url_parts(url)
    return hostname


def normalize_retrieval_url(url: str) -> str:
    parsed, hostname = _retrieval_url_parts(url)
    default_port = 443 if parsed.scheme == "https" else 80
    port = parsed.port
    authority = (
        hostname if port is None or port == default_port else f"{hostname}:{port}"
    )
    return parsed._replace(
        netloc=authority, path=parsed.path or "/", fragment=""
    ).geturl()


def is_permitted_url(url: str, permitted_domains: Collection[str]) -> bool:
    try:
        return url_hostname(url) in permitted_domains
    except ValueError:
        return False


def permitted_redirect(
    current_url: str, location: str, permitted_domains: Collection[str]
) -> str | None:
    if not is_permitted_url(current_url, permitted_domains):
        return None
    try:
        parsed = _split_url(location)
        if parsed.scheme or location.startswith("//"):
            url_hostname(location if parsed.scheme else f"https:{location}")
        destination = urljoin(current_url, location)
    except ValueError:
        return None
    return destination if is_permitted_url(destination, permitted_domains) else None


def direct_url(url: str, permitted_domains: Collection[str]) -> str:
    """Narrow the existing source policy to the first live HTTP transport."""
    parsed, host = _retrieval_url_parts(url)
    path = parsed.path or "/"
    if (
        host not in permitted_domains
        or parsed.scheme != "https"
        or parsed.port not in (None, 443)
        or "?" in url.split("#", 1)[0]
        or len(url) > 2048
        or not re.fullmatch(r"/[A-Za-z0-9/._~-]*", path)
        or any(part in {".", ".."} for part in path.split("/"))
    ):
        raise ValueError("URL is outside the direct retrieval policy")
    return f"https://{host}{path}"
