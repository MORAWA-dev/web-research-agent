from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from pydantic import SecretStr, ValidationError

from web_research_agent.tools.providers import (
    ErrorKind,
    ModelCall,
    ModelReply,
    Provider,
    ProviderError,
    TokenUsage,
)


def model_name(provider: Provider, value: str | None) -> str:
    if value is None or not value.strip():
        raise ProviderError(provider, ErrorKind.INVALID_REQUEST)
    return value.strip()


def credential_value(provider: Provider, key: SecretStr | None) -> str:
    if key is None or not key.get_secret_value().strip():
        raise ProviderError(provider, ErrorKind.AUTHENTICATION)
    return key.get_secret_value()


def _retry_after(headers: Mapping[str, str]) -> float | None:
    normalized = {key.casefold(): value for key, value in headers.items()}
    if "retry-after-ms" in normalized:
        try:
            return float(normalized["retry-after-ms"]) / 1000
        except ValueError:
            pass
    value = normalized.get("retry-after")
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
        except (ValueError, OverflowError):
            return None
        if date.tzinfo is None:
            date = date.replace(tzinfo=UTC)
        return max(0.0, (date - datetime.now(UTC)).total_seconds())


def status_error(
    provider: Provider, status: int | None, headers: Mapping[str, str]
) -> ProviderError:
    if status in {401, 403, 498}:
        kind = ErrorKind.AUTHENTICATION
    elif status == 429:
        kind = ErrorKind.RATE_LIMIT
    elif status in {408, 504}:
        kind = ErrorKind.TIMEOUT
    elif status in {500, 502, 503}:
        kind = ErrorKind.TRANSIENT
    elif status == 404:
        kind = ErrorKind.NOT_FOUND
    elif status is not None and 400 <= status < 500:
        kind = ErrorKind.INVALID_REQUEST
    else:
        kind = ErrorKind.PROVIDER_FAILURE
    return ProviderError(provider, kind, retry_after_seconds=_retry_after(headers))


def model_reply(
    provider: Provider,
    call: ModelCall,
    text: str,
    usage: TokenUsage | None,
    *,
    complete: bool,
    credential: SecretStr | None,
) -> ModelReply:
    secret = credential.get_secret_value() if credential is not None else ""
    if not complete or not text.strip() or (secret and secret in text):
        raise ProviderError(provider, ErrorKind.INVALID_RESPONSE, usage=usage)
    structured = None
    if call.output_type is None:
        return ModelReply(text=text, usage=usage)
    try:
        structured = call.output_type.model_validate_json(text, strict=True)
    except ValidationError:
        pass
    if structured is None or (secret and secret in structured.model_dump_json()):
        raise ProviderError(provider, ErrorKind.INVALID_RESPONSE, usage=usage) from None
    return ModelReply(text=text, usage=usage, structured=structured)
