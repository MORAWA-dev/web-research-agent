from math import isfinite

import httpx
from cohere import ClientV2
from cohere.core.api_error import ApiError
from cohere.types import SystemChatMessageV2, Usage, UserChatMessageV2
from cohere.types.response_format_v2 import (
    JsonObjectResponseFormatV2,
    TextResponseFormatV2,
)
from pydantic import SecretStr

from web_research_agent.config import ProviderCredentials, ProviderSettings
from web_research_agent.tools.model_response import (
    credential_value,
    model_name,
    model_reply,
    status_error,
)
from web_research_agent.tools.providers import (
    BilledUnits,
    ErrorKind,
    ModelCall,
    ModelReply,
    Provider,
    ProviderError,
    TokenUsage,
)


class CohereProvider:
    provider = Provider.COHERE

    def __init__(
        self, client: ClientV2, *, model: str, credential: SecretStr | None = None
    ) -> None:
        self._client = client
        self._model = model_name(self.provider, model)
        self._credential = credential
        self._owned_transport: httpx.Client | None = None

    @classmethod
    def from_settings(
        cls, settings: ProviderSettings, credentials: ProviderCredentials
    ) -> "CohereProvider":
        model = model_name(cls.provider, settings.cohere_model)
        key = credential_value(cls.provider, credentials.cohere_api_key)
        transport = httpx.Client(follow_redirects=False, trust_env=False)
        result = cls(
            ClientV2(
                api_key=key,
                base_url="https://api.cohere.com",
                max_retries=0,
                httpx_client=transport,
            ),
            model=model,
            credential=credentials.cohere_api_key,
        )
        result._owned_transport = transport
        return result

    def close(self) -> None:
        if self._owned_transport is not None:
            self._owned_transport.close()

    def complete(
        self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
    ) -> ModelReply:
        prompt = call.prompt
        response_format: JsonObjectResponseFormatV2 | TextResponseFormatV2 = (
            TextResponseFormatV2()
        )
        if call.output_type is not None:
            response_format = JsonObjectResponseFormatV2(
                json_schema=call.output_type.model_json_schema()
            )
            prompt += "\nGenerate a JSON object that conforms to the supplied schema."
        usage: TokenUsage | None = None
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    *(
                        [SystemChatMessageV2(content=call.system_prompt)]
                        if call.system_prompt
                        else []
                    ),
                    UserChatMessageV2(content=prompt),
                ],
                max_tokens=max_output_tokens,
                response_format=response_format,
                request_options={"max_retries": 0, "timeout": timeout_seconds},
            )
            usage = _usage(response.usage)
            text = "".join(
                item.text
                for item in (response.message.content or ())
                if item.type == "text"
            )
            return model_reply(
                self.provider,
                call,
                text,
                usage,
                complete=response.finish_reason == "COMPLETE",
                credential=self._credential,
            )
        except ApiError as exc:
            failure = status_error(self.provider, exc.status_code, exc.headers or {})
        except httpx.TimeoutException:
            failure = ProviderError(self.provider, ErrorKind.TIMEOUT)
        except (httpx.InvalidURL, httpx.LocalProtocolError, httpx.UnsupportedProtocol):
            failure = ProviderError(self.provider, ErrorKind.INVALID_REQUEST)
        except (httpx.NetworkError, httpx.RemoteProtocolError):
            failure = ProviderError(self.provider, ErrorKind.TRANSIENT)
        except httpx.TransportError:
            failure = ProviderError(self.provider, ErrorKind.PROVIDER_FAILURE)
        except (ValueError, AttributeError, TypeError):
            failure = ProviderError(
                self.provider, ErrorKind.INVALID_RESPONSE, usage=usage
            )
        raise failure from None


def _integral_tokens(value: float | None) -> int | None:
    if (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and isfinite(value)
        and value >= 0
    ):
        count = int(value)
        if count == value:
            return count
    return None


def _usage(usage: Usage | None) -> TokenUsage | None:
    if usage is None:
        return None
    billed_units = None
    if usage.billed_units is not None:
        billed_units = BilledUnits(
            input_tokens=_billed_value(usage.billed_units.input_tokens),
            output_tokens=_billed_value(usage.billed_units.output_tokens),
        )
    tokens = usage.tokens
    return TokenUsage(
        input_tokens=_integral_tokens(
            tokens.input_tokens if tokens is not None else None
        ),
        output_tokens=_integral_tokens(
            tokens.output_tokens if tokens is not None else None
        ),
        billed_units=billed_units,
    )


def _billed_value(value: float | None) -> float | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
        and value >= 0
    ):
        return value
    return None
