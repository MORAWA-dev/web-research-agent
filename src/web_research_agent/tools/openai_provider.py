from httpx2 import InvalidURL, LocalProtocolError, UnsupportedProtocol
from openai import (
    APIConnectionError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    DefaultHttpxClient,
    Omit,
    OpenAI,
    omit,
    pydantic_function_tool,
)
from openai.types.responses import ResponseTextConfigParam, ResponseUsage
from pydantic import SecretStr, ValidationError

from web_research_agent.config import ProviderCredentials, ProviderSettings
from web_research_agent.tools.model_response import (
    credential_value,
    model_name,
    model_reply,
    status_error,
)
from web_research_agent.tools.providers import (
    ErrorKind,
    ModelCall,
    ModelReply,
    Provider,
    ProviderError,
    TokenUsage,
)


class OpenAIProvider:
    provider = Provider.OPENAI

    def __init__(
        self, client: OpenAI, *, model: str, credential: SecretStr | None = None
    ) -> None:
        self._client = client
        self._model = model_name(self.provider, model)
        self._credential = credential
        self._owns_client = False

    @classmethod
    def from_settings(
        cls, settings: ProviderSettings, credentials: ProviderCredentials
    ) -> "OpenAIProvider":
        model = model_name(cls.provider, settings.openai_model)
        key = credential_value(cls.provider, credentials.openai_api_key)
        result = cls(
            OpenAI(
                api_key=key,
                admin_api_key="",
                webhook_secret="",
                base_url="https://api.openai.com/v1",
                max_retries=0,
                http_client=DefaultHttpxClient(follow_redirects=False, trust_env=False),
            ),
            model=model,
            credential=credentials.openai_api_key,
        )
        result._owns_client = True
        return result

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def complete(
        self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
    ) -> ModelReply:
        text_format: ResponseTextConfigParam | Omit = omit
        if call.output_type is not None:
            # The SDK's public Pydantic helper generates its supported strict JSON Schema.
            schema = pydantic_function_tool(call.output_type)["function"]["parameters"]
            text_format = {
                "format": {
                    "type": "json_schema",
                    "name": "research_output",
                    "schema": schema,
                    "strict": True,
                }
            }
        usage: TokenUsage | None = None
        try:
            response = self._client.with_options(
                max_retries=0, timeout=timeout_seconds
            ).responses.create(
                model=self._model,
                input=call.prompt,
                max_output_tokens=max_output_tokens,
                store=False,
                text=text_format,
                instructions=call.system_prompt
                if call.system_prompt is not None
                else omit,
            )
            usage = _usage(response.usage)
            return model_reply(
                self.provider,
                call,
                response.output_text,
                usage,
                complete=response.status == "completed",
                credential=self._credential,
            )
        except APITimeoutError:
            failure = ProviderError(self.provider, ErrorKind.TIMEOUT)
        except APIConnectionError as exc:
            kind = (
                ErrorKind.INVALID_REQUEST
                if isinstance(
                    exc.__cause__, (InvalidURL, LocalProtocolError, UnsupportedProtocol)
                )
                else ErrorKind.TRANSIENT
            )
            failure = ProviderError(self.provider, kind)
        except APIStatusError as exc:
            if exc.status_code == 429 and exc.code == "insufficient_quota":
                failure = ProviderError(self.provider, ErrorKind.BUDGET)
            else:
                failure = status_error(
                    self.provider, exc.status_code, exc.response.headers
                )
        except (APIResponseValidationError, ValueError, AttributeError, TypeError):
            failure = ProviderError(
                self.provider, ErrorKind.INVALID_RESPONSE, usage=usage
            )
        raise failure from None


def _usage(usage: ResponseUsage | None) -> TokenUsage | None:
    if usage is None:
        return None
    details = getattr(usage, "output_tokens_details", None)
    try:
        return TokenUsage(
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            reasoning_tokens=getattr(details, "reasoning_tokens", None),
        )
    except ValidationError:
        return None
