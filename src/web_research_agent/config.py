from typing import Annotated, Any, Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Seconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Delay = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class EnvironmentSettings(BaseSettings):
    """Settings are supplied explicitly or through the process environment."""

    model_config = SettingsConfigDict(
        env_file=None,
        secrets_dir=None,
        env_ignore_empty=True,
        frozen=True,
        hide_input_in_errors=True,
    )

    def __init__(self, **values: Any) -> None:
        for option in ("_env_file", "_secrets_dir", "_cli_parse_args"):
            values.pop(option, None)
        super().__init__(
            _env_file=None, _secrets_dir=None, _cli_parse_args=False, **values
        )


class ProviderSettings(EnvironmentSettings):
    model_config = SettingsConfigDict(env_prefix="RESEARCH_")

    retrieval_timeout_seconds: Seconds = 30
    model_timeout_seconds: Seconds = 60
    retry_initial_seconds: Delay = 0.5
    retry_max_seconds: Delay = 8
    openai_model: str | None = None
    cohere_model: str | None = None

    @model_validator(mode="after")
    def validate_retry_delays(self) -> Self:
        if self.retry_initial_seconds > self.retry_max_seconds:
            raise ValueError("Initial retry delay exceeds the maximum backoff")
        return self


class ProviderCredentials(EnvironmentSettings):
    """Opt-in secrets container. The fixture CLI never constructs it."""

    cohere_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    openai_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    firecrawl_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
