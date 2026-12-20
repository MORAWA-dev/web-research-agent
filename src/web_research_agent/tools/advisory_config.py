from contextlib import ExitStack
from typing import Literal

from web_research_agent.config import ProviderCredentials, ProviderSettings
from web_research_agent.nodes.classifier import AdvisoryProvider, AdvisoryRouting
from web_research_agent.schemas import (
    Contract,
    NonemptyText,
    NonnegativeNumber,
    PositiveInt,
)
from web_research_agent.tools.providers import (
    ModelCall,
    ModelProvider,
    ModelReply,
    Provider,
)


class ProviderPlan(Contract):
    model: NonemptyText
    input_reservation: PositiveInt
    usd_per_million: tuple[NonnegativeNumber, NonnegativeNumber] | None = None


class AdvisoryPlan(Contract):
    cohere: ProviderPlan
    openai: ProviderPlan | None = None
    review_mode: Literal["conflicts", "all_unresolved"] = "conflicts"


class _DeferredModel:
    def __init__(self, provider: Provider, model: str, lifecycle: ExitStack) -> None:
        self.provider = provider
        self._model = model
        self._lifecycle = lifecycle
        self._client: ModelProvider | None = None

    def complete(
        self, call: ModelCall, *, timeout_seconds: float, max_output_tokens: int
    ) -> ModelReply:
        return self.prepare().complete(
            call,
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
        )

    def prepare(self) -> ModelProvider:
        if self._client is None:
            self._client = self._build()
        return self._client

    def _build(self) -> ModelProvider:
        if self.provider is Provider.COHERE:
            from web_research_agent.tools.cohere_provider import CohereProvider

            cohere = CohereProvider.from_settings(
                ProviderSettings(cohere_model=self._model),
                ProviderCredentials(openai_api_key=None, firecrawl_api_key=None),
            )
            self._lifecycle.callback(cohere.close)
            return cohere
        from web_research_agent.tools.openai_provider import OpenAIProvider

        openai = OpenAIProvider.from_settings(
            ProviderSettings(openai_model=self._model),
            ProviderCredentials(cohere_api_key=None, firecrawl_api_key=None),
        )
        self._lifecycle.callback(openai.close)
        return openai


def build_routing(plan: AdvisoryPlan, lifecycle: ExitStack) -> AdvisoryRouting:
    def bind(provider: Provider, config: ProviderPlan) -> AdvisoryProvider:
        return AdvisoryProvider(
            _DeferredModel(provider, config.model, lifecycle),
            config.model,
            config.input_reservation,
            config.usd_per_million,
        )

    return AdvisoryRouting(
        cohere=bind(Provider.COHERE, plan.cohere),
        openai=bind(Provider.OPENAI, plan.openai) if plan.openai else None,
        review_mode=plan.review_mode,
    )
