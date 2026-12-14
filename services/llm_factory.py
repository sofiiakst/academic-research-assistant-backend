"""
services/llm_factory.py : the ONLY place that may build ChatOpenAI / ChatAnthropic models.

Every model made here carries the usage meter (UsageCallback), so each call is priced and recorded,
and a call outside usage_guard is refused. Replace in your code:

    ChatOpenAI(api_key=settings.openai_api_key, ...)       ->  make_openai(...)
    ChatAnthropic(api_key=settings.anthropic_api_key, ...) ->  make_anthropic(...)

Keep all your other arguments (model, reasoning_effort, max_completion_tokens, streaming, ...).
Do not pass api_key; the factory adds it. (Embeddings go through services/embeddings.py instead.)
"""
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from config import settings
from services.usage_callback import UsageCallback

# One shared meter is fine: it keeps each call apart by its run_id.
_meter = UsageCallback()


def make_openai(**kwargs) -> ChatOpenAI:
    # Without stream_usage, a streamed OpenAI answer reports no token counts.
    kwargs.setdefault("stream_usage", True)
    return ChatOpenAI(api_key=settings.openai_api_key, callbacks=[_meter], **kwargs)


def make_anthropic(**kwargs) -> ChatAnthropic:
    return ChatAnthropic(api_key=settings.anthropic_api_key, callbacks=[_meter], **kwargs)