"""
services/usage_callback.py and services/llm_factory.py (shown as two sections; split into two files).

WHY A CALLBACK: every ChatOpenAI / ChatAnthropic call, whether streamed or not, inside a chain,
a structured-output call or a LangGraph node, fires the same callback events. So usage is
captured in ONE place and the streaming parser does not need to carry usage metadata around.
The workflow it belongs to comes from a ContextVar set by usage_guard.

WHY A FACTORY: the callback is attached when the model object is built. If every model is built
through make_openai / make_anthropic, no agent can call a provider without being tracked.
"""
from __future__ import annotations

import logging
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import LLMResult

from services.cost_tracker import (
    CallRecord, Usage, compute_cost, estimate_usage, record_call,
    usage_from_langchain, usage_from_token_usage, current_month,
)
from services.usage_service import (
    STRICT_UNTRACKED, UntrackedCall, UsageContext, current_usage,
)

log = logging.getLogger("usage")


def _provider(serialized: dict | None, metadata: dict | None) -> str:
    p = (metadata or {}).get("ls_provider")
    if p:
        return str(p).lower()
    name = ((serialized or {}).get("id") or [""])[-1]
    if "Anthropic" in name:
        return "anthropic"
    if "OpenAI" in name:
        return "openai"
    return "unknown"


def _requested_model(serialized: dict | None, metadata: dict | None) -> str:
    return ((metadata or {}).get("ls_model_name")
            or ((serialized or {}).get("kwargs") or {}).get("model")
            or ((serialized or {}).get("kwargs") or {}).get("model_name")
            or "unknown")


def _chars(messages: list[list[Any]]) -> int:
    total = 0
    for batch in messages:
        for m in batch:
            c = getattr(m, "content", "")
            total += len(c) if isinstance(c, str) else len(str(c))
    return total


class UsageCallback(AsyncCallbackHandler):
    raise_error = True        # lets BudgetExceeded / UntrackedCall stop the call instead of being only logged

    def __init__(self) -> None:
        self._runs: dict[UUID, dict[str, Any]] = {}

    # Before the call: refuse untracked calls and runaway workflows.
    async def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        ctx = current_usage()
        if ctx is None:
            if STRICT_UNTRACKED:
                raise UntrackedCall(
                    "A model call was made outside usage_guard. Wrap this workflow in usage_guard().")
            log.warning("untracked model call %s; recording it as unattributed", run_id)
        else:
            ctx.check()
        self._runs[run_id] = {
            "t0": time.monotonic(),
            "provider": _provider(serialized, metadata),
            "model": _requested_model(serialized, metadata),
            "attempt": int((metadata or {}).get("attempt", 1)),
            "node": (metadata or {}).get("langgraph_node"),
            "prompt_chars": _chars(messages),
        }

    # After a successful call (streamed calls end here too, once the stream is finished).
    async def on_llm_end(self, response: LLMResult, *, run_id, **kwargs):
        run = self._runs.pop(run_id, None)
        if run is None:
            return
        gen = response.generations[0][0] if response.generations and response.generations[0] else None
        msg = getattr(gen, "message", None)
        resp_meta = getattr(msg, "response_metadata", None) or {}

        usage = (usage_from_langchain(getattr(msg, "usage_metadata", None))
                 or usage_from_token_usage((response.llm_output or {}).get("token_usage")))
        if usage is None:      # provider reported nothing: estimate and flag it
            out_text = getattr(gen, "text", "") or ""
            usage = estimate_usage(run["prompt_chars"], len(out_text))
            log.warning("no usage metadata for run %s (%s); estimated. Is stream_usage=True set?",
                        run_id, run["model"])

        model = resp_meta.get("model_name") or resp_meta.get("model") or run["model"]
        await self._record(run, run_id, model, "success", usage, None)

    # After a failed call (rate limit, timeout, bad request, cancelled stream).
    async def on_llm_error(self, error, *, run_id, **kwargs):
        run = self._runs.pop(run_id, None)
        if run is None:
            return
        # A failed call is recorded at zero cost: providers do not bill most errors (429, 400, 5xx).
        # A stream that dies halfway can still be billed for what it produced; that is invisible
        # to us, and the 95% safety ratio is what covers it.
        await self._record(run, run_id, run["model"], "error", Usage(), type(error).__name__)

    async def _record(self, run, run_id, model, status, usage, error_type):
        ctx = current_usage() or _unattributed()
        cost = compute_cost(run["provider"], model, usage)
        rec = CallRecord(
            user_id=ctx.user_id, workflow_id=ctx.workflow_id, workflow_type=ctx.workflow_type,
            run_id=str(run_id), provider=run["provider"], model=model, status=status,
            usage=usage, cost=cost, latency_ms=int((time.monotonic() - run["t0"]) * 1000),
            attempt=run["attempt"], node=run["node"], error_type=error_type, month=ctx.month,
        )
        spent = await record_call(rec)        # never raises
        ctx.add(spent, failed=(status == "error"))


def _unattributed() -> UsageContext:
    return UsageContext(user_id="system", workflow_id=f"unattributed-{current_month()}",
                        workflow_type="unattributed")


# ═════════════════════════════════════════════════════════════════════════════
# services/llm_factory.py : the ONLY place that may construct a model client
# ═════════════════════════════════════════════════════════════════════════════
#
#   from langchain_anthropic import ChatAnthropic
#   from langchain_openai import ChatOpenAI
#   from config import settings
#   from services.usage_callback import UsageCallback
#
#   _tracker = UsageCallback()      # one shared instance is fine; runs are keyed by run_id
#
#   def make_openai(**kwargs) -> ChatOpenAI:
#       kwargs.setdefault("stream_usage", True)     # without this, streamed OpenAI calls report no usage
#       return ChatOpenAI(api_key=settings.openai_api_key, callbacks=[_tracker], **kwargs)
#
#   def make_anthropic(**kwargs) -> ChatAnthropic:
#       return ChatAnthropic(api_key=settings.anthropic_api_key, callbacks=[_tracker], **kwargs)
#
# Then replace every `ChatOpenAI(api_key=settings.openai_api_key, ...)` with `make_openai(...)`
# and every `ChatAnthropic(api_key=settings.anthropic_api_key, ...)` with `make_anthropic(...)`.