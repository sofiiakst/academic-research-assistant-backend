"""
services/cost_tracker.py : turn provider usage metadata into a cost, and record every model call.

Responsibilities (from your plan):
  - receive provider usage metadata         -> usage_from_langchain / usage_from_token_usage
  - identify provider and model             -> done by usage_callback, resolved here via pricing.py
  - calculate the estimated API cost        -> compute_cost
  - record each model call                  -> record_call (Convex, with a local file as backup)
  - return the cost to the calling workflow -> record_call returns the cost in USD

Nothing here raises into the user's request: a failed write is logged and appended to a local
file, so a Convex outage never breaks an answer that was already paid for.
"""
from __future__ import annotations

import json
import logging
import math
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from services.pricing import resolve_price
# Adjust this import to wherever stream_handler.py gets convex_mutation from.
from services.convex_client import convex_mutation

log = logging.getLogger("usage")
FALLBACK_FILE = Path("usage_fallback.jsonl")
_file_lock = threading.Lock()


def current_month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


# ── Usage metadata ────────────────────────────────────────────────────────────

@dataclass
class Usage:
    input_tokens: int = 0         # all prompt tokens, cached ones included
    cache_read_tokens: int = 0    # subset of input_tokens that was served from cache
    cache_write_tokens: int = 0   # subset of input_tokens written to cache (Anthropic)
    output_tokens: int = 0        # all completion tokens, reasoning included
    reasoning_tokens: int = 0     # subset of output_tokens, informational only
    estimated: bool = False       # True if the provider reported nothing and we guessed


def usage_from_langchain(um: dict | None) -> Usage | None:
    """LangChain's normalised `usage_metadata` (same shape for OpenAI and Anthropic)."""
    if not um:
        return None
    in_d = um.get("input_token_details") or {}
    out_d = um.get("output_token_details") or {}
    return Usage(
        input_tokens=int(um.get("input_tokens") or 0),
        cache_read_tokens=int(in_d.get("cache_read") or 0),
        cache_write_tokens=int(in_d.get("cache_creation") or 0),
        output_tokens=int(um.get("output_tokens") or 0),
        reasoning_tokens=int(out_d.get("reasoning") or 0),
    )


def usage_from_token_usage(tu: dict | None) -> Usage | None:
    """Older `llm_output["token_usage"]` shape, used only as a fallback."""
    if not tu:
        return None
    details = tu.get("prompt_tokens_details") or {}
    out_details = tu.get("completion_tokens_details") or {}
    return Usage(
        input_tokens=int(tu.get("prompt_tokens") or 0),
        cache_read_tokens=int(details.get("cached_tokens") or 0),
        output_tokens=int(tu.get("completion_tokens") or 0),
        reasoning_tokens=int(out_details.get("reasoning_tokens") or 0),
    )


def estimate_usage(prompt_chars: int, completion_chars: int) -> Usage:
    """Last resort when a provider reports no usage (for example streaming without stream_usage).
    3 characters per token is deliberately pessimistic, and reasoning tokens are invisible
    here, so this UNDERCOUNTS reasoning models. It is flagged so you can see how often it happens."""
    return Usage(
        input_tokens=math.ceil(prompt_chars / 3),
        output_tokens=math.ceil(completion_chars / 3),
        estimated=True,
    )


# ── Cost ──────────────────────────────────────────────────────────────────────

@dataclass
class CostResult:
    cost_usd: float
    rates: dict[str, float]
    price_version: str
    price_unknown: bool
    resolved_model: str


def compute_cost(provider: str, model: str, usage: Usage, at: date | None = None) -> CostResult:
    entry, unknown = resolve_price(provider, model, at)
    r = entry.rates
    uncached = max(usage.input_tokens - usage.cache_read_tokens - usage.cache_write_tokens, 0)
    cost = (
        uncached * r.input
        + usage.cache_read_tokens * r.cache_read
        + usage.cache_write_tokens * r.cache_write
        + usage.output_tokens * r.output
    ) / 1_000_000
    return CostResult(
        cost_usd=cost,
        rates={"input": r.input, "output": r.output, "cacheRead": r.cache_read, "cacheWrite": r.cache_write},
        price_version=entry.version,
        price_unknown=unknown,
        resolved_model=model,
    )


# ── Recording ─────────────────────────────────────────────────────────────────

@dataclass
class CallRecord:
    user_id: str
    workflow_id: str
    workflow_type: str
    run_id: str
    provider: str
    model: str
    status: str                       # "success" | "error"
    usage: Usage
    cost: CostResult
    latency_ms: int
    attempt: int = 1
    node: str | None = None
    error_type: str | None = None
    month: str = field(default_factory=current_month)

    @property
    def is_retry(self) -> bool:
        return self.attempt > 1


def _to_convex_args(rec: CallRecord) -> dict[str, Any]:
    args = {
        "month": rec.month,
        "userId": rec.user_id,
        "workflowId": rec.workflow_id,
        "workflowType": rec.workflow_type,
        "runId": rec.run_id,
        "node": rec.node,
        "attempt": rec.attempt,
        "isRetry": rec.is_retry,
        "provider": rec.provider,
        "model": rec.cost.resolved_model,
        "status": rec.status,
        "inputTokens": rec.usage.input_tokens,
        "cacheReadTokens": rec.usage.cache_read_tokens,
        "cacheWriteTokens": rec.usage.cache_write_tokens,
        "outputTokens": rec.usage.output_tokens,
        "reasoningTokens": rec.usage.reasoning_tokens,
        "usageEstimated": rec.usage.estimated,
        "costUsd": rec.cost.cost_usd,
        "priceVersion": rec.cost.price_version,
        "rates": rec.cost.rates,
        "priceUnknown": rec.cost.price_unknown,
        "errorType": rec.error_type,
        "latencyMs": rec.latency_ms,
    }
    return {k: v for k, v in args.items() if v is not None}   # Convex rejects None for optional fields


def _write_fallback(args: dict[str, Any]) -> None:
    try:
        with _file_lock, FALLBACK_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(args) + "\n")
    except OSError:
        log.exception("could not write usage fallback file; call %s is lost", args.get("runId"))


async def record_call(rec: CallRecord) -> float:
    """Store one model call and return its cost in USD. Never raises."""
    if rec.cost.price_unknown:
        log.warning("no price for %s/%s: billed at the fallback rate. Add it to pricing.py",
                    rec.provider, rec.cost.resolved_model)
    args = _to_convex_args(rec)
    try:
        await convex_mutation("usage:recordCall", args)
    except Exception:
        log.exception("usage:recordCall failed for run %s; saved to %s", rec.run_id, FALLBACK_FILE)
        _write_fallback(args)
    return rec.cost.cost_usd


async def replay_fallback() -> int:
    """Re-send calls saved while Convex was unreachable. Safe to run repeatedly: recordCall
    ignores a runId it has already stored. Returns how many were sent."""
    if not FALLBACK_FILE.exists():
        return 0
    lines = FALLBACK_FILE.read_text(encoding="utf-8").splitlines()
    left, sent = [], 0
    for line in lines:
        try:
            await convex_mutation("usage:recordCall", json.loads(line))
            sent += 1
        except Exception:
            left.append(line)
    FALLBACK_FILE.write_text("\n".join(left) + ("\n" if left else ""), encoding="utf-8")
    return sent