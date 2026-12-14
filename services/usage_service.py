"""
services/usage_service.py : who may spend, how much is reserved, and what really got spent.

One workflow = one user action that may make many model calls (a chat message, a report,
a methods guide). The life of a workflow:

    async with usage_guard(user_id, "methods", plan_methods(pdf_texts)) as usage:
        ... run the graph; every model call is recorded by usage_callback ...
    usage.summary   # what it cost

  1. RESERVE  : estimate the worst-case cost, then ask Convex "may this user spend this much?".
                The check and the reservation happen in ONE Convex mutation, so two requests
                arriving at the same time cannot both slip under the limit.
  2. RUN      : each model call is recorded with its real cost (usage_callback -> cost_tracker).
                The reservation is consumed as real cost comes in.
  3. SETTLE   : whatever was reserved but not spent is given back. Runs even if the request
                failed or the browser disconnected.

Budget arithmetic used everywhere:  exposure = actual spend + still-reserved spend.
A new workflow is refused if (1) it would push exposure over the monthly budget, (2) the user has already
spent their DAILY allowance (the same for everyone, so no user count is involved), or (3) the user
already has too many workflows running. The monthly budget is the circuit breaker for everyone.
Low-balance alerts are set on the OpenAI and Anthropic platforms, not in this app.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import math
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator

from config import settings
from services.cost_tracker import Usage, compute_cost, current_month
# Adjust to where stream_handler.py gets its Convex helpers from.
from services.convex_client import convex_mutation, convex_query

log = logging.getLogger("usage")


# ── Limits (all overridable in config.Settings) ───────────────────────────────

def _cfg(name: str, default):
    return getattr(settings, name, default)

MONTHLY_BUDGET_EUR   = _cfg("monthly_budget_eur", 20.0)     # total, OpenAI + Anthropic together
EUR_USD_RATE         = _cfg("eur_usd_rate", 1.08)           # ECB reference was about 1.087 on 7 Dec 2026; update now and then
SAFETY_RATIO         = _cfg("budget_safety_ratio", 0.95)    # stop at 95% so late-arriving costs fit under 20 EUR
USER_DAILY_LIMIT_EUR = _cfg("user_daily_limit_eur", 0.25)   # each user's daily allowance; YOUR product decision
MAX_ACTIVE_PER_USER  = _cfg("max_active_workflows_per_user", 2)
RESERVATION_TTL_MS   = _cfg("usage_reservation_ttl_ms", 30 * 60 * 1000)
FAIL_CLOSED          = _cfg("usage_fail_closed", True)      # if Convex is down, refuse new work instead of risking overspend
STRICT_UNTRACKED     = _cfg("usage_strict_untracked", True) # a model call outside any workflow raises an error

GLOBAL_CAP_USD = MONTHLY_BUDGET_EUR * EUR_USD_RATE * SAFETY_RATIO
USER_DAILY_LIMIT_USD = USER_DAILY_LIMIT_EUR * EUR_USD_RATE


# ── Errors ────────────────────────────────────────────────────────────────────

_MESSAGES = {
    "global_budget": "The app's monthly AI budget has been used up. It resets on the 1st of next month.",
    "daily_limit": "You have reached today's usage limit. It resets at midnight UTC.",
    "too_many_active": "You already have requests running. Please wait for one to finish.",
    "tracking_unavailable": "Usage tracking is temporarily unavailable, so this request was not started. Please try again shortly.",
}


class QuotaExceeded(Exception):
    """The workflow was refused before any model call was made."""
    def __init__(self, reason: str, detail: dict | None = None):
        self.reason = reason
        self.detail = detail or {}
        self.user_message = _MESSAGES.get(reason, "This request was blocked by the usage limits.")
        super().__init__(self.user_message)


class BudgetExceeded(Exception):
    """A running workflow spent far more than it reserved (a loop, a runaway retry). Stops further calls."""


class UntrackedCall(Exception):
    """A model call was made outside usage_guard. Fix the code path; it is a bug, not a user error."""


# ── Workflow context ──────────────────────────────────────────────────────────

@dataclass
class UsageContext:
    user_id: str
    workflow_id: str
    workflow_type: str
    reserved_usd: float = 0.0
    hard_cap_usd: float = float("inf")
    month: str = field(default_factory=current_month)
    spent_usd: float = 0.0
    calls: int = 0
    failed_calls: int = 0
    summary: dict = field(default_factory=dict)

    def add(self, cost_usd: float, failed: bool) -> None:
        self.spent_usd += cost_usd
        self.calls += 1
        self.failed_calls += int(failed)

    def check(self) -> None:
        if self.spent_usd >= self.hard_cap_usd:
            raise BudgetExceeded(
                f"workflow {self.workflow_id} spent ${self.spent_usd:.4f}, over its hard cap ${self.hard_cap_usd:.4f}")


_current: contextvars.ContextVar[UsageContext | None] = contextvars.ContextVar("usage_ctx", default=None)


def current_usage() -> UsageContext | None:
    return _current.get()


# ── Cost estimation (worst case, used for the reservation) ────────────────────

def tokens_from_chars(chars: int) -> int:
    return math.ceil(chars / 3)       # pessimistic; PDF text with maths tokenises badly


@dataclass
class CallPlan:
    provider: str
    model: str
    max_in_tokens: int
    max_out_tokens: int      # use the max_completion_tokens / max_tokens you configured
    count: int = 1


def estimate_cost(plan: list[CallPlan]) -> float:
    total = 0.0
    for c in plan:
        u = Usage(input_tokens=c.max_in_tokens, output_tokens=c.max_out_tokens)
        total += compute_cost(c.provider, c.model, u).cost_usd * c.count
    return total


GPT = "gpt-6-luna"
SONNET = "claude-sonnet-5-5"



def plan_methods(pdf_texts: list[str]) -> list[CallPlan]:
    """Mirrors methods_nodes.py: per paper one profile call (cap 9000 out), one resources call
    (cap 8000 out) and one Sonnet math call (cap 4000 out); then one comparison (cap 4096 out)."""
    plan: list[CallPlan] = []
    for text in pdf_texts:
        t = min(tokens_from_chars(len(text)), 25_000)
        plan += [
            CallPlan("openai", GPT, t, 9000),
            CallPlan("openai", GPT, min(t + 5000, 30_000), 8000),
            CallPlan("anthropic", SONNET, min(t, 14_000), 4000),
        ]
    if len(pdf_texts) > 1:
        plan.append(CallPlan("openai", GPT, 6000, 4096))
    return plan


def plan_report(pdf_texts: list[str]) -> list[CallPlan]:
    """APPROXIMATE. I have not seen every report node's token cap. After a week of real use,
    look at the `workflows` table and replace this with about the 90th percentile of actualUsd."""
    plan: list[CallPlan] = []
    for text in pdf_texts:
        t = min(tokens_from_chars(len(text)), 25_000)
        plan += [CallPlan("openai", GPT, t, 6000, count=2)]
    plan += [CallPlan("openai", GPT, 20_000, 4096, count=4)]
    
    return plan


def plan_chat(prompt_chars: int, max_out_tokens: int = 4096, provider: str = "openai", model: str = GPT) -> list[CallPlan]:
    return [CallPlan(provider, model, min(tokens_from_chars(prompt_chars) + 2000, 60_000), max_out_tokens)]


# ── Reserve / settle ──────────────────────────────────────────────────────────

async def reserve(ctx: UsageContext, estimate_usd: float) -> dict:
    """Atomic check + reserve in Convex. Raises QuotaExceeded when refused."""
    args = {
        "userId": ctx.user_id,
        "workflowId": ctx.workflow_id,
        "workflowType": ctx.workflow_type,
        "month": ctx.month,
        "estimateUsd": estimate_usd,
        "globalCapUsd": GLOBAL_CAP_USD,
        "userDailyLimitUsd": USER_DAILY_LIMIT_USD,
        "maxActive": MAX_ACTIVE_PER_USER,
        "ttlMs": RESERVATION_TTL_MS,
    }
    try:
        result = await convex_mutation("usage:reserve", args)
    except Exception:
        log.exception("usage:reserve failed")
        if FAIL_CLOSED:
            raise QuotaExceeded("tracking_unavailable")
        return {"ok": True, "degraded": True}
    if not result.get("ok"):
        raise QuotaExceeded(result.get("reason", "blocked"), result)
    return result


async def settle(ctx: UsageContext, status: str) -> dict:
    """Release the unspent part of the reservation and close the workflow."""
    try:
        result = await convex_mutation("usage:settle", {"workflowId": ctx.workflow_id, "status": status})
    except Exception:
        # The reservation expires on its own after RESERVATION_TTL_MS, so a lost settle self-heals.
        log.exception("usage:settle failed for %s", ctx.workflow_id)
        result = {}
    return {
        "workflowId": ctx.workflow_id,
        "status": status,
        "spentUsd": round(ctx.spent_usd, 6),
        "reservedUsd": round(ctx.reserved_usd, 6),
        "calls": ctx.calls,
        "failedCalls": ctx.failed_calls,
        **{k: v for k, v in result.items() if k in ("releasedUsd",)},
    }


@asynccontextmanager
async def usage_guard(user_id: str, workflow_type: str, plan: list[CallPlan]) -> AsyncIterator[UsageContext]:
    """Wrap every workflow that can reach a model. Raises QuotaExceeded before anything is spent."""
    estimate = estimate_cost(plan)
    ctx = UsageContext(
        user_id=user_id,
        workflow_id=f"{workflow_type}-{uuid.uuid4().hex}",
        workflow_type=workflow_type,
        reserved_usd=estimate,
        hard_cap_usd=max(estimate * 1.5, 0.05),
    )
    await reserve(ctx, estimate)

    token = _current.set(ctx)
    status = "settled"
    try:
        yield ctx
    except asyncio.CancelledError:        # client disconnected
        status = "cancelled"
        raise
    except BaseException:
        status = "failed"
        raise
    finally:
        try:
            _current.reset(token)
        except ValueError:                # async generators can be closed from another context
            _current.set(None)
        # shield: the settle must finish even while this task is being cancelled
        ctx.summary = await asyncio.shield(settle(ctx, status))


# ── Read side (for the UI or an admin page) ───────────────────────────────────

async def get_status(user_id: str) -> dict:
    """Spend and remaining budget for this month. Informational only: it does not reserve,
    so do not use it to decide whether to run something. usage_guard does that atomically."""
    s = await convex_query("usage:getStatus", {"userId": user_id, "month": current_month()})
    s["globalCapUsd"] = GLOBAL_CAP_USD
    s["userDailyLimitUsd"] = USER_DAILY_LIMIT_USD
    return s