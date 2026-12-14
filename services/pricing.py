"""
services/pricing.py : the model price table.

Prices are USD per 1,000,000 tokens. Checked 2026-12-11 against the providers' pricing pages
and third-party trackers. RE-CHECK THEM before relying on the numbers: providers change prices.

HOW A PRICE CHANGE IS HANDLED
  Never edit an existing row. Add a NEW row for the same model with a later `effective_from`
  and a new `version` string. Every recorded call stores the rates it was billed with and the
  `version`, so old calls keep their old cost and new calls use the new price.

COUNTING RULES (both providers)
  - `input_tokens` from LangChain INCLUDES cached tokens. Cached tokens are billed at the
    cache_read rate instead, so cost_tracker subtracts them first.
  - `output_tokens` INCLUDES reasoning / thinking tokens. They are billed as output already.
    Do not add reasoning tokens a second time.

NOT MODELLED (you do not use them today): Batch API (50% off), OpenAI Flex/Priority tiers,
Anthropic 1-hour cache writes, US-only inference (1.1x). Add rows or fields if you start to.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Rates:
    input: float                 # USD per 1M uncached input tokens
    output: float                # USD per 1M output tokens (reasoning included)
    cache_read: float = 0.0      # USD per 1M cached input tokens
    cache_write: float = 0.0     # USD per 1M cache-creation tokens (Anthropic 5-minute write)


@dataclass(frozen=True)
class PriceEntry:
    provider: str                # "openai" | "anthropic"
    model_prefix: str            # matched with startswith, so snapshots like gpt-5-mini-2025-08-07 match
    effective_from: date
    rates: Rates
    version: str                 # stored on every call


PRICES: list[PriceEntry] = [
    PriceEntry(
    provider="openai",
    model_prefix="gpt-6-luna",
    effective_from=date(2026, 9, 29),
    rates=Rates(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125),
    version="openai/gpt-6-luna@2026-12-14",
),
PriceEntry(
    provider="openai",
    model_prefix="gpt-4o-mini",
    effective_from=date(2024, 7, 18),
    rates=Rates(input=0.15, output=0.60, cache_read=0.075),
    version="openai/gpt-4o-mini@2026-12-14",
),
    PriceEntry(
        provider="anthropic",
        model_prefix="claude-sonnet-5-5",
        effective_from=date(2026, 9, 28),
        # Sources disagree on the cache-read rate ($0.20 vs $0.10 after an October change).
        # $0.20 is used because overestimating is the safe side for a spending cap.
        rates=Rates(input=2.00, output=10.00, cache_read=0.20, cache_write=2.50),
        version="anthropic/claude-sonnet-5-5@2026-12-11",
    ),
    # Example of a future change (uncomment and edit, do NOT overwrite the rows above):
    # PriceEntry("openai", "gpt-5-mini", date(2027, 3, 1), Rates(0.20, 1.60, 0.02),
    #            "openai/gpt-5-mini@2027-03-01"),
]

# Used when a model is not in the table. Deliberately expensive so an unknown model can
# never silently make the budget look healthier than it is. Calls priced this way are
# flagged price_unknown=True, so you can find them and add a real row.
FALLBACK: dict[str, PriceEntry] = {
    "openai": PriceEntry("openai", "*", date(2000, 1, 1),
                         Rates(input=2.50, output=15.00, cache_read=0.25), "fallback/openai"),
    "anthropic": PriceEntry("anthropic", "*", date(2000, 1, 1),
                            Rates(input=4.00, output=20.00, cache_read=0.20, cache_write=5.00),
                            "fallback/anthropic"),
}
_LAST_RESORT = PriceEntry("unknown", "*", date(2000, 1, 1),
                          Rates(input=4.00, output=20.00, cache_read=0.40, cache_write=5.00),
                          "fallback/unknown")


def resolve_price(provider: str, model: str, at: date | None = None) -> tuple[PriceEntry, bool]:
    """Return (price entry, price_unknown). Longest matching prefix wins, then the latest
    effective_from that is not in the future."""
    at = at or date.today()
    model = (model or "").lower()
    matches = [
        p for p in PRICES
        if p.provider == provider and model.startswith(p.model_prefix) and p.effective_from <= at
    ]
    if matches:
        best = max(matches, key=lambda p: (len(p.model_prefix), p.effective_from))
        return best, False
    return FALLBACK.get(provider, _LAST_RESORT), True