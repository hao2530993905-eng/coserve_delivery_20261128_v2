"""Summarize reported generator tokens without counting thinking twice."""
from __future__ import annotations

from collections.abc import Iterable

COUNTERS = {
    "uncached_input_tokens": "inputTokens",
    "cache_read_input_tokens": "cacheReadInputTokens",
    "cache_creation_input_tokens": "cacheCreationInputTokens",
    "output_tokens": "outputTokens",
}


def model_token_usage(model_usage: dict, *, complete: bool = True) -> dict:
    """Normalize one attempt's CLI modelUsage; unknown totals remain null."""
    totals = dict.fromkeys(COUNTERS, 0)
    thinking = 0
    thinking_reported = bool(model_usage)
    core_reported = bool(model_usage)
    for usage in model_usage.values():
        for field, wire_name in COUNTERS.items():
            value = usage.get(wire_name)
            valid = type(value) is int and value >= 0
            if valid:
                totals[field] += value
            elif wire_name in ("inputTokens", "outputTokens"):
                core_reported = False
        value = usage.get("thinkingTokens")
        if type(value) is int and value >= 0:
            thinking += value
        else:
            thinking_reported = False
    input_tokens = sum(totals[key] for key in ("uncached_input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    reported_total = input_tokens + totals["output_tokens"]
    known = complete and core_reported
    return {**totals, "input_tokens": input_tokens,
            "thinking_tokens": thinking if thinking_reported else None,
            "reported_total_tokens": reported_total,
            "total_tokens": reported_total if known else None,
            "complete": known, "attempts": 1,
            "attempts_without_complete_usage": 0 if known else 1}


def sum_token_usage(usages: Iterable[dict]) -> dict:
    """Sum positions or rounds; retain incomplete coverage from any child."""
    values = list(usages)
    fields = [*COUNTERS, "input_tokens", "reported_total_tokens", "attempts", "attempts_without_complete_usage"]
    result = {field: sum(value[field] for value in values) for field in fields}
    result["complete"] = all(value["complete"] for value in values)
    result["total_tokens"] = result["reported_total_tokens"] if result["complete"] else None
    result["thinking_tokens"] = (sum(value["thinking_tokens"] for value in values)
                                 if all(value["thinking_tokens"] is not None for value in values) else None)
    return result
