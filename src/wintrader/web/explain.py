"""Plain-language wording for the site: what a forecast says, and what drove it.

Nothing here changes a number; it only turns model output into sentences a person
can read at a glance.
"""

from __future__ import annotations

import re
from typing import Any

from wintrader.config import RegimeConfig

HORIZON_LABELS = {"1h": "Next 1 hour", "4h": "Next 4 hours", "1d": "Next 24 hours",
                  "1w": "Next 7 days"}
_TIMEFRAMES = {"htf4h_": "on the 4-hour chart", "htf1d_": "on the daily chart",
               "htf1w_": "on the weekly chart"}

# (pattern on the bare feature name, wording); the first match wins
_BAR_HOURS = {"": 1, "htf4h_": 4, "htf1d_": 24, "htf1w_": 168}  # base bars are 1 hour
_SPANS = {"ret": "price change over the last {dur}", "dist_high": "distance from the {span} high",
          "dist_low": "distance from the {span} low", "bars_since_high": "time since the {span} high",
          "bars_since_low": "time since the {span} low", "roc": "rate of change over the last {dur}"}


def duration(hours: int) -> str:
    """1 -> 'hour', 4 -> '4 hours', 24 -> 'day', 72 -> '3 days', 168 -> 'week'."""
    for size, unit in ((168, "week"), (24, "day")):
        if hours % size == 0:
            n = hours // size
            return unit if n == 1 else f"{n} {unit}s"
    return "hour" if hours == 1 else f"{hours} hours"


def span(hours: int) -> str:
    """24 -> '1-day', 168 -> '1-week', 6 -> '6-hour'."""
    if hours % 168 == 0:
        return f"{hours // 168}-week"
    if hours % 24 == 0 and hours >= 24:
        return f"{hours // 24}-day"
    return f"{hours}-hour"


_FEATURES: list[tuple[str, str]] = [
    (r"^(?:ema|sma)_dist_(\d+)$", "distance from the {0}-bar moving average"),
    (r"^ema_spread_(\d+)_(\d+)$", "gap between the {0}- and {1}-bar moving averages"),
    (r"^macd", "MACD momentum"),
    (r"^(?:adx|di_diff)$", "trend strength (ADX)"),
    (r"^ichi_", "Ichimoku cloud position"),
    (r"^supertrend_", "Supertrend direction"),
    (r"^stoch_rsi", "Stochastic RSI"),
    (r"^rsi_(\d+)$", "RSI ({0})"),
    (r"^roc_(\d+)$", "rate of change over {0} bars"),
    (r"^willr$", "Williams %R"),
    (r"^cci$", "CCI momentum"),
    (r"^(?:atr_pct|rv_|parkinson|garman|vol_)", "recent volatility"),
    (r"^bb_", "position in the Bollinger Bands"),
    (r"^keltner", "position in the Keltner Channel"),
    (r"^squeeze", "volatility squeeze"),
    (r"^dist_high_(\d+)$", "distance from the {0}-bar high"),
    (r"^dist_low_(\d+)$", "distance from the {0}-bar low"),
    (r"^bars_since_high_(\d+)$", "time since the {0}-bar high"),
    (r"^bars_since_low_(\d+)$", "time since the {0}-bar low"),
    (r"^range_", "position in the recent price range"),
    (r"^pivot", "distance from recent swing points"),
    (r"^vwap", "distance from the volume-weighted average price"),
    (r"^(?:volume|obv|mfi|cmf|rel_volume)", "trading volume"),
    (r"^flow_spot_perp", "spot vs futures buying pressure"),
    (r"^flow_", "buyer vs seller pressure"),
    (r"^fear_greed", "Crypto Fear & Greed index"),
    (r"^funding", "futures funding rate"),
    (r"^basis", "gap between spot and futures prices"),
    (r"^oi_", "futures open interest"),
    (r"^ls_ratio", "traders' long/short ratio"),
    (r"^stablecoin", "stablecoin supply"),
    (r"^active_addresses", "Bitcoin active addresses"),
    (r"^hash_rate", "Bitcoin hash rate"),
    (r"^sp500", "S&P 500"),
    (r"^nasdaq", "Nasdaq"),
    (r"^dxy", "US dollar index"),
    (r"^gold", "gold price"),
    (r"^us10y", "US 10-year bond yield"),
    (r"^vix", "stock-market fear index (VIX)"),
    (r"^beta", "how strongly the coin follows BTC"),
    (r"^(?:pair_|corr_)", "link with BTC and ETH"),
    (r"^(?:hour_|dow_|time_to_funding)", "time of day and week"),
    (r"^autocorr", "short-term price pattern"),
    (r"^efficiency", "how smooth the recent trend is"),
    (r"^(?:hurst|katz|fracdiff)", "price-pattern statistics"),
    (r"^(?:trend|vol_rank|vol_regime|trend_regime|trend_gap)", "market regime"),
]


def feature_label(name: str, reference: str = "BTC") -> str:
    """'htf4h_rsi_14' -> 'RSI (14) on the 4-hour chart'; 'ref_ret_1' -> "BTC's price
    change over the last 1 bars". Unknown names fall back to readable words."""
    prefix, rest = "", name
    if rest.startswith("ref_"):
        prefix, rest = f"{reference}'s ", rest[4:]
    where, hours = "", 1
    for tag, words in _TIMEFRAMES.items():
        if rest.startswith(tag):
            where, rest, hours = f" {words}", rest[len(tag):], _BAR_HOURS[tag]
            break
    m = re.match(r"^(ret|dist_high|dist_low|bars_since_high|bars_since_low|roc)_(\d+)$", rest)
    if m:
        # a lookback in bars becomes a stretch of time; the timeframe is then implied
        total = int(m.group(2)) * hours
        return prefix + _SPANS[m.group(1)].format(span=span(total), dur=duration(total))
    for pattern, wording in _FEATURES:
        m = re.match(pattern, rest)
        if m:
            text = wording.format(*m.groups())
            break
    else:
        text = rest.replace("_", " ")
    text = text.replace("last 1 bars", "last bar").replace("1 bars", "1 bar")
    return f"{prefix}{text}{where}"


def drivers(top_features: list[dict[str, Any]], reference: str, limit: int = 3
            ) -> list[dict[str, str]]:
    """The strongest inputs behind a forecast, in words, without repeats."""
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for f in top_features:
        text = feature_label(str(f["feature"]), reference)
        if text in seen:
            continue
        seen.add(text)
        out.append({"text": text, "pushes": "up" if f["contribution"] > 0 else "down"})
        if len(out) == limit:
            break
    return out


def verdict(p_up: float, regime: RegimeConfig) -> dict[str, str]:
    """Direction and strength of a forecast, from how far P(up) is from 50%."""
    edge = p_up - 0.5
    direction = "up" if edge > 0 else "down"
    side = "flat or down" if direction == "down" else direction
    size = abs(edge)
    if size < 0.01:
        return {"direction": "flat", "strength": "none",
                "headline": "No clear direction",
                "detail": "The chances are close to a coin flip."}
    if size < regime.confidence_medium:
        strength, headline = "weak", f"Slight lean {side}"
    elif size < regime.confidence_high:
        strength, headline = "moderate", f"Leans {side}"
    else:
        strength, headline = "strong", f"Strong lean {side}"
    return {"direction": direction, "strength": strength, "headline": headline,
            "detail": f"{max(p_up, 1 - p_up):.0%} chance the price ends {side}."}
