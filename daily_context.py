"""
daily_context.py
================
Point-in-time daily context for the Institutional Heavy Tank.

The scanner already knows the live absorption, VWAP and sweep. This module adds
the higher-timeframe map that the institutional desk marks before the session:

    * previous day high / low / close / open
    * previous week and previous month extremes
    * previous day POC / VAH / VAL and previous day VWAP
    * prior Asia / London / New York session extremes
    * prior day opening range
    * daily ADR, range percentile, candle anatomy
    * completed daily sweep state and the live gap state
    * daily bias from the last closed candle plus trend
    * a de-duplicated level map and next-target candidates

Only the last *closed* daily candle is used. The current, incomplete daily bar
is dropped, so the context is safe to replay in a backtest.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

log = logging.getLogger("heavy_tank.daily")


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def _utc_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        return idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
    return pd.to_datetime(idx, utc=True).tz_convert(None)


def _fmt(value: float) -> str:
    if not math.isfinite(value):
        return "n/a"
    if abs(value) >= 10_000:
        return f"{value:.0f}"
    if abs(value) >= 100:
        return f"{value:.2f}"
    return f"{value:.5f}"


def _clamp(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(value)))


def _daily_atr(daily: pd.DataFrame, period: int = 20) -> float:
    if daily is None or daily.empty:
        return 0.0
    high = daily["high"].astype(float)
    low = daily["low"].astype(float)
    close = daily["close"].astype(float)
    prev = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev).abs(), (low - prev).abs()], axis=1
    ).max(axis=1)
    value = float(tr.rolling(period, min_periods=5).mean().iloc[-1])
    if not math.isfinite(value) or value <= 0:
        value = float((high - low).tail(period).mean())
    return value if math.isfinite(value) and value > 0 else 0.0


def _week_bounds(day: date) -> tuple[date, date]:
    current_monday = day - timedelta(days=day.weekday())
    return current_monday - timedelta(days=7), current_monday


def _month_bounds(day: date) -> tuple[date, date]:
    first_current = date(day.year, day.month, 1)
    prior_end = first_current
    if day.month == 1:
        prior_start = date(day.year - 1, 12, 1)
    else:
        prior_start = date(day.year, day.month - 1, 1)
    return prior_start, prior_end


def _session_extreme(
    bars: pd.DataFrame, start_hour: int, end_hour: int
) -> tuple[float, float]:
    if bars is None or bars.empty:
        return 0.0, 0.0
    idx = _utc_index(bars)
    mask = (idx.hour >= start_hour) & (idx.hour < end_hour)
    if not bool(np.any(mask)):
        return 0.0, 0.0
    part = bars.loc[mask]
    return float(part["high"].max()), float(part["low"].min())


@dataclass
class DailyLevel:
    price: float
    label: str


# --------------------------------------------------------------------------- #
#  Context object
# --------------------------------------------------------------------------- #
@dataclass
class DailyContext:
    symbol: str
    date: str
    pdh: float
    pdl: float
    pdc: float
    pdo: float
    pwh: float = 0.0
    pwl: float = 0.0
    pmh: float = 0.0
    pml: float = 0.0
    adr: float = 0.0
    prior_range: float = 0.0
    range_pct: float = 0.0
    body_pct: float = 0.0
    upper_wick_pct: float = 0.0
    lower_wick_pct: float = 0.0
    close_position: float = 0.5
    prior_poc: float = 0.0
    prior_vah: float = 0.0
    prior_val: float = 0.0
    prior_vwap: float = 0.0
    asia_high: float = 0.0
    asia_low: float = 0.0
    london_high: float = 0.0
    london_low: float = 0.0
    ny_high: float = 0.0
    ny_low: float = 0.0
    opening_range_high: float = 0.0
    opening_range_low: float = 0.0
    bias: str = "neutral"
    bias_score: float = 0.0
    daily_trend: str = "neutral"
    sweep_state: str = "inside prior range"
    sweep_bias: str = "neutral"
    gap_state: str = "inside prior range"
    levels: list[DailyLevel] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.levels:
            self.levels = self._default_levels()

    # ---- level map ----------------------------------------------------- #
    def _default_levels(self) -> list[DailyLevel]:
        raw = [
            (self.pdh, "PDH"),
            (self.pdl, "PDL"),
            (self.pdc, "PDC"),
            (self.pdo, "PDO"),
            (self.pwh, "PWH"),
            (self.pwl, "PWL"),
            (self.pmh, "PMH"),
            (self.pml, "PML"),
            (self.prior_poc, "Prior POC"),
            (self.prior_vah, "Prior VAH"),
            (self.prior_val, "Prior VAL"),
            (self.prior_vwap, "Prior VWAP"),
            (self.asia_high, "Asia High"),
            (self.asia_low, "Asia Low"),
            (self.london_high, "London High"),
            (self.london_low, "London Low"),
            (self.ny_high, "NY High"),
            (self.ny_low, "NY Low"),
            (self.opening_range_high, "Opening Range High"),
            (self.opening_range_low, "Opening Range Low"),
        ]
        seen: set[float] = set()
        out: list[DailyLevel] = []
        for price, label in raw:
            if not math.isfinite(price) or price <= 0:
                continue
            key = round(float(price), 6)
            if key in seen:
                continue
            seen.add(key)
            out.append(DailyLevel(float(price), label))
        return sorted(out, key=lambda level: level.price)

    def level_confluence(
        self, entry: float, atr_value: float = 0.0
    ) -> tuple[bool, str, float]:
        """True when entry is sitting on a prior-day / prior-session level."""
        threshold = max(0.15 * self.adr, 0.20 * float(atr_value or 0.0))
        if threshold <= 0:
            return False, "", 0.0
        best: tuple[bool, str, float] | None = None
        for level in self.levels:
            dist = abs(float(entry) - level.price)
            if dist <= threshold and (best is None or dist < best[2]):
                best = (True, level.label, dist)
        return best or (False, "", 0.0)

    def opposing_level(
        self, entry: float, direction: str
    ) -> tuple[float, str, float]:
        """Nearest prior level ahead of the trade, not behind it."""
        long = direction.lower() == "long"
        candidates = [
            level
            for level in self.levels
            if (long and level.price > entry) or (not long and level.price < entry)
        ]
        if not candidates:
            return 0.0, "", 0.0
        level = min(candidates, key=lambda item: abs(item.price - entry))
        return level.price, level.label, abs(level.price - entry)

    def context_target(
        self,
        entry: float,
        direction: str,
        min_dist: float,
        max_dist: float,
    ) -> tuple[float, str] | None:
        """Nearest context level that clears the pip floor and ADR cap."""
        long = direction.lower() == "long"
        candidates = []
        for level in self.levels:
            dist = (level.price - entry) if long else (entry - level.price)
            if min_dist <= dist <= max_dist:
                candidates.append((dist, level.price, level.label))
        if not candidates:
            return None
        _, price, label = min(candidates, key=lambda item: item[0])
        return float(price), f"Daily {label}"

    # ---- features / display -------------------------------------------- #
    def bias_numeric(self) -> float:
        if self.bias == "bullish":
            return 1.0
        if self.bias == "bearish":
            return -1.0
        return 0.0

    def alignment(self, direction: str) -> float:
        """+1 with the daily bias, 0 neutral, -1 against it."""
        if self.bias == "neutral":
            return 0.0
        side = direction.lower()
        wanted = (
            "bullish" if side == "long"
            else "bearish" if side == "short"
            else side
        )
        return 1.0 if self.bias == wanted else -1.0

    def sweep_numeric(self) -> float:
        if self.sweep_bias == "bullish":
            return 1.0
        if self.sweep_bias == "bearish":
            return -1.0
        return 0.0

    def as_features(self, direction: str) -> dict[str, float]:
        return {
            "daily_bias": self.bias_numeric(),
            "daily_bias_strength": abs(self.bias_score),
            "daily_aligned": self.alignment(direction),
            "daily_trend": (
                1.0 if self.daily_trend == "bullish"
                else -1.0 if self.daily_trend == "bearish"
                else 0.0
            ),
            "daily_range_pct": float(self.range_pct),
            "daily_close_pos": float(self.close_position),
            "daily_body_pct": float(self.body_pct),
            "daily_upper_wick": float(self.upper_wick_pct),
            "daily_lower_wick": float(self.lower_wick_pct),
            "daily_sweep": self.sweep_numeric(),
            "daily_gap": (
                1.0 if "above" in self.gap_state
                else -1.0 if "below" in self.gap_state
                else 0.0
            ),
        }

    def telegram_line(self) -> str:
        parts = [
            f"{self.bias.upper()} BIAS",
            f"PDH {_fmt(self.pdh)}",
            f"PDL {_fmt(self.pdl)}",
        ]
        if self.prior_poc > 0:
            parts.append(f"POC {_fmt(self.prior_poc)}")
        if self.prior_vah > 0 and self.prior_val > 0:
            parts.append(f"VA {_fmt(self.prior_val)}-{_fmt(self.prior_vah)}")
        parts.append(f"ADR USED {self.range_pct * 100:.0f}%")
        if self.sweep_state not in {"inside prior range", "none", ""}:
            parts.append(self.sweep_state.upper())
        return " | ".join(parts)


# --------------------------------------------------------------------------- #
#  Builder
# --------------------------------------------------------------------------- #
def build_daily_context(
    symbol: str,
    intraday_df: pd.DataFrame,
    daily_df: pd.DataFrame | None = None,
) -> DailyContext | None:
    """Build the context from the last closed day, never today's partial bar."""
    if intraday_df is None or len(intraday_df) < 10:
        return None

    intraday = intraday_df.copy()
    idx = _utc_index(intraday)
    intraday.index = idx
    today = idx[-1].date()

    prior_mask = np.array([d < today for d in idx.date])
    prior = intraday.loc[prior_mask]
    if prior.empty:
        return None

    prior_date = max(prior.index.date)
    prior_bars = prior.loc[np.array([d == prior_date for d in prior.index.date])]
    if prior_bars.empty:
        return None

    daily_prev = pd.DataFrame()
    if daily_df is not None and not daily_df.empty:
        daily = daily_df.copy()
        didx = _utc_index(daily)
        daily.index = didx
        dprev_mask = np.array([d < today for d in didx.date])
        daily_prev = daily.loc[dprev_mask].sort_index()

    if not daily_prev.empty:
        last = daily_prev.iloc[-1]
        pdo = float(last["open"])
        pdh = float(last["high"])
        pdl = float(last["low"])
        pdc = float(last["close"])
    else:
        pdo = float(prior_bars["open"].iloc[0])
        pdh = float(prior_bars["high"].max())
        pdl = float(prior_bars["low"].min())
        pdc = float(prior_bars["close"].iloc[-1])

    if pdh <= pdl:
        return None

    adr = _daily_atr(daily_prev, 20) if not daily_prev.empty else 0.0
    if adr <= 0:
        adr = pdh - pdl
    prior_range = pdh - pdl

    # Prior-day profile / VWAP. Lazy imports avoid a scanner <-> daily cycle.
    prior_poc = prior_vah = prior_val = prior_vwap = 0.0
    try:
        from scanner import session_vwap, volume_profile

        vp = volume_profile(prior_bars)
        if vp is not None:
            prior_poc, prior_vah, prior_val = vp.poc, vp.vah, vp.val
        vwap_series = session_vwap(prior_bars)
        prior_vwap = float(vwap_series.iloc[-1])
    except Exception as exc:  # noqa: BLE001 - context must never kill the scan
        log.debug("%s: prior-day profile unavailable - %s", symbol, exc)

    # Candle anatomy.
    body = abs(pdc - pdo)
    upper_wick = pdh - max(pdo, pdc)
    lower_wick = min(pdo, pdc) - pdl
    close_position = (pdc - pdl) / prior_range if prior_range > 0 else 0.5

    # Prior week / month extremes from completed daily bars.
    pwh = pwl = pmh = pml = 0.0
    if not daily_prev.empty:
        week_start, week_end = _week_bounds(today)
        week_rows = daily_prev.loc[
            np.array([(week_start <= d < week_end) for d in daily_prev.index.date])
        ]
        if not week_rows.empty:
            pwh = float(week_rows["high"].max())
            pwl = float(week_rows["low"].min())

        month_start, month_end = _month_bounds(today)
        month_rows = daily_prev.loc[
            np.array([(month_start <= d < month_end) for d in daily_prev.index.date])
        ]
        if not month_rows.empty:
            pmh = float(month_rows["high"].max())
            pml = float(month_rows["low"].min())

    # Session extremes on the completed prior day.
    asia_high, asia_low = _session_extreme(prior_bars, 0, 4)
    london_high, london_low = _session_extreme(prior_bars, 7, 10)
    ny_high, ny_low = _session_extreme(prior_bars, 12, 15)

    opening_range_high = opening_range_low = 0.0
    first_30 = prior_bars.loc[
        np.array(
            [
                (ts.hour == 0 and ts.minute < 30)
                for ts in _utc_index(prior_bars)
            ]
        )
    ]
    if first_30.empty:
        first_30 = prior_bars.head(2)
    if not first_30.empty:
        opening_range_high = float(first_30["high"].max())
        opening_range_low = float(first_30["low"].min())

    # Daily trend from the completed daily series.
    daily_trend = "neutral"
    if not daily_prev.empty and len(daily_prev) >= 20:
        closes = daily_prev["close"].astype(float)
        ema20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
        ema50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1]) if len(closes) >= 50 else ema20
        if pdc > ema20 > ema50:
            daily_trend = "bullish"
        elif pdc < ema20 < ema50:
            daily_trend = "bearish"

    # Daily bias: last completed close versus the day before, plus trend.
    score = 0.0
    if not daily_prev.empty and len(daily_prev) >= 2:
        prev2 = daily_prev.iloc[-2]
        prev_high = float(prev2["high"])
        prev_low = float(prev2["low"])
        if pdc > prev_high:
            score += 0.60
        elif pdc < prev_low:
            score -= 0.60
        elif pdh > prev_high and pdc < prev_high:
            score -= 0.35
        elif pdl < prev_low and pdc > prev_low:
            score += 0.35

    score += 0.30 if daily_trend == "bullish" else -0.30 if daily_trend == "bearish" else 0.0
    score += (close_position - 0.5) * 0.20
    score = _clamp(score, -1.0, 1.0)
    bias = "bullish" if score >= 0.25 else "bearish" if score <= -0.25 else "neutral"

    # Completed sweep (prior week) and the live sweep / gap state.
    sweep_bias = "neutral"
    sweep_state = "inside prior range"
    if pwh > 0 and pdh > pwh and pdc < pwh:
        sweep_bias, sweep_state = "bearish", "Prior week high swept"
    elif pwl > 0 and pdl < pwl and pdc > pwl:
        sweep_bias, sweep_state = "bullish", "Prior week low swept"

    today_bars = intraday.loc[np.array([d == today for d in idx.date])]
    gap_state = "inside prior range"
    if not today_bars.empty:
        today_open = float(today_bars["open"].iloc[0])
        today_high = float(today_bars["high"].max())
        today_low = float(today_bars["low"].min())
        today_close = float(today_bars["close"].iloc[-1])

        if today_open > pdh:
            gap_state = "gap above PDH"
        elif today_open < pdl:
            gap_state = "gap below PDL"

        if today_high > pdh and today_close < pdh:
            sweep_bias, sweep_state = "bearish", "PDH swept, closed back inside"
        elif today_low < pdl and today_close > pdl:
            sweep_bias, sweep_state = "bullish", "PDL swept, closed back inside"
        elif today_close > pdh:
            sweep_bias, sweep_state = "bullish", "PDH breakout held"
        elif today_close < pdl:
            sweep_bias, sweep_state = "bearish", "PDL breakdown held"

    context = DailyContext(
        symbol=symbol,
        date=prior_date.isoformat(),
        pdh=pdh,
        pdl=pdl,
        pdc=pdc,
        pdo=pdo,
        pwh=pwh,
        pwl=pwl,
        pmh=pmh,
        pml=pml,
        adr=adr,
        prior_range=prior_range,
        range_pct=prior_range / adr if adr > 0 else 0.0,
        body_pct=body / prior_range if prior_range > 0 else 0.0,
        upper_wick_pct=upper_wick / prior_range if prior_range > 0 else 0.0,
        lower_wick_pct=lower_wick / prior_range if prior_range > 0 else 0.0,
        close_position=close_position,
        prior_poc=prior_poc,
        prior_vah=prior_vah,
        prior_val=prior_val,
        prior_vwap=prior_vwap,
        asia_high=asia_high,
        asia_low=asia_low,
        london_high=london_high,
        london_low=london_low,
        ny_high=ny_high,
        ny_low=ny_low,
        opening_range_high=opening_range_high,
        opening_range_low=opening_range_low,
        bias=bias,
        bias_score=score,
        daily_trend=daily_trend,
        sweep_state=sweep_state,
        sweep_bias=sweep_bias,
        gap_state=gap_state,
    )

    context.notes = [
        f"Daily bias {bias.upper()} ({score:+.2f}) from {prior_date.isoformat()} close",
        f"PDH {_fmt(pdh)} / PDL {_fmt(pdl)} / PDC {_fmt(pdc)}",
        f"Prior day POC {_fmt(prior_poc)} VAH {_fmt(prior_vah)} VAL {_fmt(prior_val)}",
        f"Prior day range {context.range_pct * 100:.0f}% of ADR20",
        f"Prior VWAP {_fmt(prior_vwap)}",
    ]
    if sweep_state not in {"inside prior range", "none", ""}:
        context.notes.append(sweep_state)
    return context
