"""
scanner.py
==========
Institutional order-flow detection.

The trigger is deliberately lean:

    1. ABSORPTION       - volume Z-score >= 1.5 while the candle range is under
                          0.5x its rolling average. Aggressive flow is being
                          absorbed by passive institutional limit orders.
    2. VWAP BIAS        - price must sit on the absorption side of session VWAP,
                          unless it is within 0.1% of VWAP, where the absorption
                          direction is allowed to lead.

Liquidity sweeps, daily bias, daily levels and DXY / US10Y divergence are
context, not blockers. They are logged and carried into the narrative so the
trader can see what supported or fought the setup.

Everything is point-in-time. Swings are fractal and confirmed only after the
right-hand bars print, so no detection looks into the future.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import ScannerConfig, settings
from daily_context import DailyContext
from order_flow import analyse_flow

log = logging.getLogger("heavy_tank.scanner")


# --------------------------------------------------------------------------- #
#  Data containers
# --------------------------------------------------------------------------- #
@dataclass
class Swing:
    index: int
    price: float
    kind: str  # "high" | "low"


@dataclass
class Zone:
    kind: str        # "fvg" | "ob"
    direction: str   # "bullish" | "bearish"
    top: float
    bottom: float
    formed_at: int
    mitigated: bool = False


@dataclass
class StructureBreak:
    index: int
    direction: str   # "bullish" | "bearish"
    level: float
    is_choch: bool


@dataclass
class Sweep:
    index: int
    direction: str   # "bullish" = sell-side swept, "bearish" = buy-side swept
    level: float
    extreme: float


@dataclass
class Absorption:
    index: int
    direction: str   # "bullish" | "bearish"
    price: float     # close of the absorbing bar
    extreme: float   # low (bullish) / high (bearish) of the absorbing bar
    volume_z: float
    range_ratio: float
    proxy: bool = False   # True when feed volume is missing and a proxy is used


@dataclass
class HTFBias:
    bias: str        # "bullish" | "bearish" | "neutral"
    vwap: float
    close: float
    higher_highs: bool
    lower_lows: bool


@dataclass
class VolumeProfile:
    poc: float
    vah: float
    val: float
    price: float

    @property
    def position(self) -> str:
        if self.price > self.vah:
            return "premium"
        if self.price < self.val:
            return "discount"
        return "value"


@dataclass
class Setup:
    symbol: str
    direction: str
    bias: str
    entry: float
    sweep: Sweep | None
    absorption: Absorption
    structure: StructureBreak
    vp: VolumeProfile
    vwap: float
    zones: list[Zone] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    pattern: str = "Absorption + VWAP Bias"
    confidence: float = 0.0
    daily: DailyContext | None = None
    order_blocks: list[Zone] = field(default_factory=list)
    trigger_kind: str = "absorption"   # "absorption" | "structural"
    htf_bias: str = "neutral"

    @property
    def vwap_soft(self) -> bool:
        if not self.entry or not self.vwap:
            return True
        return abs(self.entry - self.vwap) / self.entry <= 0.001

    @property
    def vwap_aligned(self) -> bool:
        if self.vwap_soft:
            return True
        if self.direction == "long":
            return self.entry > self.vwap
        return self.entry < self.vwap

    @property
    def daily_aligned(self) -> bool:
        return bool(self.daily and self.daily.bias == self.bias)

    @property
    def daily_opposed(self) -> bool:
        return bool(
            self.daily
            and self.daily.bias != "neutral"
            and self.daily.bias != self.bias
        )

    @property
    def daily_level_hit(self) -> tuple[bool, str, float]:
        if self.daily is None:
            return False, "", 0.0
        return self.daily.level_confluence(self.entry)

    @property
    def confluence_count(self) -> int:
        """Core trigger plus optional institutional context."""
        count = 2
        count += 1 if self.sweep is not None else 0
        count += 1 if any(z.kind == "fvg" for z in self.zones) else 0
        count += 1 if any(z.kind == "ob" for z in self.zones) else 0
        count += 1 if self.vp.position in ("discount", "premium") else 0
        count += 1 if self.daily_aligned else 0
        count += 1 if self.daily_level_hit[0] else 0
        count += 1 if self.htf_bias == self.bias else 0
        count += 1 if self.vwap_aligned else 0
        return count

    @property
    def prior_confidence(self) -> float:
        prior = 0.45 + 0.12 * self.confluence_count
        if self.daily_opposed:
            prior -= 0.10
        if not self.vwap_aligned:
            prior -= 0.06
        if self.trigger_kind == "structural":
            prior -= 0.02
        return max(0.0, min(0.92, prior))

    @property
    def score(self) -> int:
        if self.trigger_kind == "structural":
            s = 55
            s += 10 if self.structure.is_choch else 8
            s += 8 if any(z.kind == "fvg" for z in self.zones) else 0
            s += 9 if any(z.kind == "ob" for z in self.zones) else 0
            s += 6 if self.sweep is not None else 0
            s += 4 if self.htf_bias == self.bias else 0
            s += 4 if self.daily_aligned else 0
            s += 4 if self.vwap_aligned else -6
            if self.daily_opposed:
                s -= 6
            return max(0, min(s, 100))

        s = 50
        s += min(15, int(self.absorption.volume_z * 5))
        s += 8 if self.absorption.range_ratio < 0.35 else 4
        s += 10 if self.vp.position in ("discount", "premium") else 0
        s += 8 if any(z.kind == "fvg" for z in self.zones) else 0
        s += 9 if any(z.kind == "ob" for z in self.zones) else 0
        s += 4 if self.htf_bias == self.bias else 0
        s += 4 if self.vwap_aligned else -6
        if self.daily_aligned:
            s += 6
        elif self.daily_opposed:
            s -= 6
        if self.daily_level_hit[0]:
            s += 5
        return max(0, min(s, 100))


def setup_features(setup: Setup, flow=None, macro: dict[str, float] | None = None) -> dict:
    """Numeric-only feature vector shared by the gate and the learning loop."""
    macro = macro or {}
    vwap_dist = (setup.entry - setup.vwap) / setup.entry if setup.entry else 0.0
    vwap_soft = setup.vwap_soft
    vwap_aligned = setup.vwap_aligned
    features = {
        "score": setup.score / 100.0,
        "confluence": float(setup.confluence_count),
        "absorption_z": float(setup.absorption.volume_z),
        "range_ratio": float(setup.absorption.range_ratio),
        "vwap_dist": float(vwap_dist),
        "vwap_aligned": 1.0 if vwap_aligned else 0.0,
        "vwap_soft": 1.0 if vwap_soft else 0.0,
        "has_sweep": 1.0 if setup.sweep is not None else 0.0,
        "vp_extreme": 1.0 if setup.vp.position in ("discount", "premium") else 0.0,
        "n_zones": float(len(setup.zones)),
        "has_fvg": float(any(z.kind == "fvg" for z in setup.zones)),
        "has_ob": float(any(z.kind == "ob" for z in setup.zones)),
        "cvd_slope": float(getattr(flow, "cvd_slope", 0.0) or 0.0),
        "flow_agrees": float(flow is not None and getattr(flow, "bias", "neutral") == setup.bias),
        "dxy_pct": float(macro.get("DXY_pct", 0.0)),
        "us10y_pct": float(macro.get("US10Y_pct", 0.0)),
        "direction_long": 1.0 if setup.direction == "long" else 0.0,
        "trigger_structural": 1.0 if setup.trigger_kind == "structural" else 0.0,
        "htf_aligned": 1.0 if setup.htf_bias == setup.bias else 0.0,
    }
    if setup.daily is not None:
        features.update(setup.daily.as_features(setup.direction))
        hit, _, dist = setup.daily.level_confluence(setup.entry)
        features["daily_level_confluence"] = 1.0 if hit else 0.0
        features["daily_level_distance"] = float(dist / setup.entry) if setup.entry else 0.0
    else:
        features.update(
            {
                "daily_bias": 0.0,
                "daily_bias_strength": 0.0,
                "daily_aligned": 0.0,
                "daily_trend": 0.0,
                "daily_range_pct": 0.0,
                "daily_close_pos": 0.5,
                "daily_body_pct": 0.0,
                "daily_upper_wick": 0.0,
                "daily_lower_wick": 0.0,
                "daily_sweep": 0.0,
                "daily_gap": 0.0,
                "daily_level_confluence": 0.0,
                "daily_level_distance": 0.0,
            }
        )
    return features


# --------------------------------------------------------------------------- #
#  Primitive indicators
# --------------------------------------------------------------------------- #
def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def _effective_volume(df: pd.DataFrame) -> tuple[pd.Series, bool]:
    """Real volume when the feed supplies it; otherwise a compression proxy."""
    vol = df["volume"].astype(float)
    if (vol > 0).mean() >= 0.30:
        return vol, False
    rng = (df["high"] - df["low"]).astype(float)
    proxy = 1.0 / rng.replace(0.0, np.nan)
    proxy = proxy.fillna(proxy.median()).fillna(1.0)
    return proxy, True


def _profile_volume(df: pd.DataFrame) -> tuple[pd.Series, bool]:
    """Volume-at-price weight: real volume, or range as the activity proxy."""
    vol = df["volume"].astype(float)
    if (vol > 0).mean() >= 0.30:
        return vol, False
    rng = (df["high"] - df["low"]).astype(float)
    proxy = rng.replace(0.0, np.nan)
    proxy = proxy.fillna(proxy.median()).fillna(1e-9)
    return proxy, True


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """Session-anchored VWAP (UTC day reset)."""
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    vol, _ = _profile_volume(df)
    idx = _utc_naive_index(df)
    day = pd.Series(idx.date, index=df.index)
    pv = (typical * vol).groupby(day).cumsum()
    vv = vol.groupby(day).cumsum().replace(0.0, np.nan)
    return (pv / vv).ffill().fillna(typical)


def _utc_naive_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        return idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
    return pd.to_datetime(idx, utc=True).tz_convert(None)


# --------------------------------------------------------------------------- #
#  Swings / structure / liquidity (kept from the SMC layer)
# --------------------------------------------------------------------------- #
def find_swings(df: pd.DataFrame, lookback: int = 5) -> list[Swing]:
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    n = len(df)
    swings: list[Swing] = []
    for i in range(lookback, n - lookback):
        window_h = highs[i - lookback : i + lookback + 1]
        window_l = lows[i - lookback : i + lookback + 1]
        if highs[i] == window_h.max() and np.count_nonzero(window_h == highs[i]) == 1:
            swings.append(Swing(i, float(highs[i]), "high"))
        if lows[i] == window_l.min() and np.count_nonzero(window_l == lows[i]) == 1:
            swings.append(Swing(i, float(lows[i]), "low"))
    return swings


def detect_structure(df: pd.DataFrame, swings: list[Swing]) -> list[StructureBreak]:
    if not swings:
        return []
    closes = df["close"].to_numpy()
    breaks: list[StructureBreak] = []
    trend = "neutral"
    last_high: Swing | None = None
    last_low: Swing | None = None
    swing_iter = iter(swings)
    pending = next(swing_iter, None)

    for i in range(len(df)):
        while pending is not None and pending.index <= i:
            if pending.kind == "high":
                last_high = pending
            else:
                last_low = pending
            pending = next(swing_iter, None)

        if last_high is not None and closes[i] > last_high.price:
            breaks.append(StructureBreak(i, "bullish", last_high.price, trend == "bearish"))
            trend = "bullish"
            last_high = None
        if last_low is not None and closes[i] < last_low.price:
            breaks.append(StructureBreak(i, "bearish", last_low.price, trend == "bullish"))
            trend = "bearish"
            last_low = None
    return breaks


def detect_fvgs(df: pd.DataFrame, atr_series: pd.Series) -> list[Zone]:
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    zones: list[Zone] = []
    min_gap = atr_series.to_numpy() * settings.scanner.fvg_min_atr
    for i in range(2, len(df)):
        if lows[i] > highs[i - 2] and (lows[i] - highs[i - 2]) >= min_gap[i]:
            zones.append(Zone("fvg", "bullish", float(lows[i]), float(highs[i - 2]), i - 1))
        if highs[i] < lows[i - 2] and (lows[i - 2] - highs[i]) >= min_gap[i]:
            zones.append(Zone("fvg", "bearish", float(lows[i - 2]), float(highs[i]), i - 1))
    for z in zones:
        future = slice(z.formed_at + 1, len(df))
        if z.direction == "bullish" and np.any(lows[future] <= z.bottom):
            z.mitigated = True
        if z.direction == "bearish" and np.any(highs[future] >= z.top):
            z.mitigated = True
    return zones


def detect_order_blocks(
    df: pd.DataFrame, breaks: list[StructureBreak], atr_series: pd.Series
) -> list[Zone]:
    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    atr_arr = atr_series.to_numpy()
    zones: list[Zone] = []
    for brk in breaks:
        i = brk.index
        if i < 3 or abs(closes[i] - opens[i]) < settings.scanner.ob_displacement_atr * atr_arr[i]:
            continue
        for j in range(i - 1, max(i - 15, 0), -1):
            if brk.direction == "bullish" and closes[j] < opens[j]:
                zones.append(Zone("ob", "bullish", float(highs[j]), float(lows[j]), j))
                break
            if brk.direction == "bearish" and closes[j] > opens[j]:
                zones.append(Zone("ob", "bearish", float(highs[j]), float(lows[j]), j))
                break
    return zones


def detect_sweeps(df: pd.DataFrame, swings: list[Swing]) -> list[Sweep]:
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    lookback = settings.scanner.sweep_lookback
    sweeps: list[Sweep] = []
    swing_lows = [s for s in swings if s.kind == "low"]
    swing_highs = [s for s in swings if s.kind == "high"]
    for i in range(len(df)):
        for s in swing_lows:
            if 0 < i - s.index <= lookback and lows[i] < s.price and closes[i] > s.price:
                sweeps.append(Sweep(i, "bullish", s.price, float(lows[i])))
                break
        for s in swing_highs:
            if 0 < i - s.index <= lookback and highs[i] > s.price and closes[i] < s.price:
                sweeps.append(Sweep(i, "bearish", s.price, float(highs[i])))
                break
    return sweeps


# --------------------------------------------------------------------------- #
#  Absorption: the primary institutional trigger
# --------------------------------------------------------------------------- #
def detect_absorption(df: pd.DataFrame, lookback: int | None = None) -> Absorption | None:
    """
    High volume absorbed into a tight range = passive limit orders eating
    aggressive flow. Volume Z-score is measured against the prior 20 bars so the
    current candle cannot inflate its own baseline.

    The search window is wider than the old five-bar window. A valid absorption
    does not stop being valid simply because five candles printed; the entry
    guard in `scan_symbol` rejects it only when price has already run away.
    """
    if len(df) < 25:
        return None

    lookback = int(lookback or settings.scanner.absorption_lookback)
    lookback = max(1, lookback)

    vol, proxy = _effective_volume(df)
    mean = vol.rolling(20, min_periods=10).mean().shift(1)
    std = vol.rolling(20, min_periods=10).std().shift(1).replace(0.0, np.nan)
    vol_z = (vol - mean) / std

    rng = (df["high"] - df["low"]).astype(float)
    avg_rng = rng.rolling(20, min_periods=10).mean().shift(1)
    range_ratio = rng / avg_rng.replace(0.0, np.nan)

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()

    # Use closed candles only: the final bar is still forming.
    for i in range(len(df) - 2, max(len(df) - lookback - 1, 20), -1):
        z = vol_z.iloc[i]
        rr = range_ratio.iloc[i]
        if pd.isna(z) or pd.isna(rr):
            continue
        if z < settings.scanner.absorption_z or rr >= settings.scanner.absorption_range_ratio:
            continue
        span = highs[i] - lows[i]
        if span <= 0:
            continue
        close_pos = (closes[i] - lows[i]) / span
        if close_pos >= 0.55:
            direction, extreme = "bullish", float(lows[i])
        elif close_pos <= 0.45:
            direction, extreme = "bearish", float(highs[i])
        else:
            continue
        return Absorption(
            index=i,
            direction=direction,
            price=float(closes[i]),
            extreme=extreme,
            volume_z=float(z),
            range_ratio=float(rr),
            proxy=proxy,
        )
    return None


# --------------------------------------------------------------------------- #
#  Volume profile
# --------------------------------------------------------------------------- #
def volume_profile(df: pd.DataFrame, bins: int | None = None) -> VolumeProfile | None:
    if df is None or df.empty:
        return None
    bins = bins or settings.scanner.vp_bins
    price = float(df["close"].iloc[-1])
    lo, hi = float(df["low"].min()), float(df["high"].max())
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    hist = np.zeros(bins)
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    vols, _ = _profile_volume(df)
    for h, l, v in zip(highs, lows, vols.to_numpy()):
        if v <= 0:
            continue
        a = np.searchsorted(edges, l, side="right") - 1
        b = np.searchsorted(edges, h, side="left")
        a, b = max(a, 0), min(b, bins - 1)
        if b >= a:
            hist[a : b + 1] += v / max(b - a + 1, 1)
    poc_idx = int(np.argmax(hist))
    total = hist.sum()
    if total <= 0:
        return VolumeProfile(price, price, price, price)
    lo_i = hi_i = poc_idx
    acc = hist[poc_idx]
    while acc < 0.70 * total and (lo_i > 0 or hi_i < bins - 1):
        left = hist[lo_i - 1] if lo_i > 0 else -1.0
        right = hist[hi_i + 1] if hi_i < bins - 1 else -1.0
        if left >= right and lo_i > 0:
            lo_i -= 1
            acc += hist[lo_i]
        elif hi_i < bins - 1:
            hi_i += 1
            acc += hist[hi_i]
        else:
            break
    return VolumeProfile(
        poc=float(centers[poc_idx]),
        vah=float(centers[hi_i]),
        val=float(centers[lo_i]),
        price=price,
    )


# --------------------------------------------------------------------------- #
#  Macro / options-flow proxy
# --------------------------------------------------------------------------- #
def _base_symbol(symbol: str) -> str:
    s = symbol.upper()
    for suffix in ("=X", "=F", "-USD"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


def macro_diverges(symbol: str, direction: str, macro: dict[str, float] | None) -> tuple[bool, str]:
    """
    DXY and US10Y as the options-flow proxy.

    DXY up / yields up = dollar demand. A short-dollar trade into that tape is
    fighting the flow; a long-dollar trade into falling DXY / yields is the
    mirror. Non-USD crosses are checked against the dollar leg they lean on.
    """
    macro = macro or {}
    dxy = float(macro.get("DXY_pct", 0.0))
    yld = float(macro.get("US10Y_pct", 0.0))
    th = 0.05
    s = _base_symbol(symbol)
    is_long = direction == "long"

    dxy_up, dxy_down = dxy > th, dxy < -th
    y_up, y_down = yld > th, yld < -th

    if s.startswith(("XAU", "XAG")) or s in {"GC", "SI"}:
        if is_long and (dxy_up or y_up):
            return True, f"long metal vs DXY {dxy:+.2f}% / US10Y {yld:+.2f}%"
        if not is_long and (dxy_down or y_down):
            return True, f"short metal vs DXY {dxy:+.2f}% / US10Y {yld:+.2f}%"
        return False, ""

    if s in {"BTC", "ETH"}:
        if is_long and dxy_up:
            return True, f"long crypto vs rising DXY {dxy:+.2f}%"
        if not is_long and dxy_down:
            return True, f"short crypto vs falling DXY {dxy:+.2f}%"
        return False, ""

    if s.endswith("USD"):                 # EURUSD, GBPUSD, AUDUSD ...
        long_usd = not is_long
    elif s.startswith("USD"):             # USDJPY, USDCHF ...
        long_usd = is_long
    elif "JPY" in s:                      # EURJPY, GBPJPY ... long = short JPY
        long_usd = not is_long
    else:
        long_usd = None

    if long_usd is True and (dxy_down or y_down):
        return True, f"{direction} {s} needs USD strength, DXY {dxy:+.2f}% / US10Y {yld:+.2f}%"
    if long_usd is False and (dxy_up or y_up):
        return True, f"{direction} {s} needs USD weakness, DXY {dxy:+.2f}% / US10Y {yld:+.2f}%"
    return False, ""


# --------------------------------------------------------------------------- #
#  Confluence engine
# --------------------------------------------------------------------------- #
def _synthetic_structure(df: pd.DataFrame, ab: Absorption) -> StructureBreak:
    level = float(df["low"].iloc[max(ab.index - 5, 0) : ab.index + 1].min()) \
        if ab.direction == "bullish" else \
        float(df["high"].iloc[max(ab.index - 5, 0) : ab.index + 1].max())
    return StructureBreak(ab.index, ab.direction, level, False)


def detect_judas(df: pd.DataFrame, sweep: Sweep, bias: str) -> bool:
    try:
        idx = _utc_naive_index(df)
        ts = idx[sweep.index]
    except (IndexError, TypeError, ValueError):
        return False
    if not (7 <= ts.hour < 10):
        return False
    same_day = idx.date == ts.date()
    asian = same_day & (idx.hour >= 0) & (idx.hour < 4)
    if not asian.any():
        return False
    asian_high = float(df.loc[asian, "high"].max())
    asian_low = float(df.loc[asian, "low"].min())
    bar = df.iloc[sweep.index]
    if bias == "bearish":
        return float(bar["high"]) > asian_high and float(bar["close"]) < asian_high
    return float(bar["low"]) < asian_low and float(bar["close"]) > asian_low


# --------------------------------------------------------------------------- #
#  Higher-timeframe bias and structural confluence
# --------------------------------------------------------------------------- #
def _resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    out = df.resample(rule).agg(agg)
    return out.dropna(subset=["open", "close"])


def detect_htf_bias(df: pd.DataFrame) -> HTFBias:
    """H1 bias from completed candles: close vs H1 VWAP + HH/LL structure.

    The live trigger stays on M15, but direction comes from the higher timeframe.
    A neutral H1 bias blocks the structural path; absorption can still fire on
    its own because absorption is the primary institutional trigger.
    """
    if df is None or len(df) < 20:
        return HTFBias("neutral", 0.0, 0.0, False, False)
    try:
        h1 = _resample_ohlcv(df, "1h")
    except (TypeError, ValueError):
        return HTFBias("neutral", 0.0, 0.0, False, False)
    if len(h1) < 8:
        return HTFBias("neutral", 0.0, 0.0, False, False)

    completed = h1.iloc[:-1] if len(h1) > 8 else h1
    vwap_series = session_vwap(completed)
    vwap = float(vwap_series.iloc[-1]) if len(vwap_series) else 0.0
    close = float(completed["close"].iloc[-1])
    swings = find_swings(completed, 2)
    highs = [s.price for s in swings if s.kind == "high"]
    lows = [s.price for s in swings if s.kind == "low"]
    higher_highs = len(highs) >= 2 and highs[-1] > highs[-2]
    lower_lows = len(lows) >= 2 and lows[-1] < lows[-2]

    bias = "neutral"
    if vwap > 0 and close > vwap and higher_highs:
        bias = "bullish"
    elif vwap > 0 and close < vwap and lower_lows:
        bias = "bearish"
    return HTFBias(bias, vwap, close, higher_highs, lower_lows)


def _zone_distance(entry: float, zone: Zone) -> float:
    if zone.bottom <= entry <= zone.top:
        return 0.0
    return min(abs(entry - zone.top), abs(entry - zone.bottom))


def detect_structural_setup(
    symbol: str,
    df: pd.DataFrame,
    atr_series: pd.Series,
    swings: list[Swing],
    breaks: list[StructureBreak],
    fvgs: list[Zone],
    obs: list[Zone],
    sweeps: list[Sweep],
    vp: VolumeProfile,
    vwap: float,
    htf: HTFBias,
    macro: dict[str, float] | None = None,
    daily: DailyContext | None = None,
    flow=None,
) -> Setup | None:
    """SMC continuation trigger used when absorption is absent.

    This is the same institutional logic the standalone SMC scanners use:
    H1 bias -> recent BOS/CHoCH -> price reacting at a fresh OB/FVG -> optional
    liquidity sweep, CVD divergence and ATR expansion. It is not a moving-average
    crossover and it does not replace absorption; it widens the scanner so a
    clean structural entry is not invisible just because no absorption printed.
    """
    cfg = settings.scanner
    if htf.bias == "neutral" or df is None or len(df) < 50:
        return None

    bias = htf.bias
    direction = "long" if bias == "bullish" else "short"
    entry = float(df["close"].iloc[-1])
    atr_val = float(atr_series.iloc[-1])
    if not np.isfinite(atr_val) or atr_val <= 0:
        return None

    last = len(df) - 1
    recent_start = max(0, last - cfg.structure_recent_bars)
    recent_breaks = [
        b for b in breaks
        if b.index >= recent_start and b.direction == bias
    ]

    zone_start = max(0, last - cfg.zone_recent_bars)
    candidates = [
        z for z in (*fvgs, *obs)
        if not z.mitigated
        and z.direction == bias
        and z.formed_at >= zone_start
    ]
    if not candidates:
        return None

    touches = [
        z for z in candidates
        if _zone_distance(entry, z) <= cfg.zone_touch_atr * atr_val
    ]
    if not touches:
        return None
    touches.sort(key=lambda z: (_zone_distance(entry, z), 0 if z.kind == "ob" else 1))
    zone = touches[0]

    sweep = next(
        (
            s for s in reversed(sweeps)
            if s.direction == bias and 0 <= last - s.index <= cfg.sweep_lookback
        ),
        None,
    )
    flow = flow or analyse_flow(df)
    flow_div = bool(flow is not None and getattr(flow, "divergence", None) == bias)
    atr_avg = float(atr_series.tail(20).mean())
    expansion = bool(atr_avg > 0 and atr_val > atr_avg * 1.15)
    vwap_dist_pct = abs(entry - vwap) / entry if entry else 0.0
    vwap_soft = vwap_dist_pct <= 0.001
    vwap_aligned = (
        vwap_soft
        or (direction == "long" and entry > vwap)
        or (direction == "short" and entry < vwap)
    )

    # A fresh zone touch is the entry. Directional confirmation can come from a
    # break, a sweep, CVD divergence or an expansion leg; requiring every one of
    # them at once is what made the old scanner blind.
    confirmations: list[str] = []
    if recent_breaks:
        confirmations.append("BOS/CHoCH")
    if sweep is not None:
        confirmations.append("liquidity sweep")
    if flow_div:
        confirmations.append("CVD divergence")
    if expansion:
        confirmations.append("ATR expansion")
    if not confirmations:
        return None

    has_ob = any(z.kind == "ob" for z in candidates)
    has_fvg = any(z.kind == "fvg" for z in candidates)
    structure = (
        recent_breaks[-1]
        if recent_breaks
        else StructureBreak(
            zone.formed_at,
            bias,
            float(zone.bottom if bias == "bullish" else zone.top),
            False,
        )
    )
    levels = [zone.bottom if bias == "bullish" else zone.top]
    if sweep is not None:
        levels.append(float(sweep.extreme))
    extreme = min(levels) if bias == "bullish" else max(levels)

    absorption = Absorption(
        index=structure.index,
        direction=bias,
        price=entry,
        extreme=float(extreme),
        volume_z=0.0,
        range_ratio=1.0,
        proxy=True,
    )

    notes = [
        f"H1 bias {bias.upper()} | close {htf.close:.5f} vs H1 VWAP {htf.vwap:.5f}",
        f"Price reacting at {zone.kind.upper()} {zone.bottom:.5f}-{zone.top:.5f}",
        f"Directional confirmation: {', '.join(confirmations)}",
    ]
    if recent_breaks:
        notes.append(
            f"Recent {'CHoCH' if structure.is_choch else 'BOS'} "
            f"{bias} at {structure.level:.5f}"
        )
    if sweep is not None:
        notes.append(
            f"{'Sell' if direction == 'long' else 'Buy'}-side liquidity swept "
            f"at {sweep.level:.5f}"
        )
    if flow_div:
        notes.append("CVD divergence confirms the reversal leg")
    if expansion:
        notes.append("ATR expansion confirms displacement")
    notes.append(
        f"VWAP {vwap:.5f} within 0.10% - soft bias allows {direction}"
        if vwap_soft
        else (
            f"VWAP {vwap:.5f} aligned with {direction} bias"
            if vwap_aligned
            else f"VWAP {vwap:.5f} opposed - soft bias, lower confidence"
        )
    )
    notes.append(f"Intraday value area POC {vp.poc:.5f} ({vp.position})")

    diverges, why = macro_diverges(symbol, direction, macro)
    if diverges:
        notes.append(f"Macro divergence (soft): {why}")
    if daily is not None:
        context_note = (
            f"Daily bias {daily.bias.upper()} | PDH {daily.pdh:.5f} "
            f"PDL {daily.pdl:.5f}"
        )
        if daily.prior_poc > 0:
            context_note += f" | prior POC {daily.prior_poc:.5f}"
        notes.append(context_note)
        if daily.daily_trend != "neutral":
            notes.append(f"Daily structure {daily.daily_trend}")
        if daily.bias != "neutral" and daily.bias != bias:
            notes.append("Daily bias opposes setup - warning only, not blocking")

    pattern = "SMC Confluence + " + zone.kind.upper() + " Reaction"
    if has_ob and has_fvg:
        pattern += " + OB/FVG"
    if recent_breaks:
        pattern += " + BOS/CHoCH"
    if sweep is not None:
        pattern += " + Liquidity Sweep"
    if flow_div:
        pattern += " + CVD Divergence"
    if expansion:
        pattern += " + ATR Expansion"

    setup = Setup(
        symbol=symbol,
        direction=direction,
        bias=bias,
        entry=entry,
        sweep=sweep,
        absorption=absorption,
        structure=structure,
        vp=vp,
        vwap=vwap,
        zones=[zone] + [z for z in candidates if z is not zone],
        notes=notes,
        pattern=pattern,
        daily=daily,
        order_blocks=obs,
        trigger_kind="structural",
        htf_bias=bias,
    )

    if sweep is not None and detect_judas(df, sweep, bias):
        setup.pattern = "JUDAS SWING + " + setup.pattern
        setup.notes[0] = (
            f"JUDAS SWING - London swept Asian "
            f"{'high' if bias == 'bearish' else 'low'} at {sweep.level:.5f}"
        )

    if daily is not None and daily.bias != "neutral" and daily.bias != bias:
        log.info(
            "%s: structural setup is against daily bias %s - warning only",
            symbol, daily.bias.upper(),
        )

    return setup


def scan_symbol(
    symbol: str,
    df: pd.DataFrame,
    engine=None,
    macro: dict[str, float] | None = None,
    daily: DailyContext | None = None,
) -> Setup | None:
    """
    Institutional detection pass.

    Trigger order:

        1. ABSORPTION  - high volume into a tight range, still near current price.
        2. STRUCTURAL  - H1 bias + fresh BOS/CHoCH + OB/FVG reaction, used when
                         no absorption is present.

    VWAP is a soft bias, not a hard gate. Liquidity sweeps, daily context and
    macro divergence are context. No moving-average crossover exists in either
    path.
    """
    if df is None or len(df) < 50:
        return None

    cfg: ScannerConfig = settings.scanner
    atr_series = atr(df, settings.risk.atr_period)
    atr_val = float(atr_series.iloc[-1])
    swings = find_swings(df, cfg.swing_lookback)
    breaks = detect_structure(df, swings) if swings else []
    fvgs = detect_fvgs(df, atr_series)
    obs = detect_order_blocks(df, breaks, atr_series)
    sweeps = detect_sweeps(df, swings) if swings else []
    vp = volume_profile(df)
    if vp is None:
        return None

    vwap_series = session_vwap(df)
    vwap = float(vwap_series.iloc[-1])
    entry = float(df["close"].iloc[-1])
    htf = detect_htf_bias(df)
    flow = analyse_flow(df)

    absorption = detect_absorption(df)
    if absorption is not None:
        distance_atr = abs(entry - absorption.price) / max(atr_val, 1e-9)
        if distance_atr > cfg.absorption_max_atr:
            log.info(
                "%s: absorption %.2f ATR from entry - too stale, checking structure",
                symbol, distance_atr,
            )
            absorption = None

    if absorption is not None:
        long = absorption.direction == "bullish"
        bias = absorption.direction
        direction = "long" if long else "short"
        vwap_dist_pct = abs(entry - vwap) / entry if entry else 0.0
        vwap_soft = vwap_dist_pct <= 0.001
        vwap_aligned = (
            vwap_soft
            or (long and entry > vwap)
            or (not long and entry < vwap)
        )
        if not vwap_aligned:
            log.info(
                "%s: absorption %s but VWAP %.5f opposed - soft bias, lower confidence",
                symbol, bias, vwap,
            )

        diverges, why = macro_diverges(symbol, direction, macro)
        if diverges:
            log.info("%s: macro divergence (soft context) - %s", symbol, why)

        matches = [
            s for s in sweeps
            if s.direction == absorption.direction
            and 0 <= absorption.index - s.index <= cfg.sweep_lookback
        ]
        if matches:
            sweep = matches[-1]
        else:
            sweep = None
            log.info(
                "%s: absorption without matching sweep - sweep logged as absent, not blocking",
                symbol,
            )

        structure = next(
            (
                b for b in reversed(breaks)
                if b.direction == absorption.direction
                and 0 <= absorption.index - b.index <= 30
            ),
            None,
        ) or _synthetic_structure(df, absorption)

        region_lo, region_hi = sorted((vp.val, vp.vah))
        relevant_zones = [
            z for z in (*fvgs, *obs)
            if not z.mitigated and z.direction == bias
            and z.top >= region_lo and z.bottom <= region_hi
        ]

        notes = [
            (
                f"{'Sell' if long else 'Buy'}-side liquidity swept at {sweep.level:.5f}"
                if sweep is not None
                else "No matching liquidity sweep - absorption-only trigger"
            ),
            f"Absorption volume Z={absorption.volume_z:.2f}, range {absorption.range_ratio:.2f}x average"
            + (" (feed-volume proxy)" if absorption.proxy else ""),
            (
                f"VWAP {vwap:.5f} within 0.10% - soft bias allows {direction}"
                if vwap_soft
                else (
                    f"VWAP {vwap:.5f} aligned with {direction} bias"
                    if vwap_aligned
                    else f"VWAP {vwap:.5f} opposed - soft bias, lower confidence"
                )
            ),
            f"Intraday value area POC {vp.poc:.5f} ({vp.position})",
        ]
        if diverges:
            notes.append(f"Macro divergence (soft): {why}")
        if relevant_zones:
            notes.append(
                f"{sum(z.kind == 'fvg' for z in relevant_zones)} FVG / "
                f"{sum(z.kind == 'ob' for z in relevant_zones)} OB in confluence"
            )
        if htf.bias != "neutral":
            notes.append(
                f"H1 bias {htf.bias.upper()} | close {htf.close:.5f} "
                f"vs H1 VWAP {htf.vwap:.5f}"
            )
        if daily is not None:
            context_note = (
                f"Daily bias {daily.bias.upper()} | PDH {daily.pdh:.5f} "
                f"PDL {daily.pdl:.5f}"
            )
            if daily.prior_poc > 0:
                context_note += f" | prior POC {daily.prior_poc:.5f}"
            notes.append(context_note)
            if daily.daily_trend != "neutral":
                notes.append(f"Daily structure {daily.daily_trend}")
            if daily.sweep_state not in {"inside prior range", "none", ""}:
                notes.append(daily.sweep_state)
            if daily.bias != "neutral" and daily.bias != bias:
                notes.append(
                    "Daily bias opposes setup - warning only, not blocking"
                )

        core_label = "Absorption + VWAP Bias"
        if sweep is not None:
            core_label += " + Liquidity Sweep"

        setup = Setup(
            symbol=symbol,
            direction=direction,
            bias=bias,
            entry=entry,
            sweep=sweep,
            absorption=absorption,
            structure=structure,
            vp=vp,
            vwap=vwap,
            zones=relevant_zones,
            notes=notes,
            pattern=core_label,
            daily=daily,
            order_blocks=obs,
            trigger_kind="absorption",
            htf_bias=htf.bias,
        )

        if daily is not None and daily.bias != "neutral" and daily.bias != bias:
            log.info(
                "%s: setup is against daily bias %s - warning only",
                symbol, daily.bias.upper(),
            )

        if sweep is not None and detect_judas(df, sweep, bias):
            setup.pattern = "JUDAS SWING + Absorption + VWAP Bias"
            setup.notes[0] = (
                f"JUDAS SWING - London swept Asian "
                f"{'high' if bias == 'bearish' else 'low'} at {sweep.level:.5f}"
            )

        if engine is not None:
            setup.confidence = engine.confidence(
                setup_features(setup, flow, macro), setup.prior_confidence
            )
        else:
            setup.confidence = setup.prior_confidence
        return setup

    setup = detect_structural_setup(
        symbol,
        df,
        atr_series,
        swings,
        breaks,
        fvgs,
        obs,
        sweeps,
        vp,
        vwap,
        htf,
        macro=macro,
        daily=daily,
        flow=flow,
    )
    if setup is not None and engine is not None:
        setup.confidence = engine.confidence(
            setup_features(setup, flow, macro), setup.prior_confidence
        )
    elif setup is not None:
        setup.confidence = setup.prior_confidence
    return setup


def scan_for_absorption(
    symbol: str,
    df: pd.DataFrame,
    engine=None,
    macro: dict[str, float] | None = None,
    daily: DailyContext | None = None,
):
    """Explicit continuous-scan entry point used by the live loop.

    The scan is deliberately independent from the pending confirmation queue.
    Every pass calls this on fresh OHLCV, whether or not older setups are still
    waiting for their five-minute retest. The function now returns either an
    absorption setup or a structural SMC confluence setup.
    """
    return scan_symbol(
        symbol, df, engine=engine, macro=macro, daily=daily
    )


if __name__ == "__main__":  # pragma: no cover
    from data_feed import get_ohlcv

    for sym in settings.symbols:
        frame = get_ohlcv(sym)
        setup = scan_symbol(sym, frame)
        print(f"{sym}: {'none' if setup is None else setup.direction + ' ' + str(setup.score)}")
